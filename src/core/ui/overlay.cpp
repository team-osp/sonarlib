// SPDX-License-Identifier: GPL-3.0-or-later
// The overlay: RmlUi's context and sheet, its pages, input, Undo and frames (ui/overlay.hpp).
#include "ui/overlay.hpp"

#include "fs/archive.hpp"
#include "fs/file_system.hpp"
#include "fs/host_io.hpp"
#include "render/render.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window.hpp"
#include "ui/embedded.hpp"
#include "ui/graph.hpp"
#include "ui/layout.hpp"

#include <sonar/base/memory.hpp>
#include <sonar/fs.h>
#include <sonar/input.h>
#include <sonar/render.h>
#include <sonar/sonar.h>

#include <algorithm>
#include <cmath>

#include <RmlUi/Core/Context.h>
#include <RmlUi/Core/Core.h>
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/Elements/ElementFormControl.h>
#include <RmlUi/Core/Factory.h>
#include <RmlUi/Core/Input.h>
#include <RmlUi/Core/Property.h>
#include <RmlUi/Core/StyleSheetContainer.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sonar::ui {
namespace {

using KI = Rml::Input::KeyIdentifier;

// USB HID usages the overlay acts on.
constexpr uint32_t hid_c = 6, hid_e = 8, hid_q = 20, hid_v = 25, hid_return = 40, hid_escape = 41, hid_tab = 43,
                   hid_space = 44, hid_right = 79, hid_left = 80, hid_down = 81, hid_up = 82, hid_keypad_enter = 88;

// Controller on-screen keyboard rows: 4 character rows (10 keys each) + 1 action row (8 keys).
constexpr int osk_row_count = 5;
constexpr int osk_char_cols = 10;
constexpr int osk_action_cols = 8;
constexpr const char* const osk_rows[3][4][osk_char_cols] = {
    {
        {"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"},
        {"q", "w", "e", "r", "t", "y", "u", "i", "o", "p"},
        {"a", "s", "d", "f", "g", "h", "j", "k", "l", "."},
        {"z", "x", "c", "v", "b", "n", "m", "-", "_", ":"},
    },
    {
        {"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"},
        {"Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"},
        {"A", "S", "D", "F", "G", "H", "J", "K", "L", "."},
        {"Z", "X", "C", "V", "B", "N", "M", "-", "_", ":"},
    },
    {
        {"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"},
        {"!", "@", "#", "$", "%", "^", "&", "*", "(", ")"},
        {"-", "_", "=", "+", "[", "]", "{", "}", ";", ":"},
        {"/", "\\", ",", ".", "?", "~", "'", "\"", "<", ">"},
    },
};
constexpr const char* const osk_actions[osk_action_cols] = {"Shift", "Sym",   "Space", "Paste",
                                                            "Copy",  "Clear", "Back",  "Done"};

int osk_cols_for_row(int row) { return row == osk_row_count - 1 ? osk_action_cols : osk_char_cols; }

Rml::String sanitize_single_line(const Rml::String& in) {
    Rml::String out;
    out.reserve(in.size());
    for (char c : in)
        if (c != '\r' && c != '\n')
            out.push_back(c);
    return out;
}

// Modifier bits (a bit per HID usage 224-231) for each modifier: left and right.
constexpr uint32_t ctrl_bits = 0x11, shift_bits = 0x22, alt_bits = 0x44, super_bits = 0x88;

// The left stick presses a direction past this much travel and releases it below the other.
constexpr float stick_press = 0.5f, stick_release = 0.25f;
constexpr const char* effects_key = "sonar.ui.effects";
constexpr const char* opacity_key = "sonar.ui.opacity";
constexpr const char* hud_key = "sonar.ui.hud";
constexpr const char* toasts_key = "sonar.ui.toasts";
constexpr const char* pos_x_key = "sonar.ui.pos_x";
constexpr const char* pos_y_key = "sonar.ui.pos_y";
// Overlay opacity range: quite transparent (25%) up to fully solid (100%), defaulting to a readable 80%.
constexpr int64_t opacity_min = 25, opacity_max = 100, opacity_default = 80;
constexpr const char* default_sheet_rgb = "#071326";
// A toast's time from its start to its end: its animation's (overlay.rcss).
constexpr double toast_seconds = 2.1;

// A USB HID usage as RmlUi's key, for a text field; KI_UNKNOWN for one it does not use.
KI rml_key(uint32_t usage) {
    if (usage >= 4 && usage <= 29)
        return static_cast<KI>(Rml::Input::KI_A + static_cast<int>(usage - 4));
    if (usage >= 30 && usage <= 38)
        return static_cast<KI>(Rml::Input::KI_1 + static_cast<int>(usage - 30));
    if (usage >= 58 && usage <= 69)
        return static_cast<KI>(Rml::Input::KI_F1 + static_cast<int>(usage - 58));
    if (usage >= 89 && usage <= 97)
        return static_cast<KI>(Rml::Input::KI_NUMPAD1 + static_cast<int>(usage - 89));
    switch (usage) {
    case 39: return Rml::Input::KI_0;
    case 40: return Rml::Input::KI_RETURN;
    case 41: return Rml::Input::KI_ESCAPE;
    case 42: return Rml::Input::KI_BACK;
    case 43: return Rml::Input::KI_TAB;
    case 44: return Rml::Input::KI_SPACE;
    case 45: return Rml::Input::KI_OEM_MINUS;
    case 46: return Rml::Input::KI_OEM_PLUS;
    case 47: return Rml::Input::KI_OEM_4;
    case 48: return Rml::Input::KI_OEM_6;
    case 49: return Rml::Input::KI_OEM_5;
    case 51: return Rml::Input::KI_OEM_1;
    case 52: return Rml::Input::KI_OEM_7;
    case 53: return Rml::Input::KI_OEM_3;
    case 54: return Rml::Input::KI_OEM_COMMA;
    case 55: return Rml::Input::KI_OEM_PERIOD;
    case 56: return Rml::Input::KI_OEM_2;
    case 73: return Rml::Input::KI_INSERT;
    case 74: return Rml::Input::KI_HOME;
    case 75: return Rml::Input::KI_PRIOR;
    case 76: return Rml::Input::KI_DELETE;
    case 77: return Rml::Input::KI_END;
    case 78: return Rml::Input::KI_NEXT;
    case 79: return Rml::Input::KI_RIGHT;
    case 80: return Rml::Input::KI_LEFT;
    case 81: return Rml::Input::KI_DOWN;
    case 82: return Rml::Input::KI_UP;
    case 88: return Rml::Input::KI_NUMPADENTER;
    case 98: return Rml::Input::KI_NUMPAD0;
    case 99: return Rml::Input::KI_DECIMAL;
    default: return Rml::Input::KI_UNKNOWN;
    }
}

// The fonts built into the library, by file, family and weight.
struct Face {
    const char* file;
    const char* family;
    uint16_t weight;
};
constexpr Face faces[] = {
    {"Figtree-Regular.ttf", "Figtree", 400},
    {"Figtree-Medium.ttf", "Figtree", 500},
    {"Figtree-SemiBold.ttf", "Figtree", 600},
    {"Figtree-Bold.ttf", "Figtree", 700},
    {"JetBrainsMono-Regular.ttf", "JetBrains Mono", 400},
    {"lucide-sonar.ttf", "lucide", 400},
};

const char* attribute(Rml::Element* element, const char* name, Rml::String& out) {
    const Rml::Variant* value = element->GetAttribute(name);
    if (!value)
        return nullptr;
    out = value->Get<Rml::String>();
    return out.c_str();
}

// The theme's tokens (sl_ui_set_theme_token): a color or a length, and the token one follows until set itself, by
// sonarlib's alpha or proportion.
struct Token {
    const char* name;
    bool length;
    int base;          // -1: none
    const char* alpha; // a color's, as two hex digits
    float scale;       // a length's
};
constexpr Token tokens[] = {
    {"accent", false, -1, nullptr, 0},         {"accent-ink", false, -1, nullptr, 0},
    {"accent-soft", false, 0, "29", 0},        {"sheet", false, -1, nullptr, 0},
    {"raise", false, -1, nullptr, 0},          {"raise-2", false, -1, nullptr, 0},
    {"line", false, -1, nullptr, 0},           {"fg", false, -1, nullptr, 0},
    {"fg-2", false, -1, nullptr, 0},           {"fg-3", false, -1, nullptr, 0},
    {"warn", false, -1, nullptr, 0},           {"warn-soft", false, 10, "24", 0},
    {"good", false, -1, nullptr, 0},           {"bad", false, -1, nullptr, 0},
    {"well", false, -1, nullptr, 0},           {"radius", true, -1, nullptr, 0},
    {"radius-box", true, 15, nullptr, 0.7f},   {"radius-nav", true, 15, nullptr, 0.55f},
    {"radius-mark", true, 15, nullptr, 0.45f},
};
constexpr uint32_t token_count = sizeof tokens / sizeof tokens[0];
constexpr uint32_t sheet_token_index = 3;

bool hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

// Formats a valid #rgb, #rrggbb or #rrggbbaa color with a new alpha byte (0..255).
void color_with_alpha(const char* hex_color, uint8_t alpha, char (&out)[16]) {
    if (std::strlen(hex_color) == 4) {
        std::snprintf(out, sizeof out, "#%c%c%c%c%c%c%02x", hex_color[1], hex_color[1], hex_color[2], hex_color[2],
                      hex_color[3], hex_color[3], static_cast<unsigned>(alpha));
    } else {
        std::snprintf(out, sizeof out, "#%.6s%02x", hex_color + 1, static_cast<unsigned>(alpha));
    }
}

// #rgb, #rrggbb or #rrggbbaa.
bool valid_color(const char* value) {
    const size_t length = std::strlen(value);
    if (value[0] != '#' || (length != 4 && length != 7 && length != 9))
        return false;
    for (size_t i = 1; i < length; ++i)
        if (!hex(value[i]))
            return false;
    return true;
}

// A number, at most one point, and "dp".
bool valid_length(const char* value) {
    const size_t length = std::strlen(value);
    if (length < 3 || length > 15 || std::strcmp(value + length - 2, "dp") != 0)
        return false;
    bool digit = false, point = false;
    for (size_t i = 0; i + 2 < length; ++i) {
        if (value[i] >= '0' && value[i] <= '9')
            digit = true;
        else if (value[i] == '.' && !point)
            point = true;
        else
            return false;
    }
    return digit;
}

// The rail's groups and their order: Game, the port's & content, Developer.
int group_of(int kind) {
    switch (kind) {
    case 0:
    case 1:
    case 2: return 0; // layout, players, other
    case 3:
    case 4:
    case 5:
    case 6:
    case 7: return 1; // items, markup, saves, texture_packs, mods
    default: return 2;
    }
}
// A kind's place in the rail: items and markup share theirs, in the order added.
int rank_of(int kind) { return kind <= 3 ? kind : kind - 1; }

void open_section(Markup& m, const char* id, const char* title) {
    m.open("div", id, "section");
    if (title && title[0]) {
        m.leaf("h2", nullptr, nullptr);
        m.text(title);
    }
    m.open("div", nullptr, "rows");
}

void close_section(Markup& m) {
    m.close();
    m.close();
}

} // namespace

// ---- The sheet's elements ----

bool Overlay::Text::apply(std::string_view markup) {
    if (!element || (set && last.view() == markup))
        return false;
    set = last.assign(markup);
    element->SetInnerRML(Rml::String(markup));
    return true;
}

bool Overlay::shown(sl_setting setting) const { return setting_shown(setting, rules_); }

bool Overlay::locked_stop(int stop) const {
    return stop >= 0 && static_cast<uint32_t>(stop) < body_.stop_count() &&
           body_.stops()[stop].kind == StopKind::setting &&
           setting_fixed(sl_setting{body_.stops()[stop].setting}, rules_);
}

Overlay::~Overlay() {
    window_cancel_file_dialog(&saves_page_);
    window_cancel_file_dialog(&texture_packs_page_);
    window_cancel_file_dialog(&mods_page_);
    want_classes(false);
    if (gpu_wanted_)
        render_want_gpu_time(false);
    if (rml_)
        Rml::Shutdown(); // destroys the context and its document, releasing their textures through render_
    for (const Font& font : fonts_)
        mem_free_array(font.data, font.size);
    for (uint32_t i = 0; i < page_count_; ++i)
        mem_delete(pages_[i]);
    for (uint32_t i = 0; i < section_count_; ++i)
        mem_delete(sections_[i]);
    for (uint32_t i = 0; i < drop_handler_count_; ++i)
        mem_delete(drop_handlers_[i]);
}

sl_result Overlay::init(const sl_ui_desc& desc) {
    if ((desc.flags & ~SL_UI_NO_TOGGLE_KEY) || desc.toggle_key >= SL_INPUT_KEY_COUNT)
        return SL_ERROR_INVALID_ARGUMENT;
    toggle_key_ = (desc.flags & SL_UI_NO_TOGGLE_KEY) ? 0 : desc.toggle_key ? desc.toggle_key : SL_UI_DEFAULT_TOGGLE_KEY;
    if (!render_.init())
        return SL_ERROR_OUT_OF_MEMORY;
    render_.set_image_source(
        [](void* user, const char* source, const uint8_t*& rgba, uint32_t& width, uint32_t& height) {
            return static_cast<Overlay*>(user)->saves_page_.picture(source, rgba, width, height);
        },
        this);
    saves_page_.set_release([](const char* source) { (void)Rml::ReleaseTexture(source); });
    // The overlay's own setting, registered once: settings outlive the overlay.
    effects_ = sl_settings_find(effects_key);
    if (!effects_.id) {
        sl_setting_desc setting{};
        setting.key = effects_key;
        setting.type = SL_SETTING_BOOL;
        setting.apply = SL_SETTING_APPLY_FRAME;
        setting.label = "Overlay effects";
        setting.help = "Gives the overlay shadows, gradients, rounded clipping and motion. Off draws it "
                       "flat, which costs the GPU less.";
        setting.default_int = 1;
        // Heavy: shadows, rounded masks and gradients cost more GPU time than flat draws.
        setting.gpu_cost = SL_SETTING_COST_HEAVY;
        const sl_result registered = sl_settings_register(&setting, &effects_);
        if (registered != SL_OK)
            return registered;
    }
    opacity_ = sl_settings_find(opacity_key);
    if (!opacity_.id) {
        sl_setting_desc setting{};
        setting.key = opacity_key;
        setting.type = SL_SETTING_INT;
        setting.apply = SL_SETTING_APPLY_NOW;
        setting.label = "Overlay opacity";
        setting.help = "Controls how opaque the overlay panel's background is, from translucent to solid.";
        setting.default_int = opacity_default;
        setting.min_int = opacity_min;
        setting.max_int = opacity_max;
        setting.unit = "%";
        setting.gpu_cost = SL_SETTING_COST_FREE;
        const sl_result registered = sl_settings_register(&setting, &opacity_);
        if (registered != SL_OK)
            return registered;
    }
    hud_ = sl_settings_find(hud_key);
    if (!hud_.id) {
        sl_setting_desc setting{};
        setting.key = hud_key;
        setting.type = SL_SETTING_BOOL;
        setting.apply = SL_SETTING_APPLY_FRAME;
        setting.label = "Performance HUD";
        setting.help = "Shows the presented and the game's own frame rates, the frame's and the GPU's time and the "
                       "picture's size in a corner while the overlay is closed.";
        setting.default_int = 0;
        // The HUD's glass is what costs the GPU; drawn flat, with the effects off, it costs far less.
        setting.gpu_cost = SL_SETTING_COST_MODERATE;
        const sl_result registered = sl_settings_register(&setting, &hud_);
        if (registered != SL_OK)
            return registered;
    }
    toasts_ = sl_settings_find(toasts_key);
    if (!toasts_.id) {
        sl_setting_desc setting{};
        setting.key = toasts_key;
        setting.type = SL_SETTING_BOOL;
        setting.apply = SL_SETTING_APPLY_FRAME;
        setting.label = "Notices";
        setting.help = "Says briefly what a change did, at the bottom of the screen, for a second or two.";
        setting.default_int = 1;
        setting.gpu_cost = SL_SETTING_COST_FREE; // only while one shows
        const sl_result registered = sl_settings_register(&setting, &toasts_);
        if (registered != SL_OK)
            return registered;
    }
    pos_x_ = sl_settings_find(pos_x_key);
    if (!pos_x_.id) {
        sl_setting_desc setting{};
        setting.key = pos_x_key;
        setting.type = SL_SETTING_INT;
        setting.apply = SL_SETTING_APPLY_NOW;
        setting.flags = SL_SETTING_HIDDEN;
        setting.default_int = -1;
        setting.min_int = -1;
        setting.max_int = 32768;
        const sl_result registered = sl_settings_register(&setting, &pos_x_);
        if (registered != SL_OK)
            return registered;
    }
    pos_y_ = sl_settings_find(pos_y_key);
    if (!pos_y_.id) {
        sl_setting_desc setting{};
        setting.key = pos_y_key;
        setting.type = SL_SETTING_INT;
        setting.apply = SL_SETTING_APPLY_NOW;
        setting.flags = SL_SETTING_HIDDEN;
        setting.default_int = -1;
        setting.min_int = -1;
        setting.max_int = 32768;
        const sl_result registered = sl_settings_register(&setting, &pos_y_);
        if (registered != SL_OK)
            return registered;
    }

    Rml::SetSystemInterface(&system_);
    Rml::SetFileInterface(&files_);
    Rml::SetRenderInterface(&render_);
    if (!Rml::Initialise())
        return SL_ERROR_OUT_OF_MEMORY;
    rml_ = true;
    for (const Face& face : faces) {
        const EmbeddedFile* file = find_embedded(face.file);
        if (!file)
            file = find_embedded("Figtree-Regular.ttf");
        if (!file || !Rml::LoadFontFace(Rml::Span<const Rml::byte>(file->data, file->size), face.family,
                                        Rml::Style::FontStyle::Normal, Rml::Style::FontWeight(face.weight), false))
            return SL_ERROR_OUT_OF_MEMORY;
    }
    register_graph();

    context_ = Rml::CreateContext("sonar.overlay", Rml::Vector2i(1280, 720));
    const EmbeddedFile* rml = find_embedded("overlay.rml");
    const EmbeddedFile* rcss = find_embedded("overlay.rcss");
    if (!context_ || !rml || !rcss)
        return SL_ERROR_OUT_OF_MEMORY;
    // The stylesheet goes into the markup's head, so nothing is read from a file.
    Rml::String markup(reinterpret_cast<const char*>(rml->data), rml->size);
    const size_t head = markup.find("</head>");
    if (head == Rml::String::npos)
        return SL_ERROR_OUT_OF_MEMORY;
    markup.insert(head, "<style>" + Rml::String(reinterpret_cast<const char*>(rcss->data), rcss->size) + "</style>");
    document_ = context_->LoadDocumentFromMemory(markup, "overlay.rml");
    if (!document_)
        return SL_ERROR_OUT_OF_MEMORY;
    document_->Show(Rml::ModalFlag::None, Rml::FocusFlag::None);
    apply_opacity();

    auto by_id = [&](const char* id) { return document_->GetElementById(id); };
    body_element_ = by_id("page-body");
    rail_element_ = by_id("rail-pages");
    popup_element_ = by_id("popup");
    osk_element_ = by_id("osk");
    sheet_element_ = by_id("sheet");
    topbar_element_ = by_id("topbar");
    topbar_title_element_ = by_id("topbar-title");
    page_element_ = by_id("page");
    details_element_ = by_id("details");
    undo_element_ = by_id("undo");
    reset_element_ = by_id("reset");
    title_.element = by_id("page-title");
    lede_.element = by_id("page-lede");
    details_.element = details_element_;
    status_.element = by_id("status");
    hints_.element = by_id("hints");
    hud_element_ = by_id("hud");
    port_hud_element_ = by_id("port-hud");
    toast_row_element_ = by_id("toast-row");
    toast_element_ = by_id("toast");
    hud_text_.element = hud_element_;
    port_hud_text_.element = port_hud_element_;
    toast_text_.element = by_id("toast-text");
    if (!hud_element_ || !port_hud_element_ || !toast_row_element_ || !toast_element_ || !toast_text_.element ||
        !body_element_ || !rail_element_ || !popup_element_ || !osk_element_ || !sheet_element_ || !page_element_ ||
        !details_element_ || !undo_element_ || !reset_element_ || !title_.element || !lede_.element ||
        !status_.element || !hints_.element)
        return SL_ERROR_OUT_OF_MEMORY;

    // The brand, the version and the footer's buttons, which do not change.
    const char* app = runtime_app_name();
    char text[160];
    if (Rml::Element* mark = by_id("brand-mark")) {
        const char first = app[0] >= 'a' && app[0] <= 'z' ? static_cast<char>(app[0] - 'a' + 'A') : app[0];
        std::snprintf(text, sizeof text, "%c", first ? first : 'S');
        if (first == '<' || first == '&')
            std::snprintf(text, sizeof text, "S");
        mark->SetInnerRML(text);
    }
    if (Rml::Element* name = by_id("brand-name")) {
        if (!scratch_.assign("") || !append_escaped(scratch_, app[0] ? app : "sonarlib"))
            return SL_ERROR_OUT_OF_MEMORY;
        name->SetInnerRML(Rml::String(scratch_.view()));
        if (topbar_title_element_)
            topbar_title_element_->SetInnerRML(Rml::String(scratch_.view()));
    }
    if (Rml::Element* version = by_id("version")) {
        std::snprintf(text, sizeof text, "sonarlib %s", SL_VERSION_STRING);
        version->SetInnerRML(text);
    }
    std::snprintf(text, sizeof text, "<span class=\"icon\">%s</span>Undo changes", icon::undo);
    undo_element_->SetInnerRML(text);
    std::snprintf(text, sizeof text, "<span class=\"icon\">%s</span>Reset page", icon::reset);
    reset_element_->SetInnerRML(text);

    Page* page = nullptr;
    sl_result result = SL_OK;
    for (uint32_t i = 0; result == SL_OK && i < layout_page_count(); ++i) {
        result = add(Kind::layout, layout_pages()[i].title, &page);
        if (result == SL_OK)
            page->layout = i;
    }
    if (result == SL_OK)
        result = add(Kind::players, "Players", &page);
    if (result == SL_OK)
        result = add(Kind::other, "Other", &page);
    if (result == SL_OK)
        result = add(Kind::saves, "Saves", &page);
    if (result == SL_OK)
        result = add(Kind::texture_packs, "Texture Packs", &page);
    if (result == SL_OK)
        result = add(Kind::mods, "Mods", &page);
    if (result == SL_OK)
        result = add(Kind::stats, "Statistics", &page);
    if (result == SL_OK)
        result = add(Kind::classes, "Classes", &page);
    return result;
}

// ---- Showing ----

void Overlay::set_visible(bool visible) {
    if (visible == visible_)
        return;
    if (!visible) {
        // Leave nothing half done: a field's text as it was, the list closed, no drag.
        if (editing())
            end_edit(false);
        close_osk();
        close_popup();
        end_drag();
        sheet_dragging_ = false;
        players_page_.cancel_capture();
        visible_ = false;
        compact_ = false; // the toggle key next opens the whole sheet
        want_mouse_ = false;
        want_classes(false);
        saves_page_.drop_pictures();
        flush_ = true; // the pictures' textures go at the next frame, which may draw nothing
        return;
    }
    visible_ = true;
    want_mouse_ = false;
    stick_held_ = 0;
    sync_sheet_position();
    // The sheet opens anew (overlay.rcss): another animation's name restarts it.
    if (sheet_element_) {
        sheet_element_->SetClass("again", !sheet_element_->IsClassSet("again"));
        restarted_ = true;
    }
    snapshot_.take();
    mouse_moved_ = mouse_known_; // RmlUi learns where the pointer is at the next frame
    update_want_mouse();
}

// ---- Input ----

void Overlay::set_pad(uint8_t family, const char* face) {
    pad_family_ = family <= 3 ? family : 0;
    bool ended = !face; // the face is 3 letters, or fewer ended by a NUL
    for (int i = 0; i < 3; ++i) {
        const char c = ended ? '\0' : face[i];
        ended = ended || c == '\0';
        pad_face_[i] = (c >= 'A' && c <= 'Z') ? c : '\0';
    }
}

uint32_t Overlay::wants_input() const {
    if (!visible_)
        return 0;
    return SL_UI_WANTS_KEYBOARD | SL_UI_WANTS_GAMEPAD | (want_mouse_ ? SL_UI_WANTS_MOUSE : 0u);
}

int Overlay::modifiers() const {
    return ((modifiers_ & ctrl_bits) ? Rml::Input::KM_CTRL : 0) |
           ((modifiers_ & shift_bits) ? Rml::Input::KM_SHIFT : 0) | ((modifiers_ & alt_bits) ? Rml::Input::KM_ALT : 0) |
           ((modifiers_ & super_bits) ? Rml::Input::KM_META : 0);
}

// While hidden RmlUi is not called; only the toggle key, the modifiers and the pointer are followed.
int Overlay::handle_event(const sl_ui_event& event) {
    const bool down = event.down != 0;
    switch (event.type) {
    case SL_UI_EVENT_KEY: {
        if (event.code >= 224 && event.code <= 231) {
            const uint32_t bit = 1u << (event.code - 224);
            modifiers_ = down ? modifiers_ | bit : modifiers_ & ~bit;
        }
        if (down && toggle_key_ && event.code == toggle_key_) {
            set_visible(!visible_);
            return 1;
        }
        if (!visible_)
            return 0;
        if (players_page_.capturing()) {
            if (!down)
                return 1;
            sl_input_source src{};
            src.kind = SL_INPUT_SOURCE_KEY;
            src.code = static_cast<uint16_t>(event.code);
            (void)players_page_.capture_source(src);
            char notice[PlayersPage::notice_size];
            bool warn = false;
            if (players_page_.take_notice(notice, warn))
                toast(notice, warn);
            return 1;
        }
        return key(event.code, down);
    }
    case SL_UI_EVENT_TEXT: {
        if (!visible_ || !event.text)
            return 0;
        if (editing() && context_) {
            context_->ProcessTextInput(Rml::String(event.text));
            if (osk_open_)
                osk_dirty_ = true;
        }
        return 1;
    }
    case SL_UI_EVENT_MOUSE_MOVE: {
        mouse_x_ = event.x;
        mouse_y_ = event.y;
        mouse_known_ = true;
        if (!visible_)
            return 0;
        mouse_moved_ = true;
        device_ = Device::keyboard;
        if (sheet_dragging_) {
            sheet_x_ = mouse_x_ - sheet_drag_dx_;
            sheet_y_ = mouse_y_ - sheet_drag_dy_;
            clamp_sheet_position();
            apply_sheet_position();
            update_want_mouse();
            return 1;
        }
        if (drag_row_[0])
            flush_mouse(); // the slider follows the pointer between frames
        update_want_mouse();
        return want_mouse_ ? 1 : 0;
    }
    case SL_UI_EVENT_MOUSE_BUTTON: {
        if (!visible_ || !context_ || event.code > 2)
            return 0;
        const bool wanted = want_mouse_;
        device_ = Device::keyboard;
        if (down) {
            if (event.code == 0)
                click();
            else {
                flush_mouse();
                context_->ProcessMouseButtonDown(static_cast<int>(event.code), modifiers());
            }
        } else {
            flush_mouse();
            context_->ProcessMouseButtonUp(static_cast<int>(event.code), modifiers());
            if (event.code == 0) {
                end_drag();
                if (sheet_dragging_) {
                    sheet_dragging_ = false;
                    save_sheet_position();
                }
            }
        }
        update_want_mouse();
        return down && wanted ? 1 : 0;
    }
    case SL_UI_EVENT_MOUSE_WHEEL: {
        if (!visible_ || !context_)
            return 0;
        flush_mouse();
        if (popup_row_[0])
            close_popup(); // the list stays under its select only while nothing scrolls
        context_->ProcessMouseWheel(Rml::Vector2f(-event.x, -event.y), modifiers());
        return want_mouse_ ? 1 : 0;
    }
    case SL_UI_EVENT_GAMEPAD_BUTTON: {
        if (!visible_)
            return 0;
        if (players_page_.capturing()) {
            if (!down)
                return 1;
            sl_input_source src{};
            src.kind = SL_INPUT_SOURCE_GAMEPAD_BUTTON;
            src.code = static_cast<uint16_t>(event.code);
            (void)players_page_.capture_source(src);
            char notice[PlayersPage::notice_size];
            bool warn = false;
            if (players_page_.take_notice(notice, warn))
                toast(notice, warn);
            return 1;
        }
        if (!down)
            return 0;
        device_ = Device::gamepad;
        if (editing()) {
            if (osk_open_) {
                switch (event.code) {
                case SL_INPUT_GAMEPAD_DPAD_UP: osk_move(-1, 0); break;
                case SL_INPUT_GAMEPAD_DPAD_DOWN: osk_move(1, 0); break;
                case SL_INPUT_GAMEPAD_DPAD_LEFT: osk_move(0, -1); break;
                case SL_INPUT_GAMEPAD_DPAD_RIGHT: osk_move(0, 1); break;
                case SL_INPUT_GAMEPAD_SOUTH: osk_press(); break;
                case SL_INPUT_GAMEPAD_EAST: end_edit(false); break;
                case SL_INPUT_GAMEPAD_WEST: osk_backspace(); break;
                case SL_INPUT_GAMEPAD_NORTH:
                    osk_layer_ = static_cast<uint8_t>((osk_layer_ + 1) % 3);
                    osk_dirty_ = true;
                    break;
                case SL_INPUT_GAMEPAD_LEFT_SHOULDER:
                    if (context_) {
                        context_->ProcessKeyDown(Rml::Input::KI_LEFT, 0);
                        context_->ProcessKeyUp(Rml::Input::KI_LEFT, 0);
                        osk_dirty_ = true;
                    }
                    break;
                case SL_INPUT_GAMEPAD_RIGHT_SHOULDER:
                    if (context_) {
                        context_->ProcessKeyDown(Rml::Input::KI_RIGHT, 0);
                        context_->ProcessKeyUp(Rml::Input::KI_RIGHT, 0);
                        osk_dirty_ = true;
                    }
                    break;
                case SL_INPUT_GAMEPAD_START: end_edit(true); break;
                default: break;
                }
                return 1;
            }
            if (event.code == SL_INPUT_GAMEPAD_EAST || event.code == SL_INPUT_GAMEPAD_SOUTH)
                end_edit(event.code == SL_INPUT_GAMEPAD_SOUTH);
            return 1;
        }
        switch (event.code) {
        case SL_INPUT_GAMEPAD_DPAD_UP: nav(Nav::up); break;
        case SL_INPUT_GAMEPAD_DPAD_DOWN: nav(Nav::down); break;
        case SL_INPUT_GAMEPAD_DPAD_LEFT: nav(Nav::left); break;
        case SL_INPUT_GAMEPAD_DPAD_RIGHT: nav(Nav::right); break;
        case SL_INPUT_GAMEPAD_SOUTH: nav(Nav::accept); break;
        case SL_INPUT_GAMEPAD_EAST: nav(Nav::back); break;
        case SL_INPUT_GAMEPAD_LEFT_SHOULDER: nav(Nav::prev_page); break;
        case SL_INPUT_GAMEPAD_RIGHT_SHOULDER: nav(Nav::next_page); break;
        case SL_INPUT_GAMEPAD_NORTH: nav(Nav::undo); break;
        default: break;
        }
        return 1;
    }
    case SL_UI_EVENT_GAMEPAD_AXIS: {
        if (!visible_)
            return 0;
        if (players_page_.capturing()) {
            if (std::fabs(event.x) >= 0.65f) {
                sl_input_source src{};
                src.kind = SL_INPUT_SOURCE_GAMEPAD_AXIS;
                src.direction = event.x < 0.0f ? -1 : 1;
                src.code = static_cast<uint16_t>(event.code);
                (void)players_page_.capture_source(src);
                char notice[PlayersPage::notice_size];
                bool warn = false;
                if (players_page_.take_notice(notice, warn))
                    toast(notice, warn);
            }
            return 1;
        }
        gamepad_axis(event.code, event.x);
        return 1;
    }
    case SL_UI_EVENT_FOCUS: {
        if (!down)
            modifiers_ = 0; // keys released while unfocused send no event
        return 0;
    }
    case SL_UI_EVENT_DROP_FILE: {
        handle_drop_file(event.text);
        return 1;
    }
    }
    return 0;
}

void Overlay::gamepad_axis(uint32_t axis, float value) {
    if (axis != SL_INPUT_GAMEPAD_LEFT_X && axis != SL_INPUT_GAMEPAD_LEFT_Y)
        return;
    const bool x = axis == SL_INPUT_GAMEPAD_LEFT_X;
    const uint8_t negative = x ? 1 : 4, positive = x ? 2 : 8;
    const Nav to_negative = x ? Nav::left : Nav::up, to_positive = x ? Nav::right : Nav::down;
    const auto follow = [&](uint8_t bit, float travel, Nav nav_to) {
        if (!(stick_held_ & bit) && travel > stick_press) {
            stick_held_ |= bit;
            device_ = Device::gamepad;
            if (osk_open_) {
                if (nav_to == Nav::up)
                    osk_move(-1, 0);
                else if (nav_to == Nav::down)
                    osk_move(1, 0);
                else if (nav_to == Nav::left)
                    osk_move(0, -1);
                else if (nav_to == Nav::right)
                    osk_move(0, 1);
            } else if (!editing())
                nav(nav_to);
        } else if ((stick_held_ & bit) && travel < stick_release) {
            stick_held_ &= static_cast<uint8_t>(~bit);
        }
    };
    follow(negative, -value, to_negative);
    follow(positive, value, to_positive);
}

int Overlay::key(uint32_t usage, bool down) {
    device_ = Device::keyboard;
    if (editing() && context_) {
        // The field takes every key but Escape, Return, Tab and the toggle key.
        if (!down) {
            const KI k = rml_key(usage);
            if (k != Rml::Input::KI_UNKNOWN)
                context_->ProcessKeyUp(k, modifiers());
            return 0;
        }
        if (usage == hid_escape) {
            end_edit(false);
        } else if (usage == hid_return || usage == hid_keypad_enter) {
            end_edit(true);
        } else if (usage == hid_tab) {
            end_edit(true);
            move_focus((modifiers_ & shift_bits) ? -1 : 1);
        } else if (!osk_open_ && (usage == hid_up || usage == hid_down)) {
            end_edit(true);
            move_focus(usage == hid_up ? -1 : 1);
        } else {
            const KI k = rml_key(usage);
            if (k != Rml::Input::KI_UNKNOWN)
                context_->ProcessKeyDown(k, modifiers());
            if (osk_open_)
                osk_dirty_ = true;
        }
        return 1;
    }
    if (!down)
        return 0;
    if ((modifiers_ & (ctrl_bits | super_bits)) && (usage == hid_c || usage == hid_v)) {
        if (focus_index_ >= 0 && static_cast<uint32_t>(focus_index_) < body_.stop_count()) {
            const Stop& stop = body_.stops()[focus_index_];
            const bool is_field = stop.kind == StopKind::field ||
                                  (stop.kind == StopKind::setting && setting_is_field(sl_setting{stop.setting}));
            if (is_field) {
                Rml::Element* input = field_element(stop);
                auto* control = input ? rmlui_dynamic_cast<Rml::ElementFormControl*>(input) : nullptr;
                if (control && usage == hid_c) {
                    system_.copy(control->GetValue().c_str());
                    toast("Copied");
                    return 1;
                }
                if (control && usage == hid_v && !locked_stop(focus_index_)) {
                    Rml::String clip;
                    system_.GetClipboardText(clip);
                    const Rml::String clean = sanitize_single_line(clip);
                    if (!clean.empty()) {
                        begin_edit(input);
                        control->SetValue(clean);
                        end_edit(true);
                        toast("Pasted");
                    }
                    return 1;
                }
            }
        }
    }
    switch (usage) {
    case hid_up: nav(Nav::up); break;
    case hid_down: nav(Nav::down); break;
    case hid_tab: nav((modifiers_ & shift_bits) ? Nav::up : Nav::down); break;
    case hid_left: nav(Nav::left); break;
    case hid_right: nav(Nav::right); break;
    case hid_return:
    case hid_keypad_enter:
    case hid_space: nav(Nav::accept); break;
    case hid_escape: nav(Nav::back); break;
    case hid_q: nav(Nav::prev_page); break;
    case hid_e: nav(Nav::next_page); break;
    default: break;
    }
    return 1;
}

void Overlay::nav(Nav to) {
    if (popup_row_[0]) {
        const sl_setting setting{popup_setting_};
        const uint32_t count = setting_choice_count(setting);
        switch (to) {
        case Nav::up:
            for (uint32_t i = popup_focus_; i-- > 0;) {
                if (!sl_settings_get_choice_note(setting, i)) {
                    popup_focus_ = i;
                    popup_dirty_ = true;
                    break;
                }
            }
            break;
        case Nav::down:
            for (uint32_t i = popup_focus_ + 1; i < count; ++i) {
                if (!sl_settings_get_choice_note(setting, i)) {
                    popup_focus_ = i;
                    popup_dirty_ = true;
                    break;
                }
            }
            break;
        case Nav::accept: pick(popup_focus_); break;
        case Nav::back: close_popup(); break;
        default: break;
        }
        return;
    }
    switch (to) {
    case Nav::up: move_focus(-1); break;
    case Nav::down: move_focus(1); break;
    case Nav::left: change_focused(-1); break;
    case Nav::right: change_focused(1); break;
    case Nav::accept: accept_focused(); break;
    case Nav::back: {
        if (pending_drop_.active) {
            pending_drop_.active = false;
            break;
        }
        Page* page = find(current_id_);
        if (page && page->kind == Kind::markup && find_control(page->markup, "back") != nullptr) {
            port_act("back");
            break;
        }
        if (!saves_page_.cancel())
            set_visible(false);
        break;
    }
    case Nav::prev_page:
    case Nav::next_page: {
        int at = -1;
        for (uint32_t i = 0; i < shown_count_; ++i)
            if (shown_[i]->id == current_id_)
                at = static_cast<int>(i);
        const int next = at + (to == Nav::next_page ? 1 : -1);
        if (at >= 0 && next >= 0 && static_cast<uint32_t>(next) < shown_count_)
            select_request_ = shown_[next]->id;
        break;
    }
    case Nav::undo: undo(); break;
    }
}

void Overlay::move_focus(int delta) {
    const int count = static_cast<int>(body_.stop_count());
    if (count == 0)
        return;
    int at = focus_index_ + delta;
    at = at < 0 ? 0 : at >= count ? count - 1 : at;
    focus_index_ = at;
    std::snprintf(focus_id_, sizeof focus_id_, "%s", body_.stops()[at].id);
    scroll_focus_ = true;
}

void Overlay::change_focused(int direction) {
    if (focus_index_ < 0 || static_cast<uint32_t>(focus_index_) >= body_.stop_count())
        return;
    const Stop& stop = body_.stops()[focus_index_];
    if (locked_stop(focus_index_))
        return;
    if (stop.kind == StopKind::setting) {
        const sl_setting setting{stop.setting};
        changing(setting, [&] { setting_step(setting, direction); });
    } else if (stop.kind == StopKind::toggle)
        act(stop.act, stop.value);
}

void Overlay::accept_focused() {
    if (focus_index_ < 0 || static_cast<uint32_t>(focus_index_) >= body_.stop_count())
        return;
    const Stop stop = body_.stops()[focus_index_]; // a copy: acting may change the stops
    if (locked_stop(focus_index_))
        return;
    switch (stop.kind) {
    case StopKind::setting: {
        const sl_setting setting{stop.setting};
        sl_setting_info info;
        if (sl_settings_get_info(setting, &info) != SL_OK)
            return;
        if (info.type == SL_SETTING_BOOL)
            changing(setting, [&] { setting_toggle(setting); });
        else if (setting_is_select(setting))
            open_popup(stop.id);
        else if (setting_is_field(setting))
            focus_field(stop);
        else if (info.type == SL_SETTING_CHOICE)
            changing(setting, [&] { setting_step(setting, 1); });
        return;
    }
    case StopKind::field: focus_field(stop); return;
    case StopKind::button:
    case StopKind::toggle: act(stop.act, stop.value); return;
    }
}

// What a control or button does, by its action and what it acts on.
void Overlay::act(const char* what, const char* value) {
    if (!what || !what[0])
        return;
    if (!value)
        value = "";
    const auto setting_of = [&](const char* row) -> uint32_t {
        const int stop = body_.find_stop(row);
        return stop >= 0 && body_.stops()[stop].kind == StopKind::setting && !locked_stop(stop)
                   ? body_.stops()[stop].setting
                   : 0;
    };
    if (std::strcmp(what, "undo") == 0) {
        undo();
    } else if (std::strcmp(what, "reset") == 0) {
        if (Page* page = find(current_id_))
            reset_page(*page);
    } else if (std::strcmp(what, "toggle") == 0) {
        if (const uint32_t id = setting_of(value))
            changing(sl_setting{id}, [&] { setting_toggle(sl_setting{id}); });
    } else if (std::strcmp(what, "choice") == 0) {
        char row[sizeof Stop::id];
        const char* colon = std::strrchr(value, ':');
        if (!colon || static_cast<size_t>(colon - value) >= sizeof row)
            return;
        std::memcpy(row, value, static_cast<size_t>(colon - value));
        row[colon - value] = '\0';
        const uint32_t choice = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 10));
        if (const uint32_t id = setting_of(row); id && !sl_settings_get_choice_note(sl_setting{id}, choice))
            changing(sl_setting{id}, [&] { (void)sl_settings_set_choice(sl_setting{id}, choice); });
    } else if (std::strcmp(what, "open") == 0) {
        open_popup(value);
    } else if (std::strcmp(what, "slide") == 0) {
        if (const uint32_t id = setting_of(value)) {
            std::snprintf(drag_row_, sizeof drag_row_, "%s", value);
            drag_setting_ = id;
            if (!setting_notice(drag_before_, sizeof drag_before_, sl_setting{id}))
                drag_before_[0] = '\0';
            drag_to();
        }
    } else if (std::strcmp(what, "center-sheet") == 0) {
        reset_sheet_position();
    } else if (std::strcmp(what, "close-sheet") == 0) {
        set_visible(false);
    } else if (std::strcmp(what, "drop-act") == 0) {
        const unsigned long idx = std::strtoul(value ? value : "", nullptr, 10);
        drop_act(static_cast<uint32_t>(idx));
    } else if (std::strcmp(what, "drop-cancel") == 0) {
        pending_drop_.active = false;
    } else if (std::strcmp(what, "port") == 0) {
        port_act(value);
    } else if (std::strcmp(what, "sec") == 0) {
        section_act(value);
    } else {
        (void)page_act(what, value);
    }
}

// A markup page's button or toggle: the port's act, with the value its last write gave.
void Overlay::port_act(const char* id) {
    Page* page = find(current_id_);
    const PortControl* control = page && page->kind == Kind::markup ? find_control(page->markup, id) : nullptr;
    if (!control || !page->act)
        return;
    char port_id[sizeof control->id], value[sizeof control->value];
    std::memcpy(port_id, control->id, sizeof port_id);
    std::memcpy(value, control->value, sizeof value);
    const bool was = building_;
    building_ = true; // pages are not added or removed inside it
    page->act(page->user, port_id, value);
    building_ = was;
}

// An attached page section's button, stop or toggle: "<section_id>:<control_id>".
void Overlay::section_act(const char* raw) {
    const char* colon = raw ? std::strchr(raw, ':') : nullptr;
    if (!colon || colon == raw)
        return;
    const uint32_t sec_id = static_cast<uint32_t>(std::strtoul(raw, nullptr, 10));
    PageSection* sec = find_section(sec_id);
    if (!sec || sec->page_id != current_id_ || !sec->act)
        return;
    const PortControl* control = find_control(sec->markup, colon + 1);
    if (!control)
        return;
    char ctrl_id[sizeof control->id], val[sizeof control->value];
    std::memcpy(ctrl_id, control->id, sizeof ctrl_id);
    std::memcpy(val, control->value, sizeof val);
    const bool was = building_;
    building_ = true;
    sec->act(sec->user, ctrl_id, val);
    building_ = was;
}

bool Overlay::page_act(const char* what, const char* value) {
    Page* page = find(current_id_);
    if (!page)
        return false;
    if (page->kind == Kind::classes)
        return classes_page_.act(what, value, *classes_, system_);
    if (page->kind == Kind::players) {
        const bool done = players_page_.act(what, value);
        char notice[PlayersPage::notice_size];
        bool warn = false;
        if (players_page_.take_notice(notice, warn))
            toast(notice, warn);
        return done;
    }
    if (page->kind == Kind::texture_packs) {
        const bool done = texture_packs_page_.act(what, value);
        char notice[TexturePacksPage::notice_size];
        bool warn = false;
        if (texture_packs_page_.take_notice(notice, warn))
            toast(notice, warn);
        return done;
    }
    if (page->kind == Kind::mods) {
        const bool done = mods_page_.act(what, value);
        char notice[ModsPage::notice_size];
        bool warn = false;
        if (mods_page_.take_notice(notice, warn))
            toast(notice, warn);
        return done;
    }
    if (page->kind == Kind::stats && std::strcmp(what, "hud") == 0) {
        changing(hud_, [&] { (void)sl_settings_set_bool(hud_, sl_settings_get_bool(hud_) ? 0 : 1); });
        return true;
    }
    if (page->kind == Kind::saves) {
        const bool was = saves_page_.confirming();
        const bool done = saves_page_.act(what, value);
        if (!was && saves_page_.confirming()) {
            std::snprintf(focus_id_, sizeof focus_id_, "sv-yes"); // the confirmation takes the focus
            scroll_focus_ = true;
        }
        char notice[SavesPage::notice_size];
        bool warn = false;
        if (saves_page_.take_notice(notice, warn))
            toast(notice, warn);
        return done;
    }
    return false;
}

void Overlay::flush_mouse() {
    if (!visible_ || !context_ || !mouse_moved_)
        return;
    mouse_moved_ = false;
    context_->ProcessMouseMove(static_cast<int>(mouse_x_ * scale_), static_cast<int>(mouse_y_ * scale_), modifiers());
    if (drag_row_[0])
        drag_to();
}

void Overlay::drag_to() {
    char id[sizeof Stop::id + 4];
    std::snprintf(id, sizeof id, "tr-%s", drag_row_);
    Rml::Element* track = document_ ? document_->GetElementById(id) : nullptr;
    if (!track)
        return;
    const Rml::Vector2f at = track->GetAbsoluteOffset(Rml::BoxArea::Border);
    const float width = track->GetBox().GetSize(Rml::BoxArea::Border).x;
    if (width > 0)
        setting_slide(sl_setting{drag_setting_}, (mouse_x_ * scale_ - at.x) / width);
}

void Overlay::update_want_mouse() {
    const bool over = mouse_known_ && mouse_x_ >= sheet_box_[0] && mouse_y_ >= sheet_box_[1] &&
                      mouse_x_ < sheet_box_[0] + sheet_box_[2] && mouse_y_ < sheet_box_[1] + sheet_box_[3];
    want_mouse_ = visible_ && (over || popup_row_[0] || drag_row_[0] || sheet_dragging_ || osk_open_);
}

void Overlay::sync_sheet_position() {
    if (sheet_dragging_ || !pos_x_.id || !pos_y_.id)
        return;
    const int64_t px = sl_settings_get_int(pos_x_);
    const int64_t py = sl_settings_get_int(pos_y_);
    if (px < 0 && py < 0) {
        sheet_placed_ = false;
        apply_sheet_position();
        return;
    }
    sheet_placed_ = true;
    sheet_x_ = px >= 0 ? static_cast<float>(px) : 0.0f;
    sheet_y_ = py >= 0 ? static_cast<float>(py) : 0.0f;
    clamp_sheet_position();
    apply_sheet_position();
}

void Overlay::clamp_sheet_position() {
    if (viewport_w_ <= 0.0f || viewport_h_ <= 0.0f)
        return;
    const float dp_vp = scale_ > 0.0f && dp_ > 0.0f ? dp_ / scale_ : 1.0f;
    const float fallback_w = std::min(viewport_w_ * (compact_ ? 0.60f : 0.80f), (compact_ ? 720.0f : 1000.0f) * dp_vp);
    const float fallback_h = viewport_h_ * (compact_ ? 0.60f : 0.70f);
    const float w = sheet_box_[2] > 0.0f ? sheet_box_[2] : fallback_w;
    const float h = sheet_box_[3] > 0.0f ? sheet_box_[3] : fallback_h;
    const float max_x = std::max(0.0f, viewport_w_ - w);
    const float max_y = std::max(0.0f, viewport_h_ - h);
    sheet_x_ = std::clamp(sheet_x_, 0.0f, max_x);
    sheet_y_ = std::clamp(sheet_y_, 0.0f, max_y);
}

void Overlay::apply_sheet_position() {
    if (!sheet_element_)
        return;
    if (!sheet_placed_) {
        if (applied_placed_) {
            sheet_element_->RemoveProperty("position");
            sheet_element_->RemoveProperty("left");
            sheet_element_->RemoveProperty("top");
            applied_placed_ = false;
        }
        return;
    }
    const float sx = sheet_x_ * scale_;
    const float sy = sheet_y_ * scale_;
    if (applied_placed_ && std::fabs(applied_x_ - sx) < 0.25f && std::fabs(applied_y_ - sy) < 0.25f)
        return;
    char px[32];
    sheet_element_->SetProperty("position", "absolute");
    std::snprintf(px, sizeof px, "%.1fpx", static_cast<double>(sx));
    sheet_element_->SetProperty("left", px);
    std::snprintf(px, sizeof px, "%.1fpx", static_cast<double>(sy));
    sheet_element_->SetProperty("top", px);
    applied_placed_ = true;
    applied_x_ = sx;
    applied_y_ = sy;
}

void Overlay::save_sheet_position() {
    if (!pos_x_.id || !pos_y_.id)
        return;
    if (sheet_placed_) {
        (void)sl_settings_set_int(pos_x_, std::max<int64_t>(0, static_cast<int64_t>(sheet_x_ + 0.5f)));
        (void)sl_settings_set_int(pos_y_, std::max<int64_t>(0, static_cast<int64_t>(sheet_y_ + 0.5f)));
    } else {
        (void)sl_settings_set_int(pos_x_, -1);
        (void)sl_settings_set_int(pos_y_, -1);
    }
}

void Overlay::reset_sheet_position() {
    sheet_dragging_ = false;
    sheet_placed_ = false;
    apply_sheet_position();
    save_sheet_position();
}

// The left button down: RmlUi's click, then the overlay's: the stop clicked takes the focus, and the nearest
// action from the element under the pointer up is done.
void Overlay::click() {
    flush_mouse();
    Rml::String scratch;
    if (popup_row_[0]) {
        // The list takes the click: a choice picks it, anywhere else closes it.
        for (Rml::Element* e = context_->GetHoverElement(); e && e != document_; e = e->GetParentNode()) {
            if (e == popup_element_)
                break;
            if (const char* what = attribute(e, "data-act", scratch); what && std::strcmp(what, "pick") == 0) {
                const char* v = attribute(e, "data-v", scratch);
                pick(static_cast<uint32_t>(std::strtoul(v ? v : "0", nullptr, 10)));
                return;
            }
        }
        close_popup();
        return;
    }
    if (osk_open_) {
        for (Rml::Element* e = context_->GetHoverElement(); e && e != document_; e = e->GetParentNode()) {
            if (const char* pos = attribute(e, "data-osk", scratch)) {
                int r = 0, c = 0;
                if (std::sscanf(pos, "%d:%d", &r, &c) == 2 && r >= 0 && r < osk_row_count && c >= 0 &&
                    c < osk_cols_for_row(r)) {
                    osk_row_ = r;
                    osk_col_ = c;
                    osk_press();
                    return;
                }
            }
            if (e == osk_element_)
                return;
        }
    }

    context_->ProcessMouseButtonDown(0, modifiers());
    Rml::Element* focused = context_->GetFocusElement();
    if (editing() && edited() != focused)
        end_edit(true);
    if (!editing() && focused && focused->GetTagName() == "input" && focused->HasAttribute("data-field")) {
        // A locked or unavailable setting's field takes no text.
        const char* name = attribute(focused, "data-field", scratch);
        if (name && std::strncmp(name, "set:", 4) == 0 &&
            setting_fixed(sl_setting{static_cast<uint32_t>(std::strtoul(name + 4, nullptr, 10))}, rules_))
            focused->Blur();
        else
            begin_edit(focused);
    }

    char what[sizeof Stop::act] = {}, value[sizeof Stop::value] = {};
    int stop = -1;
    bool hit_topbar = false;
    for (Rml::Element* e = context_->GetHoverElement(); e && e != document_; e = e->GetParentNode()) {
        const Rml::String& id = e->GetId();
        if (id.compare(0, 4, "nav-") == 0) {
            select_request_ = static_cast<uint32_t>(std::strtoul(id.c_str() + 4, nullptr, 10));
            return;
        }
        if (!what[0]) {
            if (const char* a = attribute(e, "data-act", scratch)) {
                std::snprintf(what, sizeof what, "%s", a);
                const char* v = attribute(e, "data-v", scratch);
                std::snprintf(value, sizeof value, "%s", v ? v : "");
            }
        }
        if (e == topbar_element_)
            hit_topbar = true;
        if (stop < 0 && !id.empty())
            stop = body_.find_stop(id.c_str());
        if (e == body_element_ || e == sheet_element_)
            if (stop >= 0 || e == sheet_element_)
                break;
    }
    if (hit_topbar && !what[0]) {
        sheet_dragging_ = true;
        sheet_placed_ = true;
        sheet_x_ = sheet_box_[0];
        sheet_y_ = sheet_box_[1];
        sheet_drag_dx_ = mouse_x_ - sheet_x_;
        sheet_drag_dy_ = mouse_y_ - sheet_y_;
        apply_sheet_position();
        update_want_mouse();
        return;
    }
    if (stop >= 0) {
        focus_index_ = stop;
        std::snprintf(focus_id_, sizeof focus_id_, "%s", body_.stops()[stop].id);
    }
    if (what[0]) {
        act(what, value);
    } else if (stop >= 0) {
        const Stop s = body_.stops()[stop];
        if (s.kind == StopKind::button || s.kind == StopKind::toggle)
            act(s.act, s.value);
        else if (s.kind == StopKind::field && !editing())
            focus_field(s);
    }
}

// ---- Text fields ----

Rml::Element* Overlay::edited() { return editing() && document_ ? document_->GetElementById(editing_) : nullptr; }

Rml::Element* Overlay::field_element(const Stop& stop) {
    char id[sizeof Stop::value + 4];
    if (stop.kind == StopKind::field)
        std::snprintf(id, sizeof id, "%s", stop.value);
    else
        std::snprintf(id, sizeof id, "in-%s", stop.id);
    return document_ ? document_->GetElementById(id) : nullptr;
}

void Overlay::begin_edit(Rml::Element* input) {
    auto* control = rmlui_dynamic_cast<Rml::ElementFormControl*>(input);
    const Rml::String& id = input->GetId();
    if (!control || id.empty() || id.size() >= sizeof editing_)
        return;
    std::memcpy(editing_, id.c_str(), id.size() + 1);
    edit_start_ = control->GetValue();
    edit_page_ = current_id_;
}

void Overlay::end_edit(bool commit) {
    Rml::Element* input = edited();
    editing_[0] = '\0';
    auto* control = input ? rmlui_dynamic_cast<Rml::ElementFormControl*>(input) : nullptr;
    if (!control)
        return;
    bool kept = !commit;
    if (commit) {
        const Rml::String text = control->GetValue();
        Rml::String field;
        const char* name = attribute(input, "data-field", field);
        if (name && std::strncmp(name, "set:", 4) == 0) {
            const sl_setting setting{static_cast<uint32_t>(std::strtoul(name + 4, nullptr, 10))};
            kept = setting_fixed(setting, rules_);
            if (!kept)
                changing(setting, [&] { kept = !setting_commit(setting, text.c_str()); });
        } else if (name && std::strncmp(name, "port:", 5) == 0) {
            Page* page = find(edit_page_);
            if (page && page->kind == Kind::markup && page->field) {
                const bool was = building_;
                building_ = true;
                page->field(page->user, name + 5, text.c_str());
                building_ = was;
            }
            // As last written until the next write, which shows what the port keeps, the same text included.
            kept = true;
        } else if (name && std::strncmp(name, "sec:", 4) == 0) {
            const char* rest = name + 4;
            const char* colon = std::strchr(rest, ':');
            if (colon && colon != rest) {
                const uint32_t sec_id = static_cast<uint32_t>(std::strtoul(rest, nullptr, 10));
                PageSection* sec = find_section(sec_id);
                if (sec && sec->page_id == edit_page_ && sec->field) {
                    const bool was = building_;
                    building_ = true;
                    sec->field(sec->user, colon + 1, text.c_str());
                    building_ = was;
                }
            }
            kept = true;
        } else if (name) {
            if (std::strncmp(name, "pl-", 3) == 0)
                players_page_.field(name, text.c_str());
            else if (std::strncmp(name, "tp-", 3) == 0)
                texture_packs_page_.field(name, text.c_str());
            else if (std::strncmp(name, "md-", 3) == 0)
                mods_page_.field(name, text.c_str());
            else
                saves_page_.field(name, text.c_str());
        }
    }
    if (kept)
        control->SetValue(edit_start_); // Escape, or text that is not a value of the setting
    if (context_ && context_->GetFocusElement() == input)
        input->Blur();
    close_osk();
}

void Overlay::focus_field(const Stop& stop) {
    Rml::Element* input = field_element(stop);
    if (input && input->Focus(true)) {
        begin_edit(input);
        if (device_ == Device::gamepad)
            open_osk();
    }
}

// ---- Controller on-screen keyboard (#osk) ----

void Overlay::open_osk() {
    if (!osk_element_)
        return;
    if (context_) {
        context_->ProcessKeyDown(Rml::Input::KI_END, 0);
        context_->ProcessKeyUp(Rml::Input::KI_END, 0);
    }
    osk_open_ = true;
    osk_dirty_ = true;
    osk_layer_ = 0;
    osk_row_ = 1;
    osk_col_ = 0;
    osk_element_->SetClass("hidden", false);
    write_osk();
    update_want_mouse();
}

void Overlay::close_osk() {
    if (!osk_open_)
        return;
    osk_open_ = false;
    osk_dirty_ = false;
    if (osk_element_)
        osk_element_->SetClass("hidden", true);
    update_want_mouse();
}

void Overlay::osk_move(int dr, int dc) {
    if (!osk_open_)
        return;
    if (dr != 0) {
        const int prev_cols = osk_cols_for_row(osk_row_);
        osk_row_ = (osk_row_ + dr + osk_row_count) % osk_row_count;
        const int next_cols = osk_cols_for_row(osk_row_);
        if (prev_cols != next_cols)
            osk_col_ = (osk_col_ * next_cols) / prev_cols;
    }
    if (dc != 0) {
        const int cols = osk_cols_for_row(osk_row_);
        osk_col_ = (osk_col_ + dc + cols) % cols;
    }
    osk_dirty_ = true;
}

void Overlay::osk_backspace() {
    if (!editing() || !context_)
        return;
    context_->ProcessKeyDown(Rml::Input::KI_BACK, 0);
    context_->ProcessKeyUp(Rml::Input::KI_BACK, 0);
    osk_dirty_ = true;
}

void Overlay::osk_paste() {
    if (!editing() || !context_)
        return;
    Rml::String clip;
    system_.GetClipboardText(clip);
    const Rml::String clean = sanitize_single_line(clip);
    if (!clean.empty())
        context_->ProcessTextInput(clean);
    osk_dirty_ = true;
}

void Overlay::osk_press() {
    if (!osk_open_ || !editing() || !context_)
        return;
    if (osk_row_ < osk_row_count - 1) {
        const char* ch = osk_rows[osk_layer_][osk_row_][osk_col_];
        context_->ProcessTextInput(Rml::String(ch));
        osk_dirty_ = true;
        return;
    }
    switch (osk_col_) {
    case 0: // Shift
        osk_layer_ = osk_layer_ == 1 ? 0 : 1;
        osk_dirty_ = true;
        break;
    case 1: // Sym
        osk_layer_ = osk_layer_ == 2 ? 0 : 2;
        osk_dirty_ = true;
        break;
    case 2: // Space
        context_->ProcessTextInput(Rml::String(" "));
        osk_dirty_ = true;
        break;
    case 3: // Paste
        osk_paste();
        break;
    case 4: // Copy
        if (Rml::Element* input = edited())
            if (auto* control = rmlui_dynamic_cast<Rml::ElementFormControl*>(input)) {
                system_.copy(control->GetValue().c_str());
                toast("Copied");
            }
        break;
    case 5: // Clear
        if (Rml::Element* input = edited())
            if (auto* control = rmlui_dynamic_cast<Rml::ElementFormControl*>(input))
                control->SetValue("");
        osk_dirty_ = true;
        break;
    case 6: // Back
        osk_backspace();
        break;
    case 7: // Done
        end_edit(true);
        break;
    default: break;
    }
}

void Overlay::write_osk() {
    if (!osk_element_)
        return;
    osk_dirty_ = false;
    Rml::String val;
    if (Rml::Element* input = edited())
        if (auto* control = rmlui_dynamic_cast<Rml::ElementFormControl*>(input))
            val = control->GetValue();

    Rml::String markup;
    markup.reserve(3072);
    const char* mode = osk_layer_ == 1 ? "ABC" : osk_layer_ == 2 ? "#+=" : "abc";
    markup += "<div class=\"osk-head\"><div class=\"osk-val\">";
    scratch_.clear();
    if (append_escaped(scratch_, val.c_str()))
        markup.append(scratch_.c_str(), scratch_.size());
    markup += "<span class=\"osk-caret\"></span></div><span class=\"osk-mode\">";
    markup += mode;
    markup += "</span></div>";

    char head[128];
    for (int r = 0; r < osk_row_count; ++r) {
        markup += "<div class=\"osk-row\">";
        const int cols = osk_cols_for_row(r);
        for (int c = 0; c < cols; ++c) {
            const bool focused = r == osk_row_ && c == osk_col_;
            const bool action = r == osk_row_count - 1;
            const bool done = action && c == osk_action_cols - 1;
            std::snprintf(head, sizeof head, "<div class=\"osk-key%s%s%s\" id=\"osk-%d-%d\" data-osk=\"%d:%d\">",
                          action ? " act" : "", done ? " done" : "", focused ? " focus" : "", r, c, r, c);
            markup += head;
            const char* label = action ? osk_actions[c] : osk_rows[osk_layer_][r][c];
            scratch_.clear();
            if (append_escaped(scratch_, label))
                markup.append(scratch_.c_str(), scratch_.size());
            markup += "</div>";
        }
        markup += "</div>";
    }
    markup += "<div class=\"osk-hints\">"
              "<span class=\"hint\"><span class=\"kbd\">D-pad</span> Move</span>"
              "<span class=\"hint\"><span class=\"kbd\">A</span> Type</span>"
              "<span class=\"hint\"><span class=\"kbd\">X</span> Backspace</span>"
              "<span class=\"hint\"><span class=\"kbd\">Y</span> Mode</span>"
              "<span class=\"hint\"><span class=\"kbd\">Start</span> Done</span>"
              "<span class=\"hint\"><span class=\"kbd\">B</span> Cancel</span>"
              "</div>";
    osk_element_->SetInnerRML(markup);
}

// ---- The select's list ----

void Overlay::open_popup(const char* row) {
    const int stop = body_.find_stop(row);
    if (stop < 0 || body_.stops()[stop].kind != StopKind::setting || locked_stop(stop))
        return;
    const sl_setting setting{body_.stops()[stop].setting};
    char id[sizeof Stop::id + 4];
    std::snprintf(id, sizeof id, "sel-%s", row);
    Rml::Element* anchor = document_->GetElementById(id);
    const uint32_t count = setting_choice_count(setting);
    if (!anchor || count == 0)
        return;
    focus_index_ = stop;
    std::snprintf(focus_id_, sizeof focus_id_, "%s", row);
    std::snprintf(popup_row_, sizeof popup_row_, "%s", row);
    popup_setting_ = setting.id;
    const uint32_t at = sl_settings_get_choice(setting);
    popup_focus_ = at < count ? at : 0;
    if (sl_settings_get_choice_note(setting, popup_focus_)) {
        for (uint32_t i = 0; i < count; ++i)
            if (!sl_settings_get_choice_note(setting, i)) {
                popup_focus_ = i;
                break;
            }
    }
    write_popup();

    // Under its select, or over it when it would leave the window; clamped inside the viewport and at least as wide
    // as the select.
    const Rml::Vector2f offset = anchor->GetAbsoluteOffset(Rml::BoxArea::Border);
    const Rml::Vector2f size = anchor->GetBox().GetSize(Rml::BoxArea::Border);
    const float dp = dp_ > 0 ? dp_ : 1.0f;
    const float pad = 4.0f * dp;
    const float height = std::min(static_cast<float>(count) * 33.0f + 12.0f, 320.0f) * dp;
    float top = offset.y + size.y + pad;
    if (top + height > static_cast<float>(height_px_) - pad && offset.y - height - pad >= pad)
        top = offset.y - height - pad;
    const float max_top = std::max(pad, static_cast<float>(height_px_) - height - pad);
    top = std::clamp(top, pad, max_top);
    const float popup_w = std::max(size.x, 200.0f * dp);
    const float max_left = std::max(pad, static_cast<float>(width_px_) - popup_w - pad);
    const float left = std::clamp(offset.x, pad, max_left);
    char px[32];
    std::snprintf(px, sizeof px, "%.1fpx", static_cast<double>(left));
    popup_element_->SetProperty("left", px);
    std::snprintf(px, sizeof px, "%.1fpx", static_cast<double>(top));
    popup_element_->SetProperty("top", px);
    std::snprintf(px, sizeof px, "%.1fpx", static_cast<double>(size.x));
    popup_element_->SetProperty("min-width", px);
    popup_element_->SetClass("hidden", false);
    update_want_mouse();
}

void Overlay::write_popup() {
    popup_dirty_ = false;
    const sl_setting setting{popup_setting_};
    const uint32_t count = setting_choice_count(setting);
    const uint32_t at = sl_settings_get_choice(setting);
    Rml::String markup;
    char label[SL_SETTINGS_KEY_SIZE * 2];
    char head[96];
    for (uint32_t i = 0; i < count; ++i) {
        const bool unavailable = sl_settings_get_choice_note(setting, i) != nullptr;
        std::snprintf(head, sizeof head, "<div class=\"opt%s%s%s\" id=\"pick-%u\" data-act=\"pick\" data-v=\"%u\">",
                      i == at ? " on" : "", i == popup_focus_ ? " focus" : "", unavailable ? " unavailable" : "", i, i);
        markup += head;
        // Each choice's own cost, when the setting gives one: a dot floated to the list's right edge, so it comes
        // before the label.
        if (const char* cls = cost_class(sl_settings_get_cost(setting, i))) {
            std::snprintf(head, sizeof head, "<span id=\"pick-%u-cost\" class=\"cost %s\"></span>", i, cls);
            markup += head;
        }
        choice_text(label, sizeof label, setting, i);
        scratch_.clear();
        if (append_escaped(scratch_, label))
            markup.append(scratch_.c_str(), scratch_.size());
        // A choice this system cannot honor (sl_settings_set_choice_available); the details say what stands in.
        if (unavailable)
            markup += "<span class=\"tag locked\">NOT AVAILABLE</span>";
        markup += "</div>";
    }
    popup_element_->SetInnerRML(markup);
}

void Overlay::close_popup() {
    if (!popup_row_[0])
        return;
    popup_row_[0] = '\0';
    if (popup_element_)
        popup_element_->SetClass("hidden", true);
    update_want_mouse();
}

void Overlay::pick(uint32_t choice) {
    const sl_setting setting{popup_setting_};
    if (sl_settings_get_choice_note(setting, choice))
        return;
    changing(setting, [&] { (void)sl_settings_set_choice(setting, choice); });
    close_popup();
}

// ---- Frames ----

sl_result Overlay::frame(const sl_ui_frame_desc& desc) {
    if (desc.width == 0 || desc.height == 0)
        return SL_ERROR_INVALID_ARGUMENT;
    window_ = desc.window;
    saves_page_.set_window(window_);
    texture_packs_page_.set_window(window_);
    mods_page_.set_window(window_);
    window_dispatch_file_dialogs();
    flush_page_notices();
    if (stats_->snap_counts(snap_counts_))
        has_snaps_ = true;
    ++frame_;
    sl_result result = SL_OK;
    const double delta = desc.delta_seconds > 0 ? desc.delta_seconds : 1.0 / 60.0;
    clock_ += delta;
    // The HUD shows while the sheet is closed, and wants the GPU's time while it shows.
    const bool hud = !visible_ && context_ && sl_settings_get_bool(hud_);
    const bool port_hud = !visible_ && context_ && !port_hud_rml_.empty();
    if (hud != gpu_wanted_) {
        gpu_wanted_ = hud;
        render_want_gpu_time(hud);
    }
    if (toast_until_ > 0 && clock_ >= toast_until_)
        end_toast();
    if (flush_) {
        flush_ = false;
        render_.flush_releases();
    }
    if (visible_ && context_) {
        kept_ = false;
        pending_ = 0;
        (void)fit(desc);
        sync_sheet_position();
        system_.advance(delta);
        flush_mouse();

        building_ = true;
        classes_shown_ = false;
        saves_shown_ = false;
        if (!build())
            result = SL_ERROR_OUT_OF_MEMORY;
        building_ = false;
        if (!saves_shown_)
            saves_page_.drop_pictures();          // its page did not show: its pictures' textures go
        want_classes(visible_ && classes_shown_); // its page did not show: classes are found no more for it

        if (closed_) {
            closed_ = false;
            document_->SetClass("closed", false);
        }
        if (hud_shown_) {
            hud_shown_ = false;
            hud_element_->SetClass("hidden", true);
        }
        if (port_hud_shown_) {
            port_hud_shown_ = false;
            port_hud_element_->SetClass("hidden", true);
        }
        sync_opacity();
        // Off, the sheet is drawn flat: its stream holds draws alone.
        if (set_plain() && sl_settings_get_bool(effects_))
            restarted_ = true; // the effects back: the sheet opens anew
        render_frame(static_cast<float>(desc.width), static_cast<float>(desc.height), result);
        const Rml::Vector2f at = sheet_element_->GetAbsoluteOffset(Rml::BoxArea::Border);
        const Rml::Vector2f size = sheet_element_->GetBox().GetSize(Rml::BoxArea::Border);
        sheet_box_[0] = at.x / scale_;
        sheet_box_[1] = at.y / scale_;
        sheet_box_[2] = size.x / scale_;
        sheet_box_[3] = size.y / scale_;
        update_want_mouse();
    } else if (context_ && (hud || port_hud || toast_until_ > 0)) {
        draw_closed(desc, hud, port_hud, delta, result);
    } else {
        draw_ = UiDrawData{};
        kept_ = false;
    }
    if (Renderer* renderer = render_.renderer())
        renderer->draw(draw_);
    return result;
}

bool Overlay::fit(const sl_ui_frame_desc& desc) {
    bool changed = false;
    scale_ = desc.framebuffer_scale > 0 ? desc.framebuffer_scale : 1.0f;
    const float width = static_cast<float>(desc.width), height = static_cast<float>(desc.height);
    viewport_w_ = width;
    viewport_h_ = height;
    const auto width_px = static_cast<uint32_t>(width * scale_ + 0.5f);
    const auto height_px = static_cast<uint32_t>(height * scale_ + 0.5f);
    if (width_px != width_px_ || height_px != height_px_) {
        width_px_ = width_px;
        height_px_ = height_px;
        context_->SetDimensions(Rml::Vector2i(static_cast<int>(width_px), static_cast<int>(height_px)));
        close_popup(); // its place was the select's in the old size
        changed = true;
    }
    const float dp = dp_ratio(height, scale_);
    if (dp != dp_) {
        dp_ = dp;
        context_->SetDensityIndependentPixelRatio(dp);
        changed = true;
    }
    return changed;
}

bool Overlay::set_plain() {
    const bool plain = !sl_settings_get_bool(effects_);
    if (plain == document_->IsClassSet("plain"))
        return false;
    document_->SetClass("plain", plain);
    return true;
}

void Overlay::render_frame(float width, float height, sl_result& result) {
    const bool plain = document_->IsClassSet("plain");
    context_->Update();
    // Plain has no animation; with the effects on, the restarted one's first keyframe is drawn, not its end. RmlUi
    // starts it at the update that finds it and moves it only when the clock has, so the clock moves a microsecond.
    if (restarted_ && !plain) {
        system_.advance(1e-6);
        context_->Update();
    }
    restarted_ = false;
    ++updates_;
    render_.begin_frame(width, height, scale_);
    context_->Render();
    kept_ = render_.end_frame(draw_);
    if (!kept_) {
        draw_ = UiDrawData{};
        result = SL_ERROR_OUT_OF_MEMORY;
    }
}

// The sheet closed, with the HUD, port HUD or a toast: RmlUi is updated and rendered only when what they show changed,
// or while a toast moves. Between, the frame before's draw data is drawn again, its bakes already drawn.
void Overlay::draw_closed(const sl_ui_frame_desc& desc, bool hud, bool port_hud, double delta, sl_result& result) {
    bool changed = fit(desc) || !kept_;
    if (!closed_) {
        closed_ = true;
        document_->SetClass("closed", true);
        changed = true;
    }
    if (hud != hud_shown_) {
        hud_shown_ = hud;
        hud_element_->SetClass("hidden", !hud);
        hud_next_ = 0;
        changed = true;
    }
    if (port_hud != port_hud_shown_) {
        port_hud_shown_ = port_hud;
        port_hud_element_->SetClass("hidden", !port_hud);
        changed = true;
    }
    if (hud && clock_ >= hud_next_) {
        char text[512];
        hud_panel_.write(*stats_, window_, text, sizeof text);
        changed = hud_text_.apply(text) || changed;
        hud_next_ = clock_ + Hud::interval_seconds;
    }
    if (port_hud)
        changed = port_hud_text_.apply(port_hud_rml_.view()) || changed;
    changed = set_plain() || changed;
    const bool plain = document_->IsClassSet("plain");
    changed = changed || restarted_ || (toast_until_ > 0 && !plain);
    pending_ += delta;
    if (!changed) {
        draw_.bakes = nullptr; // drawn already: their textures live on
        draw_.bake_count = 0;
        draw_.same = true;
        return;
    }
    system_.advance(pending_);
    pending_ = 0;
    render_frame(static_cast<float>(desc.width), static_cast<float>(desc.height), result);
}

bool Overlay::build() {
    refresh_settings();
    order_pages();
    Page* page = current_page();
    if (!page)
        return true;
    const bool opened = page->drawn_frame != frame_ - 1;
    page->drawn_frame = frame_;
    if (opened) { // it fades in anew
        page_element_->SetClass("again", !page_element_->IsClassSet("again"));
        restarted_ = true;
    }
    // A field whose element was replaced, or that lost RmlUi's focus some other way, is no longer edited.
    if (editing() && context_->GetFocusElement() != edited())
        end_edit(true);

    if (compact_ != compact_class_) {
        compact_class_ = compact_;
        sheet_element_->SetClass("compact", compact_);
    }
    bool ok = write_body(*page, opened);
    if (!compact_)
        ok = write_rail() && ok; // the compact sheet has none
    ok = write_sheet(*page) && ok;
    if (popup_row_[0]) {
        if (body_.find_stop(popup_row_) < 0)
            close_popup();
        else if (popup_dirty_)
            write_popup();
    }
    if (osk_open_) {
        if (!editing())
            close_osk();
        else if (osk_dirty_)
            write_osk();
    }
    if (scroll_focus_) {
        scroll_focus_ = false;
        if (Rml::Element* focused = focus_id_[0] ? document_->GetElementById(focus_id_) : nullptr)
            focused->ScrollIntoView(
                Rml::ScrollIntoViewOptions(Rml::ScrollAlignment::Nearest, Rml::ScrollAlignment::Nearest));
    }
    return ok;
}

// ---- Pages ----

void Overlay::refresh_settings() {
    rules_.refresh();
    const uint32_t count = sl_settings_count();
    if (count == settings_seen_ && rules_.generation() == rules_seen_)
        return;
    settings_seen_ = count;
    rules_seen_ = rules_.generation();
    uint32_t keys = 0;
    for (uint32_t p = 0; p < layout_page_count(); ++p)
        for (uint32_t s = 0; s < layout_pages()[p].section_count; ++s)
            keys += layout_pages()[p].sections[s].key_count;
    if (!layout_settings_.resize(keys)) {
        layout_settings_.clear();
        settings_seen_ = UINT32_MAX; // tried again next frame
    } else {
        uint32_t at = 0;
        for (uint32_t p = 0; p < layout_page_count(); ++p)
            for (uint32_t s = 0; s < layout_pages()[p].section_count; ++s)
                for (uint32_t k = 0; k < layout_pages()[p].sections[s].key_count; ++k)
                    layout_settings_[at++] = sl_settings_find(layout_pages()[p].sections[s].keys[k]);
    }
    if (!list_other(other_, rules_))
        settings_seen_ = UINT32_MAX;
}

// The first of a layout page's keys in layout_settings_.
static uint32_t layout_first(uint32_t page) {
    uint32_t at = 0;
    for (uint32_t p = 0; p < page; ++p)
        for (uint32_t s = 0; s < layout_pages()[p].section_count; ++s)
            at += layout_pages()[p].sections[s].key_count;
    return at;
}

template <typename Fn>
void Overlay::for_each_setting(Page& page, Fn&& fn) {
    switch (page.kind) {
    case Kind::layout: {
        const LayoutPage& layout = layout_pages()[page.layout];
        uint32_t at = layout_first(page.layout);
        for (uint32_t s = 0; s < layout.section_count; ++s)
            for (uint32_t k = 0; k < layout.sections[s].key_count; ++k, ++at)
                if (at < layout_settings_.size() && shown(layout_settings_[at]))
                    fn(layout_settings_[at]);
        break;
    }
    case Kind::other:
        for (const OtherSetting& other : other_)
            fn(other.setting);
        break;
    case Kind::items: {
        const uint32_t count = sl_settings_count();
        for (Item& item : page.items) {
            if (item.type != SL_UI_ITEM_SETTING)
                continue;
            // Settings are never unregistered, so a key found stays found; one not found is looked up again when
            // another setting registers.
            if (!item.setting.id && item.looked_up_at != count) {
                item.setting = sl_settings_find(item.text.c_str());
                item.looked_up_at = count;
            }
            if (shown(item.setting))
                fn(item.setting);
        }
        break;
    }
    case Kind::markup:
        for (const sl_setting& setting : page.markup.settings)
            if (shown(setting))
                fn(setting);
        break;
    case Kind::players: {
        const sl_setting seats = sl_settings_find("sonar.input.seats");
        const sl_setting rumble = sl_settings_find("sonar.input.rumble");
        if (shown(seats))
            fn(seats);
        if (shown(rumble))
            fn(rumble);
        break;
    }
    case Kind::texture_packs: {
        const sl_setting tp = sl_settings_find("sonar.video.texture_packs");
        if (shown(tp))
            fn(tp);
        break;
    }
    case Kind::saves:
    case Kind::mods:
    case Kind::stats:
    case Kind::classes: break;
    }
    for (uint32_t i = 0; i < section_count_; ++i)
        if (sections_[i]->page_id == page.id)
            for (const sl_setting& setting : sections_[i]->markup.settings)
                if (shown(setting))
                    fn(setting);
}

bool Overlay::page_shown(Page& page) {
    if (page.hidden)
        return false;
    if (page.kind == Kind::other)
        return !other_.empty();
    if (page.kind == Kind::players)
        return sl_input_is_initialized() != 0;
    if (page.kind == Kind::texture_packs)
        return sl_render_is_initialized() != 0 || sl_settings_find("sonar.video.texture_packs").id != 0;
    if (page.kind == Kind::mods)
        return sonar::fs::global_file_system().running();
    if (page.kind != Kind::layout)
        return true;
    if (has_page_sections(page.id))
        return true;
    bool any = false;
    for_each_setting(page, [&](sl_setting) { any = true; });
    return any;
}

uint32_t Overlay::page_changes(Page& page) {
    uint32_t changed = 0;
    for_each_setting(page, [&](sl_setting setting) { changed += snapshot_.changed(setting) ? 1 : 0; });
    return changed;
}

void Overlay::order_pages() {
    shown_count_ = 0;
    if (compact_ && !compact_port_) {
        for (uint32_t i = 0; i < compact_count_; ++i)
            if (Page* page = find(compact_pages_[i]); page && page_shown(*page))
                shown_[shown_count_++] = page;
        return;
    }
    const int last = rank_of(static_cast<int>(Kind::classes));
    for (int rank = 0; rank <= last; ++rank)
        for (uint32_t i = 0; i < page_count_; ++i) {
            Page& page = *pages_[i];
            const bool port = page.kind == Kind::items || page.kind == Kind::markup;
            if (rank_of(static_cast<int>(page.kind)) == rank && (!compact_ || port) && page_shown(page))
                shown_[shown_count_++] = &page;
        }
}

Overlay::Page* Overlay::current_page() {
    const uint32_t before = current_id_;
    if (select_request_) {
        for (uint32_t i = 0; i < shown_count_; ++i)
            if (shown_[i]->id == select_request_)
                current_id_ = select_request_;
        select_request_ = 0;
    }
    Page* page = nullptr;
    for (uint32_t i = 0; i < shown_count_; ++i)
        if (shown_[i]->id == current_id_) {
            page = shown_[i];
            current_at_ = i;
        }
    if (!page && shown_count_) {
        // The page shown left the rail: the one now in its place, the next.
        current_at_ = current_at_ < shown_count_ ? current_at_ : shown_count_ - 1;
        page = shown_[current_at_];
        current_id_ = page->id;
    }
    if (current_id_ != before) {
        // Another page: its first stop, its top, nothing left open.
        if (editing())
            end_edit(true);
        close_popup();
        end_drag();
        focus_id_[0] = '\0';
        focus_index_ = 0;
        page_element_->SetScrollTop(0);
    }
    return page;
}

bool Overlay::write_body(Page& page, bool opened) {
    body_.begin();
    if (pending_drop_.active)
        write_drop_prompt();
    const bool has_sections = has_page_sections(page.id);
    if (has_sections)
        write_page_sections(page, true, opened);
    char id[sizeof Stop::id];
    if (!page_body_replaced(page.id)) {
        switch (page.kind) {
        case Kind::layout: {
            const LayoutPage& layout = layout_pages()[page.layout];
            uint32_t at = layout_first(page.layout);
            for (uint32_t s = 0; s < layout.section_count; ++s) {
                const LayoutSection& section = layout.sections[s];
                bool open = false;
                for (uint32_t k = 0; k < section.key_count; ++k, ++at) {
                    const sl_setting setting = at < layout_settings_.size() ? layout_settings_[at] : sl_setting{0};
                    if (!shown(setting))
                        continue;
                    if (!open) {
                        std::snprintf(id, sizeof id, "l%u-%u", page.layout, s);
                        open_section(body_, id, section.title);
                    }
                    std::snprintf(id, sizeof id, "s%u", setting.id);
                    (void)write_setting(body_, setting, id, !open, snapshot_, rules_);
                    open = true;
                }
                if (open)
                    close_section(body_);
            }
            break;
        }
        case Kind::other: {
            bool open = false, first = true;
            uint32_t section = 0;
            for (const OtherSetting& other : other_) {
                if (other.section[0] || !open) {
                    if (open)
                        close_section(body_);
                    std::snprintf(id, sizeof id, "o%u", section++);
                    open_section(body_, id, other.section);
                    open = true;
                    first = true;
                }
                std::snprintf(id, sizeof id, "s%u", other.setting.id);
                if (write_setting(body_, other.setting, id, first, snapshot_, rules_))
                    first = false;
            }
            if (open)
                close_section(body_);
            break;
        }
        case Kind::players: players_page_.write(body_, snapshot_, rules_); break;
        case Kind::items: write_items(page); break;
        case Kind::markup: write_markup(page); break;
        case Kind::saves:
            saves_shown_ = true;
            saves_page_.write(body_, opened, has_sections);
            break;
        case Kind::texture_packs: texture_packs_page_.write(body_, opened, snapshot_, rules_); break;
        case Kind::mods: mods_page_.write(body_, opened); break;
        case Kind::stats:
            stats_page_.write(body_, *stats_, window_, has_snaps_ ? snap_counts_ : nullptr, system_.GetElapsedTime(),
                              opened, sl_settings_get_bool(hud_) != 0);
            break;
        case Kind::classes:
            classes_shown_ = true;
            want_classes(true);
            classes_page_.write(body_, *classes_);
            break;
        }
    }
    if (has_sections)
        write_page_sections(page, false, opened);
    const bool port_modal = compact_ && page.kind == Kind::markup && page.markup.settings.empty();
    if (!port_modal) {
        Stop footer = action_stop(StopKind::button, "undo", nullptr);
        std::snprintf(footer.id, sizeof footer.id, "undo");
        body_.extra_stop(footer);
        footer = action_stop(StopKind::button, "reset", nullptr);
        std::snprintf(footer.id, sizeof footer.id, "reset");
        body_.extra_stop(footer);
    }

    // The focus: the same stop as before, else the one now in its place.
    const int count = static_cast<int>(body_.stop_count());
    int at = focus_id_[0] ? body_.find_stop(focus_id_) : -1;
    if (at < 0)
        at = count == 0 ? -1 : focus_index_ < 0 ? 0 : focus_index_ >= count ? count - 1 : focus_index_;
    focus_index_ = at;
    if (at >= 0)
        std::snprintf(focus_id_, sizeof focus_id_, "%s", body_.stops()[at].id);
    body_.move_focus(at);
    if (body_page_ != page.id) {
        body_page_ = page.id;
        body_.forget();
    }
    if (!body_.apply(body_element_))
        return false;
    if (page.kind == Kind::stats)
        stats_page_.after(body_element_);
    return true;
}

void Overlay::write_items(Page& page) {
    const uint32_t count = sl_settings_count();
    char id[sizeof Stop::id];
    bool open = false, first = true;
    uint32_t section = 0;
    const auto ensure_open = [&](const char* title) {
        if (open)
            close_section(body_);
        std::snprintf(id, sizeof id, "p%u", section++);
        open_section(body_, id, title);
        open = true;
        first = true;
    };
    for (size_t i = 0; i < page.items.size(); ++i) {
        Item& item = page.items[i];
        switch (item.type) {
        case SL_UI_ITEM_SECTION: ensure_open(item.text.c_str()); break;
        case SL_UI_ITEM_TEXT:
            if (!open)
                ensure_open(nullptr);
            body_.leaf("div", nullptr, first ? "text first" : "text");
            body_.text(item.text.view());
            first = false;
            break;
        case SL_UI_ITEM_SETTING: {
            if (!item.setting.id && item.looked_up_at != count) {
                item.setting = sl_settings_find(item.text.c_str());
                item.looked_up_at = count;
            }
            if (!shown(item.setting))
                break;
            if (!open)
                ensure_open(nullptr);
            // A key named twice on the page: each row its own id.
            uint32_t repeat = 0;
            for (size_t j = 0; j < i; ++j)
                repeat += page.items[j].type == SL_UI_ITEM_SETTING && page.items[j].setting.id == item.setting.id;
            if (repeat)
                std::snprintf(id, sizeof id, "s%u-%u", item.setting.id, repeat);
            else
                std::snprintf(id, sizeof id, "s%u", item.setting.id);
            if (write_setting(body_, item.setting, id, first, snapshot_, rules_))
                first = false;
            break;
        }
        }
    }
    if (open)
        close_section(body_);
}

void Overlay::write_markup(Page& page) {
    const Markup::Checkpoint mark = body_.checkpoint();
    if (write_markup_page(writer_, body_, snapshot_, rules_, page.markup, page.write, page.user)) {
        page.markup.fault_logged = false;
        return;
    }
    if (!page.markup.fault_logged) {
        page.markup.fault_logged = true;
        SL_LOG(SL_LOG_WARN, "ui", "The page \"%s\" could not be drawn: %s", page.title, writer_.fault);
    }
    // Its one line instead, with nothing of the port's to act on.
    body_.rollback(mark);
    page.markup.controls.clear();
    page.markup.settings.clear();
    open_section(body_, "pm-fault", nullptr);
    body_.leaf("div", "pm-fault-text", "text first");
    body_.text("This page could not be drawn");
    close_section(body_);
}

void Overlay::write_page_sections(const Page& page, bool before, bool opened) {
    PageSection* list[SL_UI_MAX_PAGE_SECTIONS];
    uint32_t count = 0;
    for (uint32_t i = 0; i < section_count_; ++i) {
        PageSection* sec = sections_[i];
        const bool is_before = (sec->flags & SL_UI_SECTION_BEFORE) != 0;
        if (sec->page_id == page.id && is_before == before)
            list[count++] = sec;
    }
    for (uint32_t i = 1; i < count; ++i) {
        PageSection* cur = list[i];
        uint32_t j = i;
        while (j > 0 &&
               (list[j - 1]->order > cur->order || (list[j - 1]->order == cur->order && list[j - 1]->seq > cur->seq))) {
            list[j] = list[j - 1];
            --j;
        }
        list[j] = cur;
    }
    for (uint32_t i = 0; i < count; ++i) {
        PageSection& sec = *list[i];
        const Markup::Checkpoint mark = body_.checkpoint();
        if (write_page_section(writer_, body_, snapshot_, rules_, sec.markup, sec.id, sec.write, sec.user, opened)) {
            sec.markup.fault_logged = false;
            continue;
        }
        if (!sec.markup.fault_logged) {
            sec.markup.fault_logged = true;
            SL_LOG(SL_LOG_WARN, "ui", "Section %u on \"%s\" could not be drawn: %s", sec.id, page.title, writer_.fault);
        }
        body_.rollback(mark);
        sec.markup.controls.clear();
        sec.markup.settings.clear();
        char fid[32], tid[32];
        std::snprintf(fid, sizeof fid, "sec%u-fault", sec.id);
        std::snprintf(tid, sizeof tid, "sec%u-fault-text", sec.id);
        open_section(body_, fid, nullptr);
        body_.leaf("div", tid, "text first");
        body_.text("This section could not be drawn");
        close_section(body_);
    }
}

bool Overlay::write_rail() {
    rail_.begin();
    int group = -1;
    char id[24];
    for (uint32_t i = 0; i < shown_count_; ++i) {
        Page& page = *shown_[i];
        const int g = group_of(static_cast<int>(page.kind));
        if (g != group) {
            group = g;
            rail_.leaf("div", nullptr, "navlabel");
            const char* app = runtime_app_name();
            rail_.text(g == 0                                          ? "Game"
                       : g == 2                                        ? "Developer"
                       : (app[0] && std::strcmp(app, "sonarlib") != 0) ? app
                                                                       : "Port");
        }
        const char* glyph = page.kind == Kind::layout                               ? layout_pages()[page.layout].icon
                            : page.kind == Kind::players                            ? look_players.icon
                            : page.kind == Kind::other                              ? look_other.icon
                            : page.kind == Kind::items || page.kind == Kind::markup ? look_port.icon
                            : page.kind == Kind::saves                              ? look_saves.icon
                            : page.kind == Kind::texture_packs                      ? look_texture_packs.icon
                            : page.kind == Kind::mods                               ? look_mods.icon
                            : page.kind == Kind::stats                              ? look_stats.icon
                                                                                    : look_classes.icon;
        std::snprintf(id, sizeof id, "nav-%u", page.id);
        rail_.leaf("div", id, page.id == current_id_ ? "nav current" : "nav");
        rail_.format("<span class=\"icon\">%s</span><span class=\"title\">", glyph);
        rail_.text(page.title);
        rail_.raw("</span>");
        if (const uint32_t changed = page_changes(page))
            rail_.format("<span class=\"count\">%u</span>", changed);
    }
    return rail_.apply(rail_element_);
}

bool Overlay::write_sheet(Page& page) {
    bool ok = true;
    scratch_.clear();
    ok = append_escaped(scratch_, page.title) && ok;
    title_.apply(scratch_.view());

    scratch_.clear();
    if (!page.lede.empty()) {
        ok = append_escaped(scratch_, page.lede.view()) && ok;
    } else
        switch (page.kind) {
        case Kind::layout: ok = scratch_.append(layout_pages()[page.layout].lede) && ok; break;
        case Kind::players: ok = scratch_.append(look_players.lede) && ok; break;
        case Kind::other: ok = scratch_.append(look_other.lede) && ok; break;
        case Kind::items: {
            const char* app = runtime_app_name();
            ok = append_escaped(scratch_, app[0] ? app : "The port") && scratch_.append(look_port.lede) && ok;
            break;
        }
        case Kind::markup: break; // none but the port's
        case Kind::saves: ok = scratch_.append(look_saves.lede) && ok; break;
        case Kind::texture_packs: ok = scratch_.append(look_texture_packs.lede) && ok; break;
        case Kind::mods: ok = scratch_.append(look_mods.lede) && ok; break;
        case Kind::stats: ok = scratch_.append(look_stats.lede) && ok; break;
        case Kind::classes: ok = scratch_.append(look_classes.lede) && ok; break;
        }
    lede_.apply(scratch_.view());

    // The details: the focused setting's, on the pages that have settings.
    bool section_settings = false;
    for (uint32_t i = 0; i < section_count_; ++i)
        if (sections_[i]->page_id == page.id && !sections_[i]->markup.settings.empty()) {
            section_settings = true;
            break;
        }
    const bool settings = page.kind == Kind::layout || page.kind == Kind::other || page.kind == Kind::items ||
                          (page.kind == Kind::markup && !page.markup.settings.empty()) || section_settings;
    if (settings != details_shown_) {
        details_shown_ = settings;
        details_element_->SetClass("hidden", !settings);
    }
    scratch_.clear();
    const Stop* focused = focus_index_ >= 0 && static_cast<uint32_t>(focus_index_) < body_.stop_count()
                              ? &body_.stops()[focus_index_]
                              : nullptr;
    if (settings) {
        if (focused && focused->kind == StopKind::setting)
            ok = write_details(scratch_, sl_setting{focused->setting}, rules_) && ok;
        else
            ok = scratch_.append("<div class=\"note\">Choose a setting to see what it does.</div>") && ok;
        details_.apply(scratch_.view());
    }

    // The footer.
    const bool port_modal = compact_ && page.kind == Kind::markup && page.markup.settings.empty();
    const uint32_t changed = snapshot_.changed_count(rules_);
    char text[160];
    if (port_modal)
        text[0] = '\0';
    else if (changed == 0)
        std::snprintf(text, sizeof text, "No changes");
    else
        std::snprintf(text, sizeof text, "%u setting%s changed since the overlay opened", changed,
                      changed == 1 ? "" : "s");
    status_.apply(text);

    bool has_settings = false;
    for_each_setting(page, [&](sl_setting) { has_settings = true; });
    const bool undo_focus = !port_modal && focused && std::strcmp(focused->id, "undo") == 0;
    const bool reset_focus = !port_modal && focused && std::strcmp(focused->id, "reset") == 0;
    std::snprintf(text, sizeof text, "btn%s%s%s", port_modal ? " hidden" : "", changed ? "" : " off",
                  undo_focus ? " focus" : "");
    if (undo_class_.view() != text) {
        ok = undo_class_.assign(text) && ok;
        undo_element_->SetClassNames(text);
    }
    std::snprintf(text, sizeof text, "btn%s%s%s", port_modal ? " hidden" : "", has_settings ? "" : " off",
                  reset_focus ? " focus" : "");
    if (reset_class_.view() != text) {
        ok = reset_class_.assign(text) && ok;
        reset_element_->SetClassNames(text);
    }

    char close[40];
    if (toggle_key_ >= 58 && toggle_key_ <= 69)
        std::snprintf(close, sizeof close, "F%u", toggle_key_ - 57);
    else
        std::snprintf(close, sizeof close, "Esc");
    // Pages only when there is another to go to.
    const bool pages = shown_count_ > 1;
    char hints[768];
    if (device_ == Device::gamepad) {
        // The pad's own glyphs: Xbox's and Nintendo's letters as their labels have them, PlayStation's shapes from the
        // icon font, and words for any other pad.
        char face[3][48];
        const char* left = "L";
        const char* right = "R";
        switch (pad_family_) {
        case 1: // Xbox
        case 3: // Nintendo
            for (int i = 0; i < 3; ++i)
                std::snprintf(face[i], sizeof face[i], "%c", pad_face_[i] ? pad_face_[i] : '?');
            if (pad_family_ == 1) {
                left = "LB";
                right = "RB";
            }
            break;
        case 2: // PlayStation: cross, circle, triangle
            std::snprintf(face[0], sizeof face[0], "<span class=\"icon\">&#xe1b2;</span>");
            std::snprintf(face[1], sizeof face[1], "<span class=\"icon\">&#xe076;</span>");
            std::snprintf(face[2], sizeof face[2], "<span class=\"icon\">&#xe192;</span>");
            left = "L1";
            right = "R1";
            break;
        default:
            std::snprintf(face[0], sizeof face[0], "Bottom");
            std::snprintf(face[1], sizeof face[1], "Right");
            std::snprintf(face[2], sizeof face[2], "Top");
            break;
        }
        char page_hint[160] = "";
        if (pages)
            std::snprintf(
                page_hint, sizeof page_hint,
                "<span class=\"hint\"><span class=\"kbd\">%s</span><span class=\"kbd\">%s</span> Pages</span>", left,
                right);
        char undo_hint[128] = "";
        if (!port_modal)
            std::snprintf(undo_hint, sizeof undo_hint, "<span class=\"hint\"><span class=\"kbd\">%s</span> Undo</span>",
                          face[2]);
        std::snprintf(hints, sizeof hints,
                      "<span class=\"hint\"><span class=\"kbd\">D-pad</span> Move</span>"
                      "<span class=\"hint\"><span class=\"kbd\">%s</span> %s</span>"
                      "<span class=\"hint\"><span class=\"kbd\">%s</span> Back</span>%s%s",
                      face[0], (focused && focused->kind == StopKind::field) ? "Edit" : "Choose", face[1], undo_hint,
                      page_hint);
    } else if (port_modal) {
        const bool on_field = focused && focused->kind == StopKind::field;
        std::snprintf(hints, sizeof hints,
                      "<span class=\"hint\"><span class=\"kbd\">&#x2191;&#x2193;</span> Move</span>"
                      "<span class=\"hint\"><span class=\"kbd\">Enter</span> %s</span>%s"
                      "<span class=\"hint\"><span class=\"kbd\">Esc</span> Back</span>",
                      on_field ? "Edit" : "Choose",
                      on_field ? "<span class=\"hint\"><span class=\"kbd\">Ctrl+C/V</span> Copy/Paste</span>" : "");
    } else {
        std::snprintf(
            hints, sizeof hints,
            "<span class=\"hint\"><span class=\"kbd\">&#x2191;&#x2193;</span> Move</span>"
            "<span class=\"hint\"><span class=\"kbd\">&#x2190;&#x2192;</span> Change</span>%s"
            "<span class=\"hint\"><span class=\"kbd\">%s</span> Close</span>",
            pages ? "<span class=\"hint\"><span class=\"kbd\">Q</span><span class=\"kbd\">E</span> Pages</span>" : "",
            close);
    }
    hints_.apply(hints);
    return ok;
}

void Overlay::reset_page(Page& page) {
    bool any = false;
    for_each_setting(page, [&](sl_setting setting) {
        if (!setting_fixed(setting, rules_)) {
            (void)sl_settings_reset(setting);
            any = true;
        }
    });
    if (any)
        toast("Page reset to defaults");
}

// ---- Toasts ----

void Overlay::undo() {
    if (snapshot_.changed_count(rules_) == 0)
        return;
    snapshot_.undo(rules_);
    toast("Changes undone");
}

template <typename Fn>
void Overlay::changing(sl_setting setting, Fn&& change) {
    char before[sizeof drag_before_];
    if (!setting_notice(before, sizeof before, setting))
        before[0] = '\0';
    change();
    toast_change(setting, before);
}

void Overlay::toast_change(sl_setting setting, const char* before) {
    char after[sizeof drag_before_];
    if (setting_notice(after, sizeof after, setting) && std::strcmp(before, after) != 0)
        toast(after);
}

void Overlay::end_drag() {
    if (!drag_row_[0])
        return;
    drag_row_[0] = '\0';
    toast_change(sl_setting{drag_setting_}, drag_before_);
}

// A newer toast replaces the one showing; its animation's other name starts it anew (overlay.rcss).
void Overlay::toast(const char* text, bool warn) {
    if (!context_ || !text || !text[0] || !sl_settings_get_bool(toasts_))
        return;
    scratch_.clear();
    if (!append_escaped(scratch_, text))
        return;
    (void)toast_text_.apply(scratch_.view());
    toast_b_ = !toast_b_;
    toast_element_->SetClassNames(warn ? (toast_b_ ? "b warn" : "a warn") : (toast_b_ ? "b" : "a"));
    toast_row_element_->SetClass("hidden", false);
    toast_until_ = clock_ + toast_seconds;
    restarted_ = true;
}

void Overlay::end_toast() {
    toast_until_ = 0;
    toast_row_element_->SetClass("hidden", true);
}

// ---- Classes ----

void Overlay::want_classes(bool on) {
    if (on != classes_wanted_) {
        classes_wanted_ = on;
        classes_->want(on);
    }
}

void Overlay::set_classes_source(ClassesSource* source) {
    want_classes(false); // the next frame the page shows wants them from the new source
    classes_ = source ? source : &live_classes();
}

// ---- Page management ----

sl_result Overlay::add(Kind kind, const char* title, Page** out) {
    if (!title || !title[0] || std::strlen(title) >= SL_UI_TITLE_SIZE)
        return SL_ERROR_INVALID_ARGUMENT;
    if (building_ || page_count_ == SL_UI_MAX_PAGES)
        return SL_ERROR_BUSY;
    Page* page = mem_new<Page>();
    if (!page)
        return SL_ERROR_OUT_OF_MEMORY;
    page->id = next_page_id_++;
    page->kind = kind;
    std::memcpy(page->title, title, std::strlen(title) + 1);
    pages_[page_count_++] = page;
    *out = page;
    return SL_OK;
}

Overlay::Page* Overlay::find(uint32_t id) const {
    for (uint32_t i = 0; i < page_count_; ++i)
        if (id && pages_[i]->id == id)
            return pages_[i];
    return nullptr;
}

Overlay::PageSection* Overlay::find_section(uint32_t id) const {
    for (uint32_t i = 0; i < section_count_; ++i)
        if (id && sections_[i]->id == id)
            return sections_[i];
    return nullptr;
}

bool Overlay::has_page_sections(uint32_t page_id) const {
    for (uint32_t i = 0; i < section_count_; ++i)
        if (sections_[i]->page_id == page_id)
            return true;
    return false;
}

bool Overlay::page_body_replaced(uint32_t page_id) const {
    for (uint32_t i = 0; i < section_count_; ++i)
        if (sections_[i]->page_id == page_id && (sections_[i]->flags & SL_UI_SECTION_REPLACE) != 0)
            return true;
    return false;
}

sl_result Overlay::add_page(const sl_ui_page_desc& desc, sl_ui_page* out) {
    if (desc.item_count > SL_UI_MAX_PAGE_ITEMS || (desc.item_count && !desc.items))
        return SL_ERROR_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < desc.item_count; ++i) {
        const sl_ui_item& item = desc.items[i];
        if (!item.text ||
            (item.type != SL_UI_ITEM_SETTING && item.type != SL_UI_ITEM_SECTION && item.type != SL_UI_ITEM_TEXT))
            return SL_ERROR_INVALID_ARGUMENT;
    }
    Page* page = nullptr;
    const sl_result result = add(Kind::items, desc.title, &page);
    if (result != SL_OK)
        return result;
    bool ok = page->items.reserve(desc.item_count);
    for (uint32_t i = 0; ok && i < desc.item_count; ++i) {
        Item* item = page->items.emplace_back();
        ok = item && item->text.assign(desc.items[i].text);
        if (ok)
            item->type = desc.items[i].type;
    }
    if (!ok) {
        (void)remove_page(sl_ui_page{page->id});
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (desc.lede && !page->lede.assign(desc.lede)) {
        (void)remove_page(sl_ui_page{page->id});
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (out)
        *out = sl_ui_page{page->id};
    return SL_OK;
}

sl_result Overlay::add_markup_page(const sl_ui_markup_page_desc& desc, sl_ui_page* out) {
    if (!desc.write)
        return SL_ERROR_INVALID_ARGUMENT;
    Page* page = nullptr;
    const sl_result result = add(Kind::markup, desc.title, &page);
    if (result != SL_OK)
        return result;
    page->write = desc.write;
    page->act = desc.act;
    page->field = desc.field;
    page->user = desc.user;
    if (desc.lede && !page->lede.assign(desc.lede)) {
        (void)remove_page(sl_ui_page{page->id});
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (out)
        *out = sl_ui_page{page->id};
    return SL_OK;
}

sl_result Overlay::add_page_section(sl_ui_page page_handle, const sl_ui_section_desc& desc, sl_ui_section* out) {
    if (!desc.write || (desc.flags & ~(SL_UI_SECTION_BEFORE | SL_UI_SECTION_REPLACE)) || !find(page_handle.id))
        return SL_ERROR_INVALID_ARGUMENT;
    if (building_ || section_count_ == SL_UI_MAX_PAGE_SECTIONS)
        return SL_ERROR_BUSY;
    PageSection* sec = mem_new<PageSection>();
    if (!sec)
        return SL_ERROR_OUT_OF_MEMORY;
    sec->id = next_section_id_++;
    sec->page_id = page_handle.id;
    sec->flags = desc.flags;
    sec->order = desc.order;
    sec->seq = next_section_seq_++;
    sec->write = desc.write;
    sec->act = desc.act;
    sec->field = desc.field;
    sec->user = desc.user;
    sections_[section_count_++] = sec;
    if (out)
        *out = sl_ui_section{sec->id};
    return SL_OK;
}

sl_result Overlay::remove_page_section(sl_ui_section handle) {
    if (building_)
        return SL_ERROR_BUSY;
    for (uint32_t i = 0; i < section_count_; ++i) {
        if (!handle.id || sections_[i]->id != handle.id)
            continue;
        mem_delete(sections_[i]);
        for (uint32_t j = i + 1; j < section_count_; ++j)
            sections_[j - 1] = sections_[j];
        sections_[--section_count_] = nullptr;
        return SL_OK;
    }
    return SL_ERROR_INVALID_ARGUMENT;
}

sl_result Overlay::remove_page(sl_ui_page handle) {
    if (building_)
        return SL_ERROR_BUSY;
    for (uint32_t i = 0; i < page_count_; ++i) {
        Page* page = pages_[i];
        if (!handle.id || page->id != handle.id)
            continue;
        if (page->kind != Kind::items && page->kind != Kind::markup)
            return SL_ERROR_INVALID_ARGUMENT;
        for (uint32_t s = 0; s < section_count_;) {
            if (sections_[s]->page_id == handle.id) {
                mem_delete(sections_[s]);
                for (uint32_t k = s + 1; k < section_count_; ++k)
                    sections_[k - 1] = sections_[k];
                sections_[--section_count_] = nullptr;
            } else {
                ++s;
            }
        }
        mem_delete(page);
        for (uint32_t j = i + 1; j < page_count_; ++j)
            pages_[j - 1] = pages_[j];
        pages_[--page_count_] = nullptr;
        // The rail drops it at the next frame; until then nothing points at it.
        for (uint32_t j = 0; j < shown_count_; ++j)
            if (shown_[j] == page) {
                for (uint32_t k = j + 1; k < shown_count_; ++k)
                    shown_[k - 1] = shown_[k];
                --shown_count_;
                break;
            }
        return SL_OK;
    }
    return SL_ERROR_INVALID_ARGUMENT;
}

sl_ui_page Overlay::find_page(const char* title) const {
    if (title)
        for (uint32_t i = 0; i < page_count_; ++i)
            if (std::strcmp(pages_[i]->title, title) == 0)
                return sl_ui_page{pages_[i]->id};
    return sl_ui_page{0};
}

sl_result Overlay::select_page(sl_ui_page handle) {
    Page* page = find(handle.id);
    if (!page || page->hidden)
        return SL_ERROR_INVALID_ARGUMENT;
    if (compact_) {
        bool listed = compact_port_ && (page->kind == Kind::items || page->kind == Kind::markup);
        for (uint32_t i = 0; !compact_port_ && i < compact_count_; ++i)
            listed = listed || compact_pages_[i] == handle.id;
        if (!listed)
            return SL_ERROR_INVALID_ARGUMENT;
    }
    select_request_ = handle.id;
    return SL_OK;
}

sl_result Overlay::set_page_hidden(sl_ui_page handle, bool hidden) {
    Page* page = find(handle.id);
    if (!page)
        return SL_ERROR_INVALID_ARGUMENT;
    page->hidden = hidden;
    return SL_OK;
}

sl_result Overlay::set_setting_rule(const sl_ui_setting_rule& rule) { return rules_.set(rule); }

sl_result Overlay::open(const sl_ui_open_desc* desc) {
    if (!desc) {
        set_visible(true);
        return SL_OK;
    }
    const bool compact = (desc->flags & SL_UI_OPEN_COMPACT) != 0;
    if ((desc->flags & ~SL_UI_OPEN_COMPACT) || (!compact && (desc->pages || desc->page_count)) ||
        desc->page_count > SL_UI_MAX_PAGES || (desc->page_count && !desc->pages) || (desc->pages && !desc->page_count))
        return SL_ERROR_INVALID_ARGUMENT;
    const auto port = [](const Page& page) { return page.kind == Kind::items || page.kind == Kind::markup; };
    for (uint32_t i = 0; i < desc->page_count; ++i) {
        const Page* page = find(desc->pages[i].id);
        if (!page || page->hidden)
            return SL_ERROR_INVALID_ARGUMENT;
        for (uint32_t j = 0; j < i; ++j)
            if (desc->pages[j].id == desc->pages[i].id)
                return SL_ERROR_INVALID_ARGUMENT;
    }
    // The page shown first: the one asked for, in the list, or the first listed.
    uint32_t first = 0;
    if (desc->page.id) {
        const Page* page = find(desc->page.id);
        if (!page || page->hidden)
            return SL_ERROR_INVALID_ARGUMENT;
        bool listed = !compact || (!desc->pages && port(*page));
        for (uint32_t i = 0; i < desc->page_count; ++i)
            listed = listed || desc->pages[i].id == desc->page.id;
        if (!listed)
            return SL_ERROR_INVALID_ARGUMENT;
        first = desc->page.id;
    } else if (compact && desc->pages) {
        first = desc->pages[0].id;
    } else if (compact) {
        for (uint32_t i = 0; !first && i < page_count_; ++i)
            if (port(*pages_[i]) && !pages_[i]->hidden)
                first = pages_[i]->id;
        if (!first)
            return SL_ERROR_INVALID_ARGUMENT; // the port has no page to show
    }
    compact_ = compact;
    compact_port_ = compact && !desc->pages;
    compact_count_ = compact_port_ ? 0 : desc->page_count;
    for (uint32_t i = 0; i < compact_count_; ++i)
        compact_pages_[i] = desc->pages[i].id;
    if (first)
        select_request_ = first;
    set_visible(true);
    return SL_OK;
}

// ---- The theme ----

sl_result Overlay::set_theme_token(const char* name, const char* value) {
    uint32_t at = token_count;
    for (uint32_t i = 0; name && i < token_count; ++i)
        if (std::strcmp(tokens[i].name, name) == 0)
            at = i;
    if (at == token_count || (value && !(tokens[at].length ? valid_length(value) : valid_color(value))))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!value)
        tokens_[at].reset();
    else if (!tokens_[at].assign(value))
        return SL_ERROR_OUT_OF_MEMORY;
    apply_theme();
    return SL_OK;
}

// Each token on body: the port's, else the one it follows at sonarlib's alpha or proportion, else sonarlib's.
void Overlay::apply_theme() {
    static_assert(token_count == sizeof tokens_ / sizeof tokens_[0]);
    if (!document_)
        return;
    for (uint32_t i = 0; i < token_count; ++i) {
        if (i == sheet_token_index)
            continue;
        const Token& token = tokens[i];
        char property[32], value[32];
        std::snprintf(property, sizeof property, "--%s", token.name);
        value[0] = '\0';
        if (!tokens_[i].empty()) {
            std::snprintf(value, sizeof value, "%s", tokens_[i].c_str());
        } else if (token.base >= 0 && !tokens_[token.base].empty()) {
            const char* base = tokens_[token.base].c_str();
            if (token.length) {
                std::snprintf(value, sizeof value, "%gdp",
                              static_cast<double>(std::strtof(base, nullptr) * token.scale));
            } else if (std::strlen(base) == 4) {
                std::snprintf(value, sizeof value, "#%c%c%c%c%c%c%s", base[1], base[1], base[2], base[2], base[3],
                              base[3], token.alpha);
            } else {
                std::snprintf(value, sizeof value, "#%.6s%s", base + 1, token.alpha);
            }
        }
        if (value[0])
            (void)document_->SetProperty(property, value);
        else
            document_->RemoveProperty(property);
    }
    apply_opacity();
}

void Overlay::apply_opacity() {
    if (!document_)
        return;
    const int64_t pct =
        opacity_.id ? std::clamp(sl_settings_get_int(opacity_), opacity_min, opacity_max) : opacity_default;
    applied_opacity_ = pct;
    const double factor = static_cast<double>(pct) / 100.0;
    const auto sheet_alpha = static_cast<uint8_t>(std::lround(factor * 255.0));
    const auto bar_alpha = static_cast<uint8_t>(std::lround(factor * 85.0));
    const auto rail_alpha = static_cast<uint8_t>(std::lround(factor * 56.0));
    const auto details_alpha = static_cast<uint8_t>(std::lround(factor * 40.0));
    const char* base = !tokens_[sheet_token_index].empty() ? tokens_[sheet_token_index].c_str() : default_sheet_rgb;
    char value[16];
    color_with_alpha(base, sheet_alpha, value);
    (void)document_->SetProperty("--sheet", value);
    std::snprintf(value, sizeof value, "#040d1c%02x", static_cast<unsigned>(bar_alpha));
    (void)document_->SetProperty("--sheet-bar", value);
    std::snprintf(value, sizeof value, "#040d1c%02x", static_cast<unsigned>(rail_alpha));
    (void)document_->SetProperty("--sheet-rail", value);
    std::snprintf(value, sizeof value, "#040d1c%02x", static_cast<unsigned>(details_alpha));
    (void)document_->SetProperty("--sheet-details", value);
}

void Overlay::sync_opacity() {
    if (!opacity_.id)
        return;
    const int64_t pct = std::clamp(sl_settings_get_int(opacity_), opacity_min, opacity_max);
    if (pct != applied_opacity_)
        apply_opacity();
}

sl_result Overlay::set_stylesheet(const char* rcss) {
    if (!document_)
        return SL_ERROR_NOT_INITIALIZED;
    const EmbeddedFile* own = find_embedded("overlay.rcss");
    if (!own)
        return SL_ERROR_OUT_OF_MEMORY;
    const Rml::String sheet(reinterpret_cast<const char*>(own->data), own->size);
    if (!rcss || !rcss[0]) {
        if (port_sheet_) {
            Rml::SharedPtr<Rml::StyleSheetContainer> alone = Rml::Factory::InstanceStyleSheetString(sheet);
            if (!alone)
                return SL_ERROR_OUT_OF_MEMORY;
            document_->SetStyleSheetContainer(alone);
            port_sheet_ = false;
        }
        return SL_OK;
    }
    if (std::strlen(rcss) > SL_UI_STYLESHEET_MAX_LEN)
        return SL_ERROR_INVALID_ARGUMENT;
    // The port's alone first: a fault RmlUi reports in it, or a file it would read, refuses it.
    const uint32_t faults = system_.faults(), opens = files_.opens();
    const Rml::String port(rcss);
    if (!Rml::Factory::InstanceStyleSheetString(port) || system_.faults() != faults || files_.opens() != opens)
        return SL_ERROR_INVALID_ARGUMENT;
    Rml::SharedPtr<Rml::StyleSheetContainer> both = Rml::Factory::InstanceStyleSheetString(sheet + "\n" + port);
    if (!both)
        return SL_ERROR_OUT_OF_MEMORY;
    document_->SetStyleSheetContainer(both);
    port_sheet_ = true;
    return SL_OK;
}

sl_result Overlay::set_hud(const char* rml) {
    if (!document_)
        return SL_ERROR_NOT_INITIALIZED;
    if (!rml || !rml[0]) {
        port_hud_rml_.clear();
        return SL_OK;
    }
    const size_t length = std::strlen(rml);
    if (length > SL_UI_HUD_MAX_LEN)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!port_hud_rml_.assign(std::string_view(rml, length)))
        return SL_ERROR_OUT_OF_MEMORY;
    return SL_OK;
}

sl_result Overlay::set_clipboard(const char* text) {
    system_.copy(text);
    return SL_OK;
}

sl_result Overlay::get_clipboard(char* out, size_t capacity) {
    if (!out || capacity == 0)
        return SL_ERROR_INVALID_ARGUMENT;
    Rml::String text;
    system_.GetClipboardText(text);
    std::snprintf(out, capacity, "%s", text.c_str());
    return SL_OK;
}

sl_result Overlay::add_font(const sl_ui_font_desc& desc) {
    if (!rml_)
        return SL_ERROR_NOT_INITIALIZED;
    if (!desc.data || desc.size == 0 || desc.weight > 1000 || (desc.flags & ~SL_UI_FONT_FALLBACK))
        return SL_ERROR_INVALID_ARGUMENT;
    if (building_)
        return SL_ERROR_BUSY;
    if (!fonts_.reserve(fonts_.size() + 1))
        return SL_ERROR_OUT_OF_MEMORY;
    uint8_t* data = mem_alloc_array<uint8_t>(desc.size);
    if (!data)
        return SL_ERROR_OUT_OF_MEMORY;
    std::memcpy(data, desc.data, desc.size);
    const Rml::String family(desc.family ? desc.family : "");
    const auto weight = desc.weight ? Rml::Style::FontWeight(desc.weight) : Rml::Style::FontWeight::Auto;
    if (!Rml::LoadFontFace(Rml::Span<const Rml::byte>(data, desc.size), family, Rml::Style::FontStyle::Normal, weight,
                           (desc.flags & SL_UI_FONT_FALLBACK) != 0)) {
        mem_free_array(data, desc.size);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    (void)fonts_.push_back(Font{data, desc.size}); // reserved above
    return SL_OK;
}

// ---- Drag-and-drop prompt ----

namespace {

bool drop_ends_with_ci(std::string_view text, std::string_view suffix) {
    if (text.size() < suffix.size())
        return false;
    const size_t off = text.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        char a = text[off + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z')
            a = static_cast<char>(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z')
            b = static_cast<char>(b + ('a' - 'A'));
        if (a != b)
            return false;
    }
    return true;
}

bool drop_starts_with_ci(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size())
        return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char a = text[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z')
            a = static_cast<char>(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z')
            b = static_cast<char>(b + ('a' - 'A'));
        if (a != b)
            return false;
    }
    return true;
}

bool is_dolphin_texture_file(std::string_view name) {
    return drop_starts_with_ci(name, "tex1_") && (drop_ends_with_ci(name, ".png") || drop_ends_with_ci(name, ".dds"));
}

bool scan_dir_for_textures(const char* dir, uint32_t depth, uint32_t& budget) {
    struct Ctx {
        const char* dir;
        uint32_t depth;
        uint32_t* budget;
        bool found = false;
        char subdirs[8][256];
        uint32_t subdir_count = 0;
    } ctx{dir, depth, &budget, false, {}, 0};
    (void)fs::host_list(
        dir,
        [](void* user, const char* name, bool is_dir) -> bool {
            auto* c = static_cast<Ctx*>(user);
            if (*c->budget == 0)
                return false;
            --(*c->budget);
            if (!is_dir) {
                if (is_dolphin_texture_file(name)) {
                    c->found = true;
                    return false;
                }
            } else if (c->depth > 0 && c->subdir_count < 8) {
                std::snprintf(c->subdirs[c->subdir_count++], 256, "%s", name);
            }
            return true;
        },
        &ctx);
    if (ctx.found)
        return true;
    for (uint32_t i = 0; i < ctx.subdir_count && budget > 0; ++i) {
        char child[SL_FS_PATH_SIZE];
        std::snprintf(child, sizeof child, "%s/%s", dir, ctx.subdirs[i]);
        if (scan_dir_for_textures(child, depth - 1, budget))
            return true;
    }
    return false;
}

void inspect_dropped_folder(const char* dir, bool& looks_mod, bool& looks_tex) {
    looks_mod = false;
    looks_tex = false;
    struct TopCtx {
        bool looks_mod = false;
        bool has_textures_dir = false;
        bool looks_tex = false;
        uint32_t seen = 0;
    } top;
    (void)fs::host_list(
        dir,
        [](void* user, const char* name, bool is_dir) -> bool {
            auto* c = static_cast<TopCtx*>(user);
            if (++c->seen > 256)
                return false;
            const std::string_view sv(name);
            if (!is_dir) {
                if (sv == "mod.toml")
                    c->looks_mod = true;
                else if (is_dolphin_texture_file(sv))
                    c->looks_tex = true;
            } else {
                if (sv == "files" || sv == "game")
                    c->looks_mod = true;
                else if (sv == "textures")
                    c->has_textures_dir = true;
            }
            return true;
        },
        &top);
    looks_mod = top.looks_mod || top.has_textures_dir;
    looks_tex = top.looks_tex;
    if (!looks_tex) {
        uint32_t budget = 512;
        looks_tex = scan_dir_for_textures(dir, 2, budget);
    }
}

} // namespace

sl_result Overlay::add_drop_handler(const sl_ui_drop_handler_desc& desc, sl_ui_drop_handler* out) {
    if (!desc.inspect || !desc.invoke)
        return SL_ERROR_INVALID_ARGUMENT;
    if (building_ || drop_handler_count_ == SL_UI_MAX_DROP_HANDLERS)
        return SL_ERROR_BUSY;
    DropHandler* handler = mem_new<DropHandler>();
    if (!handler)
        return SL_ERROR_OUT_OF_MEMORY;
    handler->id = next_drop_handler_id_++;
    handler->order = desc.order;
    handler->seq = next_drop_handler_seq_++;
    handler->inspect = desc.inspect;
    handler->invoke = desc.invoke;
    handler->user = desc.user;
    drop_handlers_[drop_handler_count_++] = handler;
    if (out)
        *out = sl_ui_drop_handler{handler->id};
    return SL_OK;
}

sl_result Overlay::remove_drop_handler(sl_ui_drop_handler handle) {
    if (!handle.id)
        return SL_ERROR_INVALID_ARGUMENT;
    if (building_)
        return SL_ERROR_BUSY;
    for (uint32_t i = 0; i < drop_handler_count_; ++i) {
        if (drop_handlers_[i]->id == handle.id) {
            if (pending_drop_.active) {
                for (uint32_t j = 0; j < pending_drop_.option_count; ++j)
                    if (pending_drop_.options[j].handler_id == handle.id) {
                        pending_drop_.active = false;
                        break;
                    }
            }
            mem_delete(drop_handlers_[i]);
            for (uint32_t j = i + 1; j < drop_handler_count_; ++j)
                drop_handlers_[j - 1] = drop_handlers_[j];
            drop_handlers_[--drop_handler_count_] = nullptr;
            return SL_OK;
        }
    }
    return SL_ERROR_INVALID_ARGUMENT;
}

void Overlay::flush_page_notices() {
    texture_packs_page_.poll_archive();
    mods_page_.poll_archive();
    bool warn = false;
    {
        char notice[SavesPage::notice_size];
        if (saves_page_.take_notice(notice, warn))
            toast(notice, warn);
    }
    {
        char notice[TexturePacksPage::notice_size];
        if (texture_packs_page_.take_notice(notice, warn))
            toast(notice, warn);
    }
    {
        char notice[ModsPage::notice_size];
        if (mods_page_.take_notice(notice, warn))
            toast(notice, warn);
    }
}

void Overlay::handle_drop_file(const char* raw_path) {
    if (!raw_path || !raw_path[0])
        return;
    std::string_view sv(raw_path);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
    if (sv.size() >= 2 && ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    while (sv.size() > 1 && (sv.back() == '/' || sv.back() == '\\'))
        sv.remove_suffix(1);
    if (sv.empty() || sv.size() >= SL_FS_PATH_SIZE)
        return;

    PendingDrop drop{};
    std::memcpy(drop.path, sv.data(), sv.size());
    drop.path[sv.size()] = '\0';

    const fs::HostEntry st = fs::host_stat(drop.path);
    if (st.kind == fs::HostKind::missing) {
        toast("Dropped path could not be found", true);
        return;
    }
    drop.is_directory = st.kind == fs::HostKind::directory;

    const size_t sep = sv.find_last_of("/\\");
    const std::string_view base = sep == std::string_view::npos ? sv : sv.substr(sep + 1);
    std::snprintf(drop.name, sizeof drop.name, "%.*s", static_cast<int>(base.size()), base.data());

    const auto add_option = [&](uint32_t handler_id, const char* id, const char* label, bool primary) {
        if (!id || !id[0] || !label || !label[0] || drop.option_count >= PendingDrop::max_options)
            return;
        PendingDrop::Option& opt = drop.options[drop.option_count++];
        opt.handler_id = handler_id;
        std::snprintf(opt.id, sizeof opt.id, "%s", id);
        std::snprintf(opt.label, sizeof opt.label, "%s", label);
        opt.primary = primary;
    };

    // Query registered kit/port drop handlers in (order, seq) order.
    DropHandler* ordered[SL_UI_MAX_DROP_HANDLERS];
    const uint32_t hcount = drop_handler_count_;
    for (uint32_t i = 0; i < hcount; ++i)
        ordered[i] = drop_handlers_[i];
    std::sort(ordered, ordered + hcount, [](const DropHandler* a, const DropHandler* b) {
        return a->order != b->order ? a->order < b->order : a->seq < b->seq;
    });
    const bool was_building = building_;
    building_ = true;
    for (uint32_t i = 0; i < hcount; ++i) {
        sl_ui_drop_offer offer{};
        ordered[i]->inspect(ordered[i]->user, drop.path, drop.is_directory ? 1 : 0, &offer);
        const uint32_t count = std::min<uint32_t>(offer.option_count, SL_UI_DROP_MAX_OPTIONS);
        if (count > 0 && !drop.summary[0] && offer.summary && offer.summary[0])
            std::snprintf(drop.summary, sizeof drop.summary, "%s", offer.summary);
        for (uint32_t k = 0; k < count; ++k)
            add_option(ordered[i]->id, offer.options[k].id, offer.options[k].label, offer.options[k].primary != 0);
    }
    building_ = was_building;

    // Built-in offers: folders (Texture Pack / Mod) and .slsave files.
    if (drop.is_directory) {
        bool looks_mod = false, looks_tex = false;
        inspect_dropped_folder(drop.path, looks_mod, looks_tex);
        if (looks_mod && !looks_tex) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Detected mod folder (mod.toml / files/). Existing files will not be altered.");
            add_option(0, "builtin-mod", "Add as Mod", true);
            add_option(0, "builtin-texpack", "Add as Texture Pack", false);
        } else if (looks_tex && !looks_mod) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary, "Detected Dolphin texture pack (tex1_*.png / .dds).");
            add_option(0, "builtin-texpack", "Add as Texture Pack", true);
            add_option(0, "builtin-mod", "Add as Mod", false);
        } else if (looks_mod && looks_tex) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Detected both mod files and textures. Choose how to load this folder:");
            add_option(0, "builtin-mod", "Add as Mod", true);
            add_option(0, "builtin-texpack", "Add as Texture Pack", false);
        } else if (drop.option_count == 0) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Folder dropped. Choose whether to load it as a Texture Pack or a Mod:");
            add_option(0, "builtin-texpack", "Add as Texture Pack", true);
            add_option(0, "builtin-mod", "Add as Mod", false);
        }
    } else if (drop_ends_with_ci(sv, ".slsave") && saves_page_.has_store()) {
        if (!drop.summary[0])
            std::snprintf(drop.summary, sizeof drop.summary,
                          "Sonarlib save container (.slsave). Existing saves will not be overwritten until you "
                          "confirm.");
        add_option(0, "builtin-slsave", "Open in Saves Importer", true);
    } else if (fs::is_archive_path(sv)) {
        fs::ArchiveHint hint;
        fs::inspect_archive(drop.path, hint);
        if (hint.inspected && hint.looks_mod && !hint.looks_texture_pack) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Archive with mod files (mod.toml / files/). Extracts automatically into your mods "
                              "folder without modifying the archive.");
            add_option(0, "builtin-archive-mod", "Extract & Install as Mod", true);
            add_option(0, "builtin-archive-texpack", "Extract & Install as Texture Pack", false);
        } else if (hint.inspected && hint.looks_texture_pack && !hint.looks_mod) {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Archive with Dolphin textures (tex1_*.png / .dds). Extracts automatically into your "
                              "textures folder without modifying the archive.");
            add_option(0, "builtin-archive-texpack", "Extract & Install as Texture Pack", true);
            add_option(0, "builtin-archive-mod", "Extract & Install as Mod", false);
        } else {
            if (!drop.summary[0])
                std::snprintf(drop.summary, sizeof drop.summary,
                              "Archive file (.7z / .zip / .tar). Extracts automatically into your textures or mods "
                              "folder without modifying the archive:");
            add_option(0, "builtin-archive-texpack", "Extract & Install as Texture Pack", true);
            add_option(0, "builtin-archive-mod", "Extract & Install as Mod", false);
        }
    }

    if (drop.option_count == 0) {
        toast("Unsupported file. Drop a texture pack/mod folder or archive (.7z, .zip, .tar), or a save file "
              "(.slsave, .raw, .gcp, .gci, .gcs, .sav).",
              true);
        return;
    }

    drop.active = true;
    pending_drop_ = drop;
    if (!visible_)
        set_visible(true);
    std::snprintf(focus_id_, sizeof focus_id_, "drop-opt-0");
    scroll_focus_ = true;
}

void Overlay::write_drop_prompt() {
    body_.open("div", "drop-confirm", "confirm");
    body_.leaf("p", "drop-ask", nullptr);
    body_.raw(pending_drop_.is_directory ? "<b>Dropped folder:</b> &quot;" : "<b>Dropped file:</b> &quot;");
    body_.text(pending_drop_.name);
    body_.raw("&quot; &#x2014; what would you like to do?");
    body_.leaf("p", "drop-path", "sub");
    body_.text(pending_drop_.path);
    if (pending_drop_.summary[0]) {
        body_.leaf("p", "drop-summary", nullptr);
        body_.text(pending_drop_.summary);
    }
    body_.open("div", "drop-btns", "btns");
    char id[24], val[16];
    for (uint32_t i = 0; i < pending_drop_.option_count; ++i) {
        const PendingDrop::Option& opt = pending_drop_.options[i];
        std::snprintf(id, sizeof id, "drop-opt-%u", i);
        std::snprintf(val, sizeof val, "%u", i);
        body_.stop("div", id, opt.primary ? "btn primary" : "btn", action_stop(StopKind::button, "drop-act", val));
        body_.text(opt.label);
    }
    body_.stop("div", "drop-cancel", "btn", action_stop(StopKind::button, "drop-cancel", nullptr));
    body_.raw("Cancel");
    body_.close();
    body_.close();
}

void Overlay::drop_act(uint32_t index) {
    if (!pending_drop_.active || index >= pending_drop_.option_count)
        return;
    const PendingDrop::Option chosen = pending_drop_.options[index];
    char path[SL_FS_PATH_SIZE];
    std::memcpy(path, pending_drop_.path, sizeof path);
    pending_drop_.active = false;

    if (chosen.handler_id == 0) {
        if (std::strcmp(chosen.id, "builtin-texpack") == 0) {
            if (const sl_ui_page p = find_page("Texture Packs"); p.id)
                (void)select_page(p);
            (void)texture_packs_page_.add_folder(path);
            flush_page_notices();
        } else if (std::strcmp(chosen.id, "builtin-mod") == 0) {
            if (const sl_ui_page p = find_page("Mods"); p.id)
                (void)select_page(p);
            (void)mods_page_.add_folder(path);
            flush_page_notices();
        } else if (std::strcmp(chosen.id, "builtin-archive-texpack") == 0) {
            if (const sl_ui_page p = find_page("Texture Packs"); p.id)
                (void)select_page(p);
            (void)texture_packs_page_.add_archive(path);
            flush_page_notices();
        } else if (std::strcmp(chosen.id, "builtin-archive-mod") == 0) {
            if (const sl_ui_page p = find_page("Mods"); p.id)
                (void)select_page(p);
            (void)mods_page_.add_archive(path);
            flush_page_notices();
        } else if (std::strcmp(chosen.id, "builtin-slsave") == 0) {
            if (const sl_ui_page p = find_page("Saves"); p.id)
                (void)select_page(p);
            saves_page_.prepare_import_path(path);
            toast("Loaded into Saves importer — review Save name and click Import");
        }
        return;
    }

    for (uint32_t i = 0; i < drop_handler_count_; ++i) {
        if (drop_handlers_[i]->id == chosen.handler_id) {
            DropHandler* h = drop_handlers_[i];
            const bool was_building = building_;
            building_ = true;
            h->invoke(h->user, path, chosen.id);
            building_ = was_building;
            return;
        }
    }
}

// ---- What tests read ----

bool Overlay::element_property(const char* id, const char* name, char* out, size_t size) {
    Rml::Element* element = document_ && id && name ? document_->GetElementById(id) : nullptr;
    const Rml::Property* property = element ? element->GetProperty(name) : nullptr;
    if (!property || size == 0)
        return false;
    std::snprintf(out, size, "%s", property->ToString().c_str());
    return true;
}

bool Overlay::find_element(const char* id, ElementView& out) {
    out = ElementView{};
    Rml::Element* element = document_ && id ? document_->GetElementById(id) : nullptr;
    if (!element)
        return false;
    const Rml::Vector2f at = element->GetAbsoluteOffset(Rml::BoxArea::Border);
    const Rml::Vector2f size = element->GetBox().GetSize(Rml::BoxArea::Border);
    out.x = at.x / scale_;
    out.y = at.y / scale_;
    out.width = size.x / scale_;
    out.height = size.y / scale_;
    Rml::String text;
    if (auto* control = rmlui_dynamic_cast<Rml::ElementFormControl*>(element)) {
        text = control->GetValue();
    } else {
        // The markup without its tags, and the entities RmlUi escapes again as their characters.
        Rml::String inner;
        element->GetInnerRML(inner);
        bool tag = false;
        for (size_t i = 0; i < inner.size(); ++i) {
            const char c = inner[i];
            if (c == '<') {
                tag = true;
            } else if (c == '>') {
                tag = false;
            } else if (!tag && c == '&') {
                static constexpr struct {
                    const char* name;
                    char c;
                } entities[] = {{"&quot;", '"'}, {"&amp;", '&'}, {"&lt;", '<'}, {"&gt;", '>'}};
                char decoded = c;
                for (const auto& entity : entities)
                    if (inner.compare(i, std::strlen(entity.name), entity.name) == 0) {
                        decoded = entity.c;
                        i += std::strlen(entity.name) - 1;
                        break;
                    }
                text += decoded;
            } else if (!tag) {
                text += c;
            }
        }
    }
    std::snprintf(out.text, sizeof out.text, "%s", text.c_str());
    std::snprintf(out.cls, sizeof out.cls, "%s", element->GetClassNames().c_str());
    return true;
}

} // namespace sonar::ui
