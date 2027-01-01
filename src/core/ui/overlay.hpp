// SPDX-License-Identifier: GPL-3.0-or-later
// The overlay (include/sonar/ui.h): one RmlUi context holding the sheet, its pages, input and output.
//
// The sheet. One document, built into the library (ui/rml), holds the rail, the page, the details and the footer.
// Each frame it shows, the rail and the page's body are written as markup (ui/pages.hpp) and handed to RmlUi where
// they changed; the sheet's other elements are set only when their text changes.
//
// Input. While shown, keys, buttons and the gamepad move the overlay's own focus between the page's stops, and
// change or act on the one focused; a text field with RmlUi's focus takes the keys and text itself. The mouse goes
// to RmlUi, its moves gathered until the next click, wheel or frame. While hidden only the toggle key, the
// modifiers' state and the pointer's position are followed, and RmlUi is not called.
//
// Frames. A frame while shown writes the pages, updates RmlUi's context and renders it into the draw data
// (ui/rml_render.hpp). A frame while hidden draws the HUD (sonar.ui.hud) and a toast still showing, the document's
// body having the class closed; between changes of their text it hands the renderer the frame before's draw data
// again and leaves RmlUi alone. With neither, it hands the renderer empty geometry and leaves RmlUi alone,
// allocating nothing.
//
// Toasts. The overlay's own actions say what they did in a toast (sonar.ui.toasts): a setting changed by its
// controls, Undo, a page reset and a save's action.
//
// Classes. The Classes page wants the scene's classes found (render/classes.hpp) only while it shows: from the
// first frame it draws until the first it does not, the overlay is hidden or the overlay stops.
//
// The methods are the C API's functions without the sl_ui_ prefix, with its arguments, results and threads.
#pragma once

#include "ui/draw.hpp"
#include "ui/hud.hpp"
#include "ui/markup_page.hpp"
#include "ui/pages.hpp"
#include "ui/rml_render.hpp"
#include "ui/rml_system.hpp"
#include "ui/stats.hpp"

#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/dev/render.h>

#include <cstdint>

namespace Rml {
class Context;
class Element;
class ElementDocument;
} // namespace Rml

namespace sonar::ui {

// What a test reads of an element of the sheet: its border box in viewport units and its text.
struct ElementView {
    float x = 0, y = 0, width = 0, height = 0;
    char text[256] = {};
    char cls[128] = {}; // its classes
};

class Overlay {
  public:
    Overlay() = default;
    Overlay(const Overlay&) = delete;
    Overlay& operator=(const Overlay&) = delete;
    ~Overlay();

    sl_result init(const sl_ui_desc& desc);

    void set_visible(bool visible);
    bool visible() const { return visible_; }
    int handle_event(const sl_ui_event& event);
    uint32_t wants_input() const;
    // The family (platform::PadFamily's value: 0 generic, 1 Xbox, 2 PlayStation, 3 Nintendo) and the face buttons'
    // letters (south, east, north) of the pad whose event comes next, for the hints.
    void set_pad(uint8_t family, const char* face);
    // A line for the player from outside the overlay, such as a controller connecting: a toast, shown hidden or not.
    void notice(const char* text, bool warn) { toast(text, warn); }
    sl_result frame(const sl_ui_frame_desc& desc);

    sl_result add_page(const sl_ui_page_desc& desc, sl_ui_page* out);
    sl_result remove_page(sl_ui_page page);
    sl_ui_page find_page(const char* title) const;
    sl_result select_page(sl_ui_page page);
    sl_result set_page_hidden(sl_ui_page page, bool hidden);
    sl_result set_setting_rule(const sl_ui_setting_rule& rule);
    sl_result set_theme_token(const char* name, const char* value);
    sl_result set_stylesheet(const char* rcss);
    sl_result set_hud(const char* rml);
    sl_result set_clipboard(const char* text);
    sl_result get_clipboard(char* out, size_t capacity);
    sl_result add_font(const sl_ui_font_desc& desc);
    sl_result open(const sl_ui_open_desc* desc);
    sl_result add_markup_page(const sl_ui_markup_page_desc& desc, sl_ui_page* out);
    sl_result add_page_section(sl_ui_page page, const sl_ui_section_desc& desc, sl_ui_section* out);
    sl_result remove_page_section(sl_ui_section section);
    sl_result add_drop_handler(const sl_ui_drop_handler_desc& desc, sl_ui_drop_handler* out);
    sl_result remove_drop_handler(sl_ui_drop_handler handler);
    void set_save_store(sl_save_store store) { saves_page_.set_store(store); }
    void set_save_change_callback(sl_ui_save_change_fn fn, void* user) { saves_page_.set_change_callback(fn, user); }

    void set_renderer(Renderer* renderer) { render_.set_renderer(renderer); }
    Renderer* renderer() const { return render_.renderer(); }
    void set_stats_source(StatsSource* source) { stats_ = source ? source : &live_stats(); }
    // Replaces the Classes page's source, the old one no longer wanting classes; nullptr restores the live one.
    void set_classes_source(ClassesSource* source);
    const UiDrawData& draw_data() const { return draw_; }

    // ---- What tests read ----
    bool find_element(const char* id, ElementView& out);
    uint64_t updates() const { return updates_; } // RmlUi's context updated and rendered
    const char* clipboard() const { return system_.clipboard(); }
    const RmlRender& render() const { return render_; }
    uint32_t file_opens() const { return files_.opens(); }
    // An element's computed property, as RmlUi writes it.
    bool element_property(const char* id, const char* name, char* out, size_t size);

  private:
    // The rail's groups' order: the Game group (layout, players, other), the port's & content (items and markup in
    // the order added, saves, texture packs, mods), Developer (stats, classes).
    enum class Kind : uint8_t { layout, players, other, items, markup, saves, texture_packs, mods, stats, classes };
    enum class Nav : uint8_t { up, down, left, right, accept, back, prev_page, next_page, undo };
    enum class Device : uint8_t { keyboard, gamepad };

    struct Item {
        sl_ui_item_type type = SL_UI_ITEM_TEXT;
        String text;
        sl_setting setting{0};
        uint32_t looked_up_at = UINT32_MAX; // sl_settings_count() when the key was last looked up
    };

    struct Page {
        uint32_t id = 0;
        Kind kind = Kind::items;
        uint32_t layout = 0; // Kind::layout: its index in layout_pages()
        char title[SL_UI_TITLE_SIZE] = {};
        String lede;         // the port's, as text; empty: the kind's own
        bool hidden = false; // sl_ui_set_page_hidden
        Vector<Item> items;
        uint64_t drawn_frame = UINT64_MAX; // the frame this page last showed
        // Kind::markup: the port's callbacks and what its last write gathered.
        void (*write)(void* user, sl_ui_writer* writer) = nullptr;
        void (*act)(void* user, const char* id, const char* value) = nullptr;
        void (*field)(void* user, const char* id, const char* text) = nullptr;
        void* user = nullptr;
        MarkupPageState markup;
    };

    struct PageSection {
        uint32_t id = 0;
        uint32_t page_id = 0;
        uint32_t flags = 0;
        int32_t order = 0;
        uint64_t seq = 0;
        void (*write)(void* user, sl_ui_writer* writer, int opened) = nullptr;
        void (*act)(void* user, const char* id, const char* value) = nullptr;
        void (*field)(void* user, const char* id, const char* text) = nullptr;
        void* user = nullptr;
        MarkupPageState markup;
    };

    struct DropHandler {
        uint32_t id = 0;
        int32_t order = 0;
        uint64_t seq = 0;
        void (*inspect)(void* user, const char* path, int is_directory, sl_ui_drop_offer* offer) = nullptr;
        void (*invoke)(void* user, const char* path, const char* option_id) = nullptr;
        void* user = nullptr;
    };

    struct PendingDrop {
        static constexpr uint32_t max_options = 12;
        struct Option {
            uint32_t handler_id = 0; // 0: Overlay built-in
            char id[32] = {};
            char label[64] = {};
            bool primary = false;
        };
        bool active = false;
        bool is_directory = false;
        char path[SL_FS_PATH_SIZE] = {};
        char name[128] = {};
        char summary[256] = {};
        Option options[max_options]{};
        uint32_t option_count = 0;
    };

    // An element of the sheet whose markup is set when it changes.
    struct Text {
        Rml::Element* element = nullptr;
        String last;
        bool set = false;
        bool apply(std::string_view markup); // true when it changed
    };

    sl_result add(Kind kind, const char* title, Page** out);
    Page* find(uint32_t id) const;
    PageSection* find_section(uint32_t id) const;
    bool has_page_sections(uint32_t page_id) const;
    bool page_body_replaced(uint32_t page_id) const;

    // The pages.
    void refresh_settings();
    bool page_shown(Page& page);
    template <typename Fn>
    void for_each_setting(Page& page, Fn&& fn);
    uint32_t page_changes(Page& page);
    void order_pages();
    Page* current_page();
    bool build(); // false when out of memory
    bool write_rail();
    bool write_body(Page& page, bool opened);
    void write_items(Page& page);
    void write_markup(Page& page);
    void write_page_sections(const Page& page, bool before, bool opened);
    bool shown(sl_setting setting) const;
    bool locked_stop(int stop) const; // a setting's row whose control changes nothing (setting_fixed)
    void port_act(const char* id);
    void section_act(const char* value);
    void handle_drop_file(const char* raw_path);
    void write_drop_prompt();
    void drop_act(uint32_t index);
    void flush_page_notices();
    void apply_theme();
    void apply_opacity();
    void sync_opacity();
    bool write_sheet(Page& page);
    void reset_page(Page& page);

    // Input.
    int key(uint32_t usage, bool down);
    void nav(Nav nav);
    void move_focus(int delta);
    void change_focused(int direction);
    void accept_focused();
    void act(const char* act, const char* value);
    bool page_act(const char* act, const char* value);
    void click();
    void flush_mouse();
    void update_want_mouse();
    void drag_to();
    void sync_sheet_position();
    void clamp_sheet_position();
    void apply_sheet_position();
    void save_sheet_position();
    void reset_sheet_position();
    int modifiers() const;
    void gamepad_axis(uint32_t axis, float value);

    // Text fields.
    bool editing() const { return editing_[0] != '\0'; }
    Rml::Element* edited();
    Rml::Element* field_element(const Stop& stop);
    void begin_edit(Rml::Element* input);
    void end_edit(bool commit);
    void focus_field(const Stop& stop);

    // Controller on-screen keyboard (#osk), opened when editing a field with a gamepad.
    void open_osk();
    void close_osk();
    void write_osk();
    void osk_move(int dr, int dc);
    void osk_press();
    void osk_backspace();
    void osk_paste();

    // The select's list.
    void open_popup(const char* row);
    void close_popup();
    void write_popup();
    void pick(uint32_t choice);

    void want_classes(bool on);

    // Frames: the context fitted to the frame's size, then updated and rendered into draw_.
    bool fit(const sl_ui_frame_desc& desc); // true when the size or density changed
    bool set_plain();                       // the class plain as sonar.ui.effects says; true when it changed
    void render_frame(float width, float height, sl_result& result);
    void draw_closed(const sl_ui_frame_desc& desc, bool hud, bool port_hud, double delta, sl_result& result);

    // Toasts.
    void toast(const char* text, bool warn = false);
    void end_toast();
    // Runs a change of one setting by the overlay's controls, then toasts it if its target changed.
    template <typename Fn>
    void changing(sl_setting setting, Fn&& change);
    void toast_change(sl_setting setting, const char* before);
    void end_drag(); // the slider let go: its change's toast
    void undo();

    uint32_t toggle_key_ = 0; // 0: none
    bool visible_ = false;
    bool building_ = false;  // inside frame(): pages cannot change
    uint32_t modifiers_ = 0; // held modifier keys, a bit per HID usage 224-231
    float mouse_x_ = 0, mouse_y_ = 0;
    bool mouse_known_ = false;
    bool mouse_moved_ = false; // a move RmlUi was not given yet
    bool want_mouse_ = false;
    float sheet_box_[4] = {}; // the sheet's border box as of the last frame, viewport units
    float scale_ = 1;         // pixels per viewport unit, as of the last frame
    Device device_ = Device::keyboard;
    uint8_t pad_family_ = 0;
    char pad_face_[3] = {};
    uint8_t stick_held_ = 0; // the left stick's directions held: 1 left, 2 right, 4 up, 8 down

    Page* pages_[SL_UI_MAX_PAGES] = {};
    uint32_t page_count_ = 0;
    uint32_t next_page_id_ = 1;
    PageSection* sections_[SL_UI_MAX_PAGE_SECTIONS] = {};
    uint32_t section_count_ = 0;
    uint32_t next_section_id_ = 1;
    uint64_t next_section_seq_ = 1;
    DropHandler* drop_handlers_[SL_UI_MAX_DROP_HANDLERS] = {};
    uint32_t drop_handler_count_ = 0;
    uint32_t next_drop_handler_id_ = 1;
    uint64_t next_drop_handler_seq_ = 1;
    PendingDrop pending_drop_{};
    uint32_t select_request_ = 0;
    uint32_t current_id_ = 0;
    uint32_t current_at_ = 0;           // the page shown's place in shown_, as of the last frame
    Page* shown_[SL_UI_MAX_PAGES] = {}; // the rail's pages, in its order
    uint32_t shown_count_ = 0;
    // The compact sheet (sl_ui_open): its pages by id, or the port's own while compact_port_.
    bool compact_ = false, compact_port_ = false, compact_class_ = false;
    uint32_t compact_pages_[SL_UI_MAX_PAGES] = {};
    uint32_t compact_count_ = 0;
    uint64_t frame_ = 0;
    uint64_t updates_ = 0;
    // An animation was started anew this frame (the sheet opened, a page): RmlUi applies its first keyframe only at an
    // update after the one that finds it, so the frame updates twice.
    bool restarted_ = false;

    // The settings the layout and Other show, looked up again when a setting registers.
    uint32_t settings_seen_ = UINT32_MAX;
    Vector<sl_setting> layout_settings_; // each layout page's keys in order, as found (0: not registered)
    Vector<OtherSetting> other_;
    SettingRules rules_;
    uint32_t rules_seen_ = 0; // rules_.generation() as of refresh_settings

    // The theme: the tokens the port set, by their index in the overlay's table ("" unset), and its stylesheet.
    String tokens_[19];
    bool port_sheet_ = false;

    // The focus: the stop by id, and its index in the frame before.
    char focus_id_[sizeof Stop::id] = {};
    int focus_index_ = 0;
    bool scroll_focus_ = false; // the focus moved by keys: shown in the page

    // A text field edited, by its element's id, and its text when the edit began.
    char editing_[64] = {};
    Rml::String edit_start_;
    uint32_t edit_page_ = 0; // the page shown when the edit began
    // The slider dragged: its row and setting.
    char drag_row_[sizeof Stop::id] = {};
    uint32_t drag_setting_ = 0;
    // The select's list: its row, setting and the choice with the focus.
    char popup_row_[sizeof Stop::id] = {};
    uint32_t popup_setting_ = 0;
    uint32_t popup_focus_ = 0;
    bool popup_dirty_ = false;
    // The controller on-screen keyboard: open while editing a field from a gamepad.
    bool osk_open_ = false;
    bool osk_dirty_ = false;
    uint8_t osk_layer_ = 0; // 0: lowercase, 1: uppercase, 2: symbols
    int osk_row_ = 1;
    int osk_col_ = 0;

    StatsPage stats_page_;
    ClassesPage classes_page_;
    PlayersPage players_page_;
    SavesPage saves_page_;
    TexturePacksPage texture_packs_page_;
    ModsPage mods_page_;
    bool saves_shown_ = false; // the Saves page showed in the frame built
    bool flush_ = false;       // textures released while hidden, destroyed at the next frame
    StatsSource* stats_ = &live_stats();
    ClassesSource* classes_ = &live_classes();
    bool classes_wanted_ = false; // classes_ was told the page wants classes
    bool classes_shown_ = false;  // the Classes page showed in this frame's build
    sl_window window_{0};
    uint32_t snap_counts_[SL_SNAP_CAUSE_COUNT] = {};
    bool has_snaps_ = false;
    Snapshot snapshot_;

    // RmlUi: its interfaces outlive its state, which ~Overlay shuts down first.
    RmlSystem system_;
    RmlFiles files_;
    RmlRender render_;
    bool rml_ = false; // Rml::Initialise succeeded
    // The port's fonts' bytes, which RmlUi reads until its shutdown.
    struct Font {
        uint8_t* data;
        size_t size;
    };
    Vector<Font> fonts_;
    Rml::Context* context_ = nullptr;
    Rml::ElementDocument* document_ = nullptr;
    sl_setting effects_{}; // sonar.ui.effects
    sl_setting opacity_{}; // sonar.ui.opacity
    sl_setting hud_{};     // sonar.ui.hud
    sl_setting toasts_{};  // sonar.ui.toasts
    sl_setting pos_x_{};   // sonar.ui.pos_x (-1: centered)
    sl_setting pos_y_{};   // sonar.ui.pos_y (-1: centered)
    int64_t applied_opacity_ = -1;
    Rml::Element* body_element_ = nullptr;
    Rml::Element* rail_element_ = nullptr;
    Rml::Element* popup_element_ = nullptr;
    Rml::Element* osk_element_ = nullptr;
    Rml::Element* sheet_element_ = nullptr;
    Rml::Element* topbar_element_ = nullptr;
    Rml::Element* topbar_title_element_ = nullptr;
    Rml::Element* page_element_ = nullptr;
    Rml::Element* undo_element_ = nullptr;
    Rml::Element* reset_element_ = nullptr;
    Rml::Element* details_element_ = nullptr;
    bool details_shown_ = true;
    uint32_t width_px_ = 0, height_px_ = 0;
    float viewport_w_ = 0, viewport_h_ = 0;
    float dp_ = 0;
    bool sheet_placed_ = false;
    bool sheet_dragging_ = false;
    float sheet_x_ = 0, sheet_y_ = 0;
    float sheet_drag_dx_ = 0, sheet_drag_dy_ = 0;
    bool applied_placed_ = false;
    float applied_x_ = 0, applied_y_ = 0;

    Markup body_;
    sl_ui_writer writer_;
    Markup rail_;
    uint32_t body_page_ = 0; // the page body_ last held
    Text title_, lede_, details_, status_, hints_;
    String undo_class_, reset_class_; // the footer's buttons' classes as last set
    String scratch_;

    UiDrawData draw_;
    bool kept_ = false; // draw_ is the last frame's, which may be drawn again

    // The HUD and the toast.
    Hud hud_panel_;
    Rml::Element* hud_element_ = nullptr;
    Rml::Element* port_hud_element_ = nullptr;
    Rml::Element* toast_row_element_ = nullptr;
    Rml::Element* toast_element_ = nullptr;
    Text hud_text_, port_hud_text_, toast_text_;
    String port_hud_rml_;
    double clock_ = 0;            // the frames' delta_seconds, summed
    double pending_ = 0;          // seconds RmlUi's clock is behind, while closed frames keep their draw data
    double hud_next_ = 0;         // clock_ when the HUD's text is written next
    double toast_until_ = 0;      // clock_ when the toast showing ends; 0: none shows
    bool toast_b_ = false;        // its animation's name, flipped for each toast so that it starts anew
    bool hud_shown_ = false;      // #hud is not hidden
    bool port_hud_shown_ = false; // #port-hud is not hidden
    bool closed_ = false;         // the body has the class closed
    bool gpu_wanted_ = false;     // render_want_gpu_time(true) for the HUD
    char drag_before_[192] = {};  // the dragged slider's notice when the drag began
};

} // namespace sonar::ui
