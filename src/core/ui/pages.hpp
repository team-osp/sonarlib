// SPDX-License-Identifier: GPL-3.0-or-later
// The overlay's pages as markup: what each page writes into the sheet's page each frame it shows, and what its controls
// do.
//
// Markup. A page writes its body each frame as a tree of elements of two kinds: containers, which hold elements,
// and leaves, which hold markup of their own. The overlay keeps the tree it last gave RmlUi. When this frame's has
// the same elements, by kind, tag and id, only the leaves whose markup changed are replaced, and the classes that
// changed are set, so a row a player types into, or drags, is the same element from frame to frame; otherwise the
// whole body is replaced. Text is escaped as it is written.
//
// Focus. The rows and buttons keys move between are the page's stops, in the order it writes them; the overlay
// adds its footer's buttons after them. The stop with the focus carries the class "focus".
//
// Actions. An element a click acts on carries data-act, and data-v for what it acts on: a switch "toggle", a
// segment "choice", a select "open", a slider's track "slide", the rail's pages "page". A click acts on the nearest
// such element from the one under the pointer up, and gives the stop it is in the focus; a button's or toggle's stop
// does its own action when nothing inside it carries one. A text field carries data-field, and its text goes to the
// setting or the page when the field loses the focus or Return is pressed.
//
// Memory. The tree's text and the stops are the overlay's buffers, through sl_mem, and keep their size from frame
// to frame; RmlUi allocates as it replaces elements. A page allocates otherwise only when its contents change (a
// setting registered, the saves refreshed).
//
// Main thread, like the overlay.
#pragma once

#include "ui/classes.hpp"
#include "ui/stats.hpp"

#include <sonar/base/config.h>
#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/dev/render.h>
#include <sonar/fs.h>
#include <sonar/input.h>
#include <sonar/mods.h>
#include <sonar/render/resources.h>
#include <sonar/save.h>
#include <sonar/settings.h>
#include <sonar/ui.h>
#if !defined(SL_PLATFORM_CONSOLE)
#include <atomic>
#include <mutex>
#include <thread>
#endif

#include <cstdint>
#include <string_view>

namespace Rml {
class Element;
}

namespace sonar::ui {

// Saves the save manager lists; more are left out, and the page says so.
constexpr uint32_t max_saves = 128;
// Heaps the statistics page lists.
constexpr uint32_t max_heaps = 64;
// Devices the players page lists; more are left out, and the page says so.
constexpr uint32_t max_players_devices = 32;

class RmlSystem;

// ---- Markup ----

// What keys do to a stop: a setting's row is changed by ← and → and Return by its setting's type; a field takes the
// focus into its text field on Return; a button and a toggle do their action on Return, and a toggle on ← and → too.
enum class StopKind : uint8_t { setting, field, button, toggle };

struct Stop {
    char id[64];
    StopKind kind;
    uint32_t setting; // a setting's row: its handle's id
    char act[24];     // a button's or toggle's action
    char value[64];   // and what it acts on; a field: its text field's id
};

// The stop of a setting's row, and of a page's button, toggle or field.
Stop setting_stop(uint32_t setting);
Stop action_stop(StopKind kind, const char* act, const char* value);

class Markup {
  public:
    // Starts this frame's tree.
    void begin();

    // A container, until its close; and a leaf, whose markup is what is written until the next element. Ids are
    // unique within the frame's tree; a null id is one of the tree's own, by position.
    void open(const char* tag, const char* id, const char* cls);
    void close();
    void leaf(const char* tag, const char* id, const char* cls);
    // A leaf that is a stop, with the leaf's id, required.
    void stop(const char* tag, const char* id, const char* cls, const Stop& stop);
    // A stop with no element of the tree (the footer's buttons), its id the element's in the sheet.
    void extra_stop(const Stop& stop);

    // Into the current leaf: markup as it is, text escaped, and formatted markup, cut at 1024 bytes.
    void raw(std::string_view markup);
    void text(std::string_view text);
    [[gnu::format(printf, 2, 3)]] void format(const char* format, ...);
    // The id of the leaf being written; "" between leaves.
    const char* leaf_id() const;

    // The stops written this frame, in order.
    const Stop* stops() const { return stops_.data(); }
    uint32_t stop_count() const { return static_cast<uint32_t>(stops_.size()); }
    int find_stop(const char* id) const;
    // Gives stop `index` the class "focus" in this frame's tree, and no other; -1 gives it none.
    void move_focus(int index);

    // Hands the tree to RmlUi under `body`, replacing what changed. False when out of memory.
    bool apply(Rml::Element* body);
    // Forgets the tree given, so the next apply replaces the whole body.
    void forget();

    bool failed() const { return failed_; }

    // A saved point in this frame's tree, to roll back an extension section that faulted.
    struct Checkpoint {
        uint32_t next_count = 0;
        size_t stop_count = 0;
        uint32_t depth = 0;
        uint32_t current = UINT32_MAX;
        bool failed = false;
    };
    Checkpoint checkpoint() const;
    void rollback(const Checkpoint& mark);

  private:
    enum class Kind : uint8_t { open, leaf, close };

    struct Node {
        Kind kind = Kind::leaf;
        bool focus = false;
        char tag[12] = {};
        char id[64] = {};
        String cls;
        String inner;
        Rml::Element* element = nullptr;
    };

    Node* push(Kind kind, const char* tag, const char* id, const char* cls);
    bool same_shape() const;
    bool write_class(String& out, const Node& node);
    bool rebuild(Rml::Element* body);

    Vector<Node> next_;    // this frame's, its first next_count_ in use
    Vector<Node> applied_; // the tree given to RmlUi, its first applied_count_
    uint32_t next_count_ = 0, applied_count_ = 0;
    bool has_applied_ = false;
    uint32_t current_ = UINT32_MAX; // the leaf being written
    uint32_t open_[16] = {};        // the containers open, by node
    uint32_t depth_ = 0;
    Vector<Stop> stops_;
    Vector<uint32_t> stop_nodes_; // each stop's node; UINT32_MAX for an extra stop
    String scratch_;              // a class, or the whole body's markup on a rebuild
    bool failed_ = false;
};

// Escapes text for markup into `out`. False when out of memory.
bool append_escaped(String& out, std::string_view text);

// ---- Settings ----

// The port's rules for settings' keys (sl_ui_set_setting_rule): hidden, no row anywhere; locked, a row whose control
// changes nothing. A key is looked up when its rule is set and again when settings register, as rows' keys are.
class SettingRules {
  public:
    sl_result set(const sl_ui_setting_rule& rule);
    // Looks up the keys not yet registered, when a setting registered since the last call.
    void refresh();
    void clear();
    uint32_t flags(sl_setting setting) const;
    bool hidden(sl_setting setting) const { return (flags(setting) & SL_UI_SETTING_HIDDEN) != 0; }
    bool locked(sl_setting setting) const { return (flags(setting) & SL_UI_SETTING_LOCKED) != 0; }
    // A locked setting's note; nullptr when it is not locked.
    const char* note(sl_setting setting) const;
    // Changes with each rule set, for the pages that keep what they found.
    uint32_t generation() const { return generation_; }

  private:
    struct Rule {
        char key[SL_SETTINGS_KEY_SIZE];
        uint32_t flags;
        uint32_t setting; // 0 while not registered
        String note;
    };
    const Rule* find(uint32_t setting) const;

    Vector<Rule> rules_;
    uint32_t seen_ = UINT32_MAX; // sl_settings_count() at the last refresh
    uint32_t generation_ = 0;
};

// True when the setting is registered, not SL_SETTING_HIDDEN and not hidden by a rule.
bool setting_shown(sl_setting setting, const SettingRules& rules);
// True when its row's control changes nothing: the port locked it, or this system cannot honor it
// (sl_settings_set_available).
bool setting_fixed(sl_setting setting, const SettingRules& rules);

// The settings' values when the overlay opened, for Undo and the rows' marks.
class Snapshot {
  public:
    // Keeps each visible setting's target now.
    void take();
    // The setting's target differs from the one kept; a setting registered since is kept now, unchanged.
    bool changed(sl_setting setting);
    // The settings changed, but those a rule hides or locks and those unavailable.
    uint32_t changed_count(const SettingRules& rules);
    void clear() { entries_.clear(); }
    // Sets each setting changed back to the target kept, through the settings API, but the fixed
    // (setting_fixed).
    void undo(const SettingRules& rules);

  private:
    struct Entry {
        uint32_t id;
        sl_setting_type type;
        int64_t i;
        double f;
        String s;
    };

    Entry* find(uint32_t id);
    bool keep(sl_setting setting, const sl_setting_info& info);
    bool differs(Entry& entry);

    Vector<Entry> entries_;
    char text_[512];
};

// A setting's row in a page, with the id `row`: its label, marks and control, as a stop. Its controls' actions
// name the row: "toggle", "open" and "slide" the row's id, "choice" the id, ':' and the choice. The controls' ids are
// the row's after "sw-" (a switch), "sel-" (a select), "tr-" (a slider's track) or "in-" (a field), and a segment's
// "seg-", the row's, '-' and the choice. A locked setting's row has the class "locked" and the tag "SET BY PORT".
// Nothing for a hidden or unregistered setting; false then.
bool write_setting(Markup& markup, sl_setting setting, const char* row, bool first, Snapshot& snapshot,
                   const SettingRules& rules);

// What the controls do. `fraction` is a slider's place, 0 to 1. A field's text is parsed by the setting's type and
// clamped; false when it is not a value of it, the field then shown as before.
// A setting's toast after its controls changed it: "Shadows on" for a switch, "Label: value" for the rest, with
// ", at the next tick" for one that waits for it. False when the setting is not one the overlay shows.
bool setting_notice(char* out, size_t capacity, sl_setting setting);
void setting_toggle(sl_setting setting);
void setting_step(sl_setting setting, int direction);
void setting_slide(sl_setting setting, float fraction);
bool setting_commit(sl_setting setting, const char* text);
// The setting's choices, each by its label, or by its name in the sheet's way when its descriptor gave none: the
// first letter in capitals and '_' as a space.
uint32_t setting_choice_count(sl_setting setting);
void choice_text(char* out, size_t capacity, sl_setting setting, uint32_t index);
// A cost's class and word for the sheet ("cost-heavy", "Heavy"); nullptr for SL_SETTING_COST_UNKNOWN.
const char* cost_class(sl_setting_cost cost);
const char* cost_word(sl_setting_cost cost);
// True when the setting's control is a select, whose list opens over the page.
bool setting_is_select(sl_setting setting);
// True when it is a text or number field.
bool setting_is_field(sl_setting setting);

// The details of a setting: its label, key, help, when a change applies, its cost, its default, the note of an
// unavailable one or of each unavailable choice and, locked, the rule's note, as markup.
bool write_details(String& out, sl_setting setting, const SettingRules& rules);

// Every visible sonar.* setting not on sonarlib's settings pages, as the page Other lists them: a section per the
// key's second part, in order of registration.
struct OtherSetting {
    sl_setting setting;
    char section[SL_SETTINGS_KEY_SIZE]; // the section's title; empty: the section goes on
};
bool list_other(Vector<OtherSetting>& out, const SettingRules& rules);

// ---- sonarlib's other pages ----

// Presented frames, renderer counters, snaps and heaps.
//
// The graph follows every frame. The numbers are a sample, taken when the page opens, when its source changes and
// every `sample_seconds` of the overlay's clock: a number that changes each frame cannot be read, and between samples
// the page's text is the same, so RmlUi reparses none of it.
class StatsPage {
  public:
    static constexpr double sample_seconds = 0.25;

    // hud: sonar.ui.hud is on, which its button turns off.
    void write(Markup& markup, StatsSource& source, sl_window window, const uint32_t* snap_counts, double now,
               bool opened, bool hud);
    // After the tree is applied: the graph's points into its element.
    void after(Rml::Element* body);

  private:
    void sample(StatsSource& source, sl_window window, const uint32_t* snap_counts);

    sl_window_frame_record records_[SL_WINDOW_FRAME_RECORDS];
    float plot_[SL_WINDOW_FRAME_RECORDS];
    uint32_t plot_count_ = 0;
    float worst_ = 0; // the worst interval in the graph, ms

    // The sample the numbers show.
    const StatsSource* sampled_source_ = nullptr;
    double next_sample_ = 0;
    bool window_ = false;
    uint32_t frames_ = 0; // records in the sample
    double rate_ = 0, interval_ = 0, worst_interval_ = 0, cpu_ = 0, gpu_ = 0, wait_ = 0, alpha_ = 0, last_interval_ = 0;
    uint64_t last_index_ = 0;
    GameRate game_;
    double game_rate_ = -1.0; // the game's frames a second; negative while not known
    sl_render_stats render_{};
    bool layout_valid_ = false;
    sl_target_layout layout_{};
    bool snaps_valid_ = false;
    uint32_t snaps_[SL_SNAP_CAUSE_COUNT] = {};
    uint32_t heap_count_ = 0;
    bool more_heaps_ = false;
    HeapRow heaps_[max_heaps];
    char text_[128];
};

// The scene's classes (render/classes.hpp): each class's count of draws with a switch that hides it, the counts of
// draws classed without a shape and of textures with no name, the rules loaded with their bad lines and Reload, and
// the frame's draws in a table of 64 rows at a time, each first texture's name with Copy. The overlay wants classes
// found while it shows.
class ClassesPage {
  public:
    static constexpr uint32_t chunk = 64; // rows shown at a time

    void write(Markup& markup, ClassesSource& source);
    // An action of the page's; false when it is not one.
    bool act(const char* act, const char* value, ClassesSource& source, RmlSystem& system);

  private:
    ClassesSummary summary_{};
    render::ClassesRow rows_[chunk];
    uint32_t first_ = 0; // the first row shown
    uint32_t got_ = 0;   // the rows read this frame
    char flags_[96];
};

// The save manager: lists, exports, imports and removes entries in the port's sl_save_store. Console- or
// game-specific storage managers (such as a memory card manager) attach their own sections via sl_ui_add_page_section.
class SavesPage {
  public:
    void set_store(sl_save_store store);
    void set_change_callback(sl_ui_save_change_fn fn, void* user) {
        on_change_ = fn;
        on_change_user_ = user;
    }
    bool has_store() const { return store_.id != 0; }
    void set_window(sl_window window) { window_ = window; }
    // Pre-fills the Import section from a dropped or picked .slsave file with a non-colliding save name so existing
    // saves are never overwritten without explicit confirmation.
    void prepare_import_path(const char* path);
    // opened: the page did not show the frame before, so its list is refreshed.
    // has_sections: true when extension sections are attached to the Saves page.
    void write(Markup& markup, bool opened, bool has_sections);
    bool act(const char* act, const char* value);
    // A text field's text.
    void field(const char* name, const char* text);
    // Escape: closes the confirmation; false when there is none.
    bool cancel();
    bool confirming() const { return pending_ != Action::none; }
    // What the last action did, for its toast, once: false when nothing is new. warn: it failed.
    static constexpr size_t notice_size = SL_SAVE_NAME_MAX_LEN + 96;
    bool take_notice(char (&out)[notice_size], bool& warn);
    using Release = void (*)(const char* source);
    void set_release(Release release) { release_ = release; }
    bool picture(const char* source, const uint8_t*& rgba, uint32_t& width, uint32_t& height) const;
    void drop_pictures();

  private:
    enum class Action : uint8_t { none, export_save, import_save, remove_save, restore_backup };

    struct Row {
        char name[SL_SAVE_NAME_MAX_LEN + 1];
        char port_id[32];
        char build[32];
        uint64_t play_time_ms;
        int64_t saved_at_unix_ms;
        uint32_t mod_count;
        uint32_t image_width, image_height;
        uint32_t backup_count;
        sl_result load; // SL_OK, or why the save did not load
    };

    static int list_one(void* user, const char* name);
    static void on_export_picked(void* user, sl_file_dialog_status status, const char* path);
    static void on_import_picked(void* user, sl_file_dialog_status status, const char* path);
    void refresh();
    void refresh_selected_backups();
    void select(int row);
    void ask(Action action, uint32_t copy = 0);
    void perform();
    void suggest_import_name(const char* path, bool avoid_existing);
    sl_result export_save(const char* name, const char* path);
    sl_result import_save(const char* name, const char* path);

    sl_save_store store_{0};
    sl_window window_{0};
    sl_ui_save_change_fn on_change_ = nullptr;
    void* on_change_user_ = nullptr;
    Row rows_[max_saves];
    Vector<uint8_t> pictures_[max_saves]; // each row's image_rgba8, copied when the list is read
    uint32_t list_ = 0;                   // the list's number, in its pictures' sources
    bool pictures_shown_ = false;         // a picture of this list may have a texture
    Release release_ = nullptr;
    uint32_t row_count_ = 0;
    bool truncated_ = false;
    int selected_ = -1;
    sl_save_backup_info selected_backups_[SL_SAVE_MAX_BACKUPS]{};
    uint32_t selected_backup_count_ = 0;
    Action pending_ = Action::none;
    uint32_t action_copy_ = 0;
    char action_name_[SL_SAVE_NAME_MAX_LEN + 1] = {};
    char action_path_[SL_FS_PATH_SIZE] = {};
    char export_path_[SL_FS_PATH_SIZE] = {};
    char import_name_[SL_SAVE_NAME_MAX_LEN + 1] = {};
    char import_path_[SL_FS_PATH_SIZE] = {};
    char status_[SL_FS_PATH_SIZE + 128] = {};
    char notice_[notice_size] = {};
    bool notice_warn_ = false;
};

// The Players & Controllers page: seating mode, rumble, player slot assignment (single-player shared + co-op),
// auto-detected controller family with manual override, interactive live button/key remapping, and built-in +
// user-saved presets.
class PlayersPage {
  public:
    static constexpr size_t notice_size = 160;
    static constexpr uint32_t max_presets = 32;

    void write(Markup& markup, Snapshot& snapshot, const SettingRules& rules);
    bool act(const char* act, const char* value);
    void field(const char* name, const char* text);
    bool capturing() const { return capture_active_; }
    void cancel_capture() { capture_active_ = false; }
    // Captures a raw input source while listening for a rebind. Returns true if consumed.
    bool capture_source(sl_input_source source);
    bool take_notice(char (&out)[notice_size], bool& warn);

  private:
    void read();
    void refresh_preset_hashes();
    int find_selected_device() const;
    void load_effective_bindings(int dev_idx, sl_input_binding* out, uint32_t& count) const;
    const char* active_preset_name(int dev_idx) const;
    void set_notice(const char* text, bool warn = false);

    sl_input_device devices_[max_players_devices];
    sl_input_device_info infos_[max_players_devices];
    uint32_t device_count_ = 0; // listed
    uint32_t total_ = 0;        // input's, listed or not
    uint32_t selected_id_ = 0;  // selected sl_input_device.id for remapping/presets
    bool show_customize_ = false;
    bool capture_active_ = false;
    bool capture_append_ = false;
    uint16_t capture_control_ = 0;
    char preset_name_[SL_INPUT_PRESET_NAME_SIZE] = {};
    sl_input_preset_info presets_[max_presets]{};
    uint64_t preset_hashes_[max_presets]{};
    uint32_t preset_count_ = 0;
    bool preset_hashes_dirty_ = true;
    char notice_[notice_size] = {};
    bool notice_warn_ = false;
};

// Background non-blocking archive extractor shared by TexturePacksPage and ModsPage so large .7z / .zip packs
// never freeze the UI or render loop while extracting.
struct ArchiveInstallJob {
    ~ArchiveInstallJob();

    bool active() const;
    void label(char (&out)[96]) const;
    sl_result start(const char* archive_path, const char* target_root_dir, bool target_is_user_dir);
    bool take_finished(sl_result& out_result, char (&out_dest)[SL_FS_PATH_SIZE], char (&out_error)[160],
                       char (&out_name)[96], bool& out_is_user_dir);

  private:
#if !defined(SL_PLATFORM_CONSOLE)
    mutable std::mutex mutex_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<bool> finished_{false};
    std::atomic<bool> cancel_{false};
    sl_result result_ = SL_OK;
    bool is_user_dir_ = false;
    char label_[96] = {};
    char dest_[SL_FS_PATH_SIZE] = {};
    char error_[160] = {};
#endif
};

// Dynamic multi-pack Texture Pack Manager: master toggle, stacked pack list with priority Up/Down and On/Off,
// external folder and archive (.zip/.7z) loading, and live reload.
class TexturePacksPage {
  public:
    static constexpr size_t notice_size = 160;
    static constexpr uint32_t max_packs = 64;

    void set_window(sl_window window) { window_ = window; }
    void write(Markup& markup, bool opened, Snapshot& snapshot, const SettingRules& rules);
    bool act(const char* act, const char* value);
    void field(const char* name, const char* text);
    bool take_notice(char (&out)[notice_size], bool& warn);
    sl_result add_folder(const char* path);
    sl_result add_archive(const char* path);
    void poll_archive();

  private:
    static void on_folder_picked(void* user, sl_file_dialog_status status, const char* path);
    static void on_archive_picked(void* user, sl_file_dialog_status status, const char* path);
    void refresh();
    void set_notice(const char* text, bool warn = false);

    sl_window window_{0};
    sl_texture_pack_info packs_[max_packs]{};
    uint32_t pack_count_ = 0;
    char add_path_[SL_FS_PATH_SIZE] = {};
    char notice_[notice_size] = {};
    bool notice_warn_ = false;
    ArchiveInstallJob archive_job_;
};

// Foundational Mod Manager: lists mods under user:mods and external paths, enable/disable, load order priority,
// add from folder or archive (.zip/.7z), and rescan.
class ModsPage {
  public:
    static constexpr size_t notice_size = 160;
    static constexpr uint32_t max_mods = 64;

    void set_window(sl_window window) { window_ = window; }
    void write(Markup& markup, bool opened);
    bool act(const char* act, const char* value);
    void field(const char* name, const char* text);
    bool take_notice(char (&out)[notice_size], bool& warn);
    sl_result add_folder(const char* path);
    sl_result add_archive(const char* path);
    void poll_archive();

  private:
    static void on_folder_picked(void* user, sl_file_dialog_status status, const char* path);
    static void on_archive_picked(void* user, sl_file_dialog_status status, const char* path);
    void refresh(bool rescan);
    void set_notice(const char* text, bool warn = false);

    sl_window window_{0};
    sl_mod_info mods_[max_mods]{};
    uint32_t mod_count_ = 0;
    char add_path_[SL_FS_PATH_SIZE] = {};
    char notice_[notice_size] = {};
    bool notice_warn_ = false;
    ArchiveInstallJob archive_job_;
};

} // namespace sonar::ui
