// SPDX-License-Identifier: GPL-3.0-or-later
// The Mods page: discover, add, enable/disable, and reorder data & texture mods.
#include "ui/pages.hpp"

#include <sonar/fs.h>

#include <cstdio>
#include <cstring>

namespace sonar::ui {

void ModsPage::set_notice(const char* text, bool warn) {
    std::snprintf(notice_, sizeof notice_, "%s", text ? text : "");
    notice_warn_ = warn;
}

bool ModsPage::take_notice(char (&out)[notice_size], bool& warn) {
    if (!notice_[0])
        return false;
    std::memcpy(out, notice_, sizeof out);
    warn = notice_warn_;
    notice_[0] = '\0';
    return true;
}

void ModsPage::refresh(bool rescan) {
    if (rescan)
        (void)sl_mods_scan();
    mod_count_ = sl_mods_list(mods_, max_mods);
    if (mod_count_ > max_mods)
        mod_count_ = max_mods;
}

void ModsPage::field(const char* name, const char* text) {
    if (std::strcmp(name, "md-add-path") == 0)
        std::snprintf(add_path_, sizeof add_path_, "%s", text ? text : "");
}

sl_result ModsPage::add_folder(const char* path) {
    if (!path || !path[0]) {
        set_notice("Select or enter a mod folder path first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    const sl_result r = sl_mods_add(path);
    char msg[notice_size];
    if (r == SL_OK) {
        std::snprintf(msg, sizeof msg, "Added mod");
        add_path_[0] = '\0';
    } else if (r == SL_ERROR_NOT_FOUND) {
        std::snprintf(msg, sizeof msg, "Folder not found: pick a mod folder containing files/ or textures/");
    } else {
        std::snprintf(msg, sizeof msg, "Could not add mod: %s", sl_result_string(r));
    }
    set_notice(msg, r != SL_OK);
    refresh(false);
    return r;
}

void ModsPage::on_folder_picked(void* user, sl_file_dialog_status status, const char* path) {
    auto* page = static_cast<ModsPage*>(user);
    if (!page || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        page->set_notice("Could not pick mod folder", true);
        return;
    }
    std::snprintf(page->add_path_, sizeof page->add_path_, "%s", path);
    (void)page->add_folder(page->add_path_);
}

void ModsPage::write(Markup& m, bool opened) {
    (void)opened;
    refresh(false);

    m.open("div", "md-list", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Installed mods (top overrides bottom)");
    if (mod_count_ == 0) {
        m.leaf("div", "md-empty", "lines");
        m.raw("<div class=\"line\">No mods found. Place mod folders (with files/, textures/, and optional mod.toml) "
              "in user:mods or add a folder below.</div>");
    } else {
        m.open("div", "md-box", "box");
        m.open("table", "md-table", "t");
        m.leaf("tr", "md-head", nullptr);
        m.raw("<th>#</th><th>Mod</th><th>Content</th><th>Order &amp; Toggle</th>");
        char id[32];
        for (uint32_t i = 0; i < mod_count_; ++i) {
            const sl_mod_info& mod = mods_[i];
            std::snprintf(id, sizeof id, "md-r%u", i);
            m.stop("tr", id, "pick", action_stop(StopKind::button, "md-toggle", mod.id));
            m.format("<td class=\"n\">%u</td><td><b>", i + 1);
            m.text(mod.name);
            m.raw("</b>");
            if (mod.version[0]) {
                m.raw(" <span class=\"dim\">v");
                m.text(mod.version);
                m.raw("</span>");
            }
            if (mod.author[0]) {
                m.raw(" <span class=\"dim\">by ");
                m.text(mod.author);
                m.raw("</span>");
            }
            m.raw("</td><td>");
            if (mod.has_files)
                m.raw("<span class=\"tag good\">Files</span> ");
            if (mod.has_textures)
                m.raw("<span class=\"tag accent\">Textures</span>");
            if (!mod.has_files && !mod.has_textures)
                m.raw("<span class=\"dim\">Empty</span>");
            m.raw("</td><td><span class=\"btns\">");
            m.raw("<span class=\"btn small");
            if (mod.enabled)
                m.raw(" active");
            m.raw("\" data-act=\"md-toggle\" data-v=\"");
            m.text(mod.id);
            m.raw("\">");
            m.raw(mod.enabled ? "On" : "Off");
            m.raw("</span>");
            if (i > 0) {
                m.raw("<span class=\"btn small\" data-act=\"md-up\" data-v=\"");
                m.text(mod.id);
                m.raw("\">Up</span>");
            }
            if (i + 1 < mod_count_) {
                m.raw("<span class=\"btn small\" data-act=\"md-down\" data-v=\"");
                m.text(mod.id);
                m.raw("\">Down</span>");
            }
            if (mod.external) {
                m.raw("<span class=\"btn small danger\" data-act=\"md-remove\" data-v=\"");
                m.text(mod.id);
                m.raw("\">&#x00D7;</span>");
            }
            m.raw("</span></td>");
        }
        m.close();
        m.close();
    }
    m.close();

    m.open("div", "md-add", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Add mod folder");
    m.open("div", "md-add-box", "rows");
    m.stop("div", "md-path-row", "field-row", action_stop(StopKind::field, "", "md-path-in"));
    m.raw("<span class=\"k\">Mod folder</span><input type=\"text\" class=\"field wide\" id=\"md-path-in\" "
          "data-field=\"md-add-path\" value=\"");
    m.text(add_path_);
    m.raw("\"/>");
    m.leaf("div", "md-path-hint", "hint-line");
    m.raw("<b>Format:</b> Mod folder with <span class=\"mono\">files/</span> (or <span class=\"mono\">game/</span>), "
          "<span class=\"mono\">textures/</span>, and an optional <span class=\"mono\">mod.toml</span>. "
          "<b>Path:</b> Browse, drag &amp; drop a folder onto the window, or enter an OS folder path or "
          "<span class=\"mono\">user:mods/&lt;name&gt;</span>.");
    char user_dir[SL_FS_PATH_SIZE];
    if (sl_fs_user_dir(SL_USER_DIR_DATA, user_dir, sizeof user_dir, nullptr) == SL_OK && user_dir[0]) {
        m.raw(" Auto-scan folder: <span class=\"mono\">");
        m.text(user_dir);
        m.raw("/mods</span>");
    }
    m.close();
    m.open("div", "md-add-btns", "btns");
    if (sl_window_has_file_dialog()) {
        m.stop("div", "md-browse-btn", "btn primary", action_stop(StopKind::button, "md-browse", nullptr));
        m.raw("Browse Folder&#x2026;");
    }
    m.stop("div", "md-add-btn", sl_window_has_file_dialog() ? "btn" : "btn primary",
           action_stop(StopKind::button, "md-add", nullptr));
    m.raw("Add Mod");
    m.stop("div", "md-rescan-btn", "btn", action_stop(StopKind::button, "md-scan", nullptr));
    m.raw("Rescan Mods");
    m.close();
    m.close();
}

bool ModsPage::act(const char* act, const char* value) {
    if (std::strcmp(act, "md-toggle") == 0 && value && value[0]) {
        refresh(false);
        for (uint32_t i = 0; i < mod_count_; ++i) {
            if (std::strcmp(mods_[i].id, value) == 0) {
                const int next = mods_[i].enabled ? 0 : 1;
                const sl_result r = sl_mods_set_enabled(value, next);
                char msg[notice_size];
                if (r == SL_OK)
                    std::snprintf(msg, sizeof msg, "%s: %s", mods_[i].name, next ? "enabled" : "disabled");
                else
                    std::snprintf(msg, sizeof msg, "Failed: %s", sl_result_string(r));
                set_notice(msg, r != SL_OK);
                refresh(false);
                return true;
            }
        }
        return true;
    }
    if (std::strcmp(act, "md-up") == 0 && value && value[0]) {
        const sl_result r = sl_mods_move(value, -1);
        set_notice(r == SL_OK ? "Moved mod higher in load order" : sl_result_string(r), r != SL_OK);
        refresh(false);
        return true;
    }
    if (std::strcmp(act, "md-down") == 0 && value && value[0]) {
        const sl_result r = sl_mods_move(value, 1);
        set_notice(r == SL_OK ? "Moved mod lower in load order" : sl_result_string(r), r != SL_OK);
        refresh(false);
        return true;
    }
    if (std::strcmp(act, "md-remove") == 0 && value && value[0]) {
        const sl_result r = sl_mods_remove(value);
        set_notice(r == SL_OK ? "Removed external mod" : sl_result_string(r), r != SL_OK);
        refresh(false);
        return true;
    }
    if (std::strcmp(act, "md-browse") == 0) {
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FOLDER;
        desc.title = "Select Mod Folder";
        desc.default_location = "user:mods/";
        desc.accept_label = "Select Folder";
        const sl_result r = sl_window_open_file_dialog(window_, &desc, on_folder_picked, this);
        if (r != SL_OK)
            set_notice(r == SL_ERROR_BUSY ? "Close the open file dialog first"
                                          : "Native folder picker unavailable; enter a folder path",
                       true);
        return true;
    }
    if (std::strcmp(act, "md-add") == 0) {
        (void)add_folder(add_path_);
        return true;
    }
    if (std::strcmp(act, "md-scan") == 0) {
        const sl_result r = sl_mods_scan();
        set_notice(r == SL_OK ? "Rescanned mods" : sl_result_string(r), r != SL_OK);
        refresh(false);
        return true;
    }
    return false;
}

} // namespace sonar::ui
