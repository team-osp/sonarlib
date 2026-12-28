// SPDX-License-Identifier: GPL-3.0-or-later
// The Texture Packs page: master toggle, dynamic multi-pack stacking (enable/disable, priority Up/Down),
// add from folder path, and live reload.
#include "ui/pages.hpp"

#include <sonar/fs.h>
#include <sonar/render.h>
#include <sonar/settings.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sonar::ui {

void TexturePacksPage::set_notice(const char* text, bool warn) {
    std::snprintf(notice_, sizeof notice_, "%s", text ? text : "");
    notice_warn_ = warn;
}

bool TexturePacksPage::take_notice(char (&out)[notice_size], bool& warn) {
    if (!notice_[0])
        return false;
    std::memcpy(out, notice_, sizeof out);
    warn = notice_warn_;
    notice_[0] = '\0';
    return true;
}

void TexturePacksPage::refresh() {
    pack_count_ = sl_texture_pack_list(packs_, max_packs);
    if (pack_count_ > max_packs)
        pack_count_ = max_packs;
}

void TexturePacksPage::field(const char* name, const char* text) {
    if (std::strcmp(name, "tp-add-path") == 0)
        std::snprintf(add_path_, sizeof add_path_, "%s", text ? text : "");
}

sl_result TexturePacksPage::add_folder(const char* path) {
    if (!path || !path[0]) {
        set_notice("Select or enter a texture pack folder path first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    const sl_result r = sl_texture_pack_add(path);
    char msg[notice_size];
    if (r == SL_OK) {
        std::snprintf(msg, sizeof msg, "Loaded texture pack");
        add_path_[0] = '\0';
    } else if (r == SL_ERROR_NOT_FOUND) {
        std::snprintf(msg, sizeof msg, "Folder not found: pick a directory containing tex1_*.png/.dds");
    } else {
        std::snprintf(msg, sizeof msg, "Could not load pack: %s", sl_result_string(r));
    }
    set_notice(msg, r != SL_OK);
    refresh();
    return r;
}

void TexturePacksPage::on_folder_picked(void* user, sl_file_dialog_status status, const char* path) {
    auto* page = static_cast<TexturePacksPage*>(user);
    if (!page || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        page->set_notice("Could not pick texture pack folder", true);
        return;
    }
    std::snprintf(page->add_path_, sizeof page->add_path_, "%s", path);
    (void)page->add_folder(page->add_path_);
}

void TexturePacksPage::write(Markup& m, bool opened, Snapshot& snapshot, const SettingRules& rules) {
    if (opened || pack_count_ == 0)
        refresh();
    // Always read live counts so stats update smoothly.
    refresh();

    const sl_setting packs_s = sl_settings_find("sonar.video.texture_packs");
    if (packs_s.id && setting_shown(packs_s, rules)) {
        m.open("div", "tp-master", "section");
        m.leaf("h2", nullptr, nullptr);
        m.raw("Status");
        m.open("div", nullptr, "rows");
        (void)write_setting(m, packs_s, "tp-enabled", true, snapshot, rules);
        m.close();
        m.close();
    }

    m.open("div", "tp-stack", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Pack stack (top overrides bottom)");
    if (pack_count_ == 0) {
        m.leaf("div", "tp-empty", "lines");
        m.raw("<div class=\"line\">No texture packs found. Place texture packs in user:textures or add a folder "
              "below.</div>");
    } else {
        m.open("div", "tp-box", "box");
        m.open("table", "tp-table", "t");
        m.leaf("tr", "tp-head", nullptr);
        m.raw("<th>#</th><th>Pack</th><th class=\"n\">Textures</th><th>Order &amp; Toggle</th>");
        char id[32];
        for (uint32_t i = 0; i < pack_count_; ++i) {
            const sl_texture_pack_info& p = packs_[i];
            std::snprintf(id, sizeof id, "tp-r%u", i);
            m.stop("tr", id, p.enabled ? "pick" : "pick", action_stop(StopKind::button, "tp-toggle", p.name));
            m.format("<td class=\"n\">%u</td><td>", i + 1);
            m.text(p.name);
            if (p.external)
                m.raw(" <span class=\"tag accent\">External</span>");
            m.format("</td><td class=\"n\">%u</td><td><span class=\"btns\">", p.file_count);
            m.raw("<span class=\"btn small");
            if (p.enabled)
                m.raw(" active");
            m.raw("\" data-act=\"tp-toggle\" data-v=\"");
            m.text(p.name);
            m.raw("\">");
            m.raw(p.enabled ? "On" : "Off");
            m.raw("</span>");
            if (i > 0) {
                m.raw("<span class=\"btn small\" data-act=\"tp-up\" data-v=\"");
                m.text(p.name);
                m.raw("\">Up</span>");
            }
            if (i + 1 < pack_count_) {
                m.raw("<span class=\"btn small\" data-act=\"tp-down\" data-v=\"");
                m.text(p.name);
                m.raw("\">Down</span>");
            }
            if (p.external) {
                m.raw("<span class=\"btn small danger\" data-act=\"tp-remove\" data-v=\"");
                m.text(p.name);
                m.raw("\">&#x00D7;</span>");
            }
            m.raw("</span></td>");
        }
        m.close();
        m.close();
    }
    m.close();

    m.open("div", "tp-add", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Load texture pack");
    m.open("div", "tp-add-box", "rows");
    m.stop("div", "tp-path-row", "field-row", action_stop(StopKind::field, "", "tp-path-in"));
    m.raw("<span class=\"k\">Pack folder</span><input type=\"text\" class=\"field wide\" id=\"tp-path-in\" "
          "data-field=\"tp-add-path\" value=\"");
    m.text(add_path_);
    m.raw("\"/>");
    m.leaf("div", "tp-path-hint", "hint-line");
    m.raw("<b>Format:</b> Dolphin texture pack folder containing <span class=\"mono\">tex1_*.png</span> or "
          "<span class=\"mono\">tex1_*.dds</span> files (subfolders scanned automatically). "
          "<b>Path:</b> Browse, drag &amp; drop a folder onto the window, or enter an OS folder path or "
          "<span class=\"mono\">user:textures/&lt;pack&gt;</span>.");
    char user_dir[SL_FS_PATH_SIZE];
    if (sl_fs_user_dir(SL_USER_DIR_DATA, user_dir, sizeof user_dir, nullptr) == SL_OK && user_dir[0]) {
        m.raw(" Auto-scan folder: <span class=\"mono\">");
        m.text(user_dir);
        m.raw("/textures</span>");
    }
    m.close();
    m.open("div", "tp-add-btns", "btns");
    if (sl_window_has_file_dialog()) {
        m.stop("div", "tp-browse-btn", "btn primary", action_stop(StopKind::button, "tp-browse", nullptr));
        m.raw("Browse Folder&#x2026;");
    }
    m.stop("div", "tp-add-btn", sl_window_has_file_dialog() ? "btn" : "btn primary",
           action_stop(StopKind::button, "tp-add", nullptr));
    m.raw("Add &amp; Load Pack");
    m.stop("div", "tp-rescan-btn", "btn", action_stop(StopKind::button, "tp-reload", nullptr));
    m.raw("Rescan Packs");
    m.close();
    m.close();
}

bool TexturePacksPage::act(const char* act, const char* value) {
    if (std::strcmp(act, "tp-toggle") == 0 && value && value[0]) {
        refresh();
        for (uint32_t i = 0; i < pack_count_; ++i) {
            if (std::strcmp(packs_[i].name, value) == 0) {
                const int next = packs_[i].enabled ? 0 : 1;
                const sl_result r = sl_texture_pack_set_enabled(value, next);
                char msg[notice_size];
                if (r == SL_OK)
                    std::snprintf(msg, sizeof msg, "%s: %s", value, next ? "enabled" : "disabled");
                else
                    std::snprintf(msg, sizeof msg, "Failed: %s", sl_result_string(r));
                set_notice(msg, r != SL_OK);
                refresh();
                return true;
            }
        }
        return true;
    }
    if (std::strcmp(act, "tp-up") == 0 && value && value[0]) {
        const sl_result r = sl_texture_pack_move(value, -1);
        set_notice(r == SL_OK ? "Moved pack higher in stack" : sl_result_string(r), r != SL_OK);
        refresh();
        return true;
    }
    if (std::strcmp(act, "tp-down") == 0 && value && value[0]) {
        const sl_result r = sl_texture_pack_move(value, 1);
        set_notice(r == SL_OK ? "Moved pack lower in stack" : sl_result_string(r), r != SL_OK);
        refresh();
        return true;
    }
    if (std::strcmp(act, "tp-remove") == 0 && value && value[0]) {
        const sl_result r = sl_texture_pack_remove(value);
        set_notice(r == SL_OK ? "Removed external pack" : sl_result_string(r), r != SL_OK);
        refresh();
        return true;
    }
    if (std::strcmp(act, "tp-browse") == 0) {
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FOLDER;
        desc.title = "Select Texture Pack Folder";
        desc.default_location = "user:textures/";
        desc.accept_label = "Select Folder";
        const sl_result r = sl_window_open_file_dialog(window_, &desc, on_folder_picked, this);
        if (r != SL_OK)
            set_notice(r == SL_ERROR_BUSY ? "Close the open file dialog first"
                                          : "Native folder picker unavailable; enter a folder path",
                       true);
        return true;
    }
    if (std::strcmp(act, "tp-add") == 0) {
        (void)add_folder(add_path_);
        return true;
    }
    if (std::strcmp(act, "tp-reload") == 0) {
        const sl_result r = sl_texture_pack_reload();
        set_notice(r == SL_OK ? "Rescanned texture packs" : sl_result_string(r), r != SL_OK);
        refresh();
        return true;
    }
    return false;
}

} // namespace sonar::ui
