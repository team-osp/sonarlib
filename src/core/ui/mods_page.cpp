// SPDX-License-Identifier: GPL-3.0-or-later
// The Mods page: discover, add, enable/disable, and reorder data & texture mods.
#include "ui/pages.hpp"

#include "fs/archive.hpp"

#include <sonar/fs.h>

#include <cstdio>
#include <cstring>
#include <string_view>

namespace sonar::ui {

namespace {

bool resolve_mod_extract_root(const char* archive_path, char (&out_root)[SL_FS_PATH_SIZE], bool& out_is_user_dir) {
    out_root[0] = '\0';
    out_is_user_dir = false;
    char user_dir[SL_FS_PATH_SIZE] = {};
    if (sl_fs_user_dir(SL_USER_DIR_DATA, user_dir, sizeof user_dir, nullptr) == SL_OK && user_dir[0]) {
        size_t len = std::strlen(user_dir);
        while (len > 1 && (user_dir[len - 1] == '/' || user_dir[len - 1] == '\\'))
            user_dir[--len] = '\0';
        if (len + 6 >= sizeof out_root)
            return false;
        std::memcpy(out_root, user_dir, len);
        std::memcpy(out_root + len, "/mods", 6);
        out_is_user_dir = true;
        return true;
    }
    if (!archive_path || !archive_path[0])
        return false;
    std::string_view sv(archive_path);
    const size_t sep = sv.find_last_of("/\\");
    if (sep == std::string_view::npos || sep == 0 || sep >= sizeof out_root)
        return false;
    std::memcpy(out_root, sv.data(), sep);
    out_root[sep] = '\0';
    return true;
}

std::string_view mod_base_name(std::string_view path) {
    while (!path.empty() && (path.back() == '/' || path.back() == '\\'))
        path.remove_suffix(1);
    const size_t sep = path.find_last_of("/\\:");
    return sep == std::string_view::npos ? path : path.substr(sep + 1);
}

} // namespace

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
        set_notice("Select or enter a mod folder or archive path first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (fs::is_archive_path(path))
        return add_archive(path);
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

sl_result ModsPage::add_archive(const char* path) {
    if (!path || !path[0]) {
        set_notice("Select a .zip or .7z archive first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    char root[SL_FS_PATH_SIZE] = {};
    bool is_user = false;
    if (!resolve_mod_extract_root(path, root, is_user)) {
        set_notice("Could not locate mods folder for extraction", true);
        return SL_ERROR_IO;
    }
    const sl_result r = archive_job_.start(path, root, is_user);
    char msg[notice_size];
    if (r == SL_OK) {
        char lbl[96];
        archive_job_.label(lbl);
        add_path_[0] = '\0';
        std::snprintf(msg, sizeof msg, "Extracting mod \"%.96s\"\xE2\x80\xA6", lbl);
    } else if (r == SL_ERROR_BUSY) {
        std::snprintf(msg, sizeof msg, "Another mod archive is already extracting");
    } else {
        std::snprintf(msg, sizeof msg, "Could not start extraction: %s", sl_result_string(r));
    }
    set_notice(msg, r != SL_OK);
    return r;
}

void ModsPage::poll_archive() {
    sl_result r = SL_OK;
    char dest[SL_FS_PATH_SIZE] = {};
    char err[160] = {};
    char name[96] = {};
    bool is_user = false;
    if (!archive_job_.take_finished(r, dest, err, name, is_user))
        return;
    char msg[notice_size];
    if (r != SL_OK) {
        std::snprintf(msg, sizeof msg, "Extract failed (%.48s): %.80s", name, err[0] ? err : sl_result_string(r));
        set_notice(msg, true);
        return;
    }
    const std::string_view mod_name = mod_base_name(dest);
    const sl_result lr = is_user ? sl_mods_scan() : sl_mods_add(dest);
    if (lr == SL_OK)
        std::snprintf(msg, sizeof msg, "Installed mod \"%.*s\"",
                      static_cast<int>(mod_name.size() < 80 ? mod_name.size() : 80), mod_name.data());
    else
        std::snprintf(msg, sizeof msg, "Extracted mod, but scan failed: %s", sl_result_string(lr));
    set_notice(msg, lr != SL_OK);
    refresh(false);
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

void ModsPage::on_archive_picked(void* user, sl_file_dialog_status status, const char* path) {
    auto* page = static_cast<ModsPage*>(user);
    if (!page || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        page->set_notice("Could not pick mod archive", true);
        return;
    }
    (void)page->add_archive(path);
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
    m.raw("Add mod");
    if (archive_job_.active()) {
        char lbl[96];
        archive_job_.label(lbl);
        m.leaf("div", "md-extracting", "statusline");
        m.raw("Extracting archive &quot;");
        m.text(lbl);
        m.raw("&quot;&#x2026; The mod will appear automatically when finished.");
    }
    m.open("div", "md-add-box", "rows");
    m.stop("div", "md-path-row", "field-row", action_stop(StopKind::field, "", "md-path-in"));
    m.raw("<span class=\"k\">Mod folder / archive</span><input type=\"text\" class=\"field wide\" id=\"md-path-in\" "
          "data-field=\"md-add-path\" value=\"");
    m.text(add_path_);
    m.raw("\"/>");
    m.leaf("div", "md-path-hint", "hint-line");
    m.raw(
        "<b>Format:</b> Mod folder or archive (<span class=\"mono\">.7z</span>, <span class=\"mono\">.zip</span>, "
        "<span class=\"mono\">.tar.*</span>, <span class=\"mono\">.rar</span>) with <span class=\"mono\">files/</span> "
        "(or <span class=\"mono\">game/</span>), <span class=\"mono\">textures/</span>, and an optional "
        "<span class=\"mono\">mod.toml</span>. <b>Path:</b> Browse, drag &amp; drop a folder or archive onto the "
        "window, or enter a path.");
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
        m.stop("div", "md-browse-archive", "btn", action_stop(StopKind::button, "md-browse-archive", nullptr));
        m.raw("Import Archive (.zip / .7z)&#x2026;");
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
    if (std::strcmp(act, "md-browse-archive") == 0) {
        static constexpr sl_file_dialog_filter filters[] = {
            {"Archives (*.7z, *.zip, *.tar, *.gz, *.xz, *.zst, *.rar)",
             "7z;zip;tar;gz;tgz;xz;txz;bz2;tbz2;zst;tzst;rar"},
            {"All Files", "*"},
        };
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FILE;
        desc.title = "Import Mod Archive (.7z / .zip)";
        desc.default_location = "user:mods/";
        desc.accept_label = "Import";
        desc.filters = filters;
        desc.filter_count = 2;
        const sl_result r = sl_window_open_file_dialog(window_, &desc, on_archive_picked, this);
        if (r != SL_OK)
            set_notice(r == SL_ERROR_BUSY ? "Close the open file dialog first"
                                          : "Native file picker unavailable; enter an archive path",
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
