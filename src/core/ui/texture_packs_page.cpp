// SPDX-License-Identifier: GPL-3.0-or-later
// The Texture Packs page: master toggle, dynamic multi-pack stacking (enable/disable, priority Up/Down),
// add from folder path, and live reload.
#include "ui/pages.hpp"

#include "fs/archive.hpp"

#include <sonar/fs.h>
#include <sonar/render.h>
#include <sonar/settings.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace sonar::ui {

namespace {

bool resolve_extract_root(const char* archive_path, const char* sub_folder, char (&out_root)[SL_FS_PATH_SIZE],
                          bool& out_is_user_dir) {
    out_root[0] = '\0';
    out_is_user_dir = false;
    char user_dir[SL_FS_PATH_SIZE] = {};
    if (sl_fs_user_dir(SL_USER_DIR_DATA, user_dir, sizeof user_dir, nullptr) == SL_OK && user_dir[0]) {
        size_t len = std::strlen(user_dir);
        while (len > 1 && (user_dir[len - 1] == '/' || user_dir[len - 1] == '\\'))
            user_dir[--len] = '\0';
        const size_t sub_len = std::strlen(sub_folder);
        if (len + 1 + sub_len >= sizeof out_root)
            return false;
        std::memcpy(out_root, user_dir, len);
        out_root[len] = '/';
        std::memcpy(out_root + len + 1, sub_folder, sub_len + 1);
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

std::string_view base_name_of(std::string_view path) {
    while (!path.empty() && (path.back() == '/' || path.back() == '\\'))
        path.remove_suffix(1);
    const size_t sep = path.find_last_of("/\\:");
    return sep == std::string_view::npos ? path : path.substr(sep + 1);
}

} // namespace

ArchiveInstallJob::~ArchiveInstallJob() {
#if !defined(SL_PLATFORM_CONSOLE)
    cancel_.store(true, std::memory_order_release);
    if (worker_.joinable())
        worker_.join();
#endif
}

bool ArchiveInstallJob::active() const {
#if !defined(SL_PLATFORM_CONSOLE)
    return running_.load(std::memory_order_acquire);
#else
    return false;
#endif
}

void ArchiveInstallJob::label(char (&out)[96]) const {
#if !defined(SL_PLATFORM_CONSOLE)
    std::lock_guard lock(mutex_);
    std::snprintf(out, sizeof out, "%s", label_);
#else
    out[0] = '\0';
#endif
}

sl_result ArchiveInstallJob::start(const char* archive_path, const char* target_root_dir, bool target_is_user_dir) {
#if defined(SL_PLATFORM_CONSOLE)
    (void)archive_path;
    (void)target_root_dir;
    (void)target_is_user_dir;
    return SL_ERROR_UNSUPPORTED;
#else
    if (!archive_path || !archive_path[0] || !target_root_dir || !target_root_dir[0])
        return SL_ERROR_INVALID_ARGUMENT;
    if (running_.load(std::memory_order_acquire))
        return SL_ERROR_BUSY;
    if (worker_.joinable())
        worker_.join();

    {
        std::lock_guard lock(mutex_);
        const std::string_view bn = base_name_of(archive_path);
        std::snprintf(label_, sizeof label_, "%.*s", static_cast<int>(bn.size() < 95 ? bn.size() : 95), bn.data());
        dest_[0] = '\0';
        error_[0] = '\0';
        result_ = SL_OK;
        is_user_dir_ = target_is_user_dir;
    }
    cancel_.store(false, std::memory_order_release);
    finished_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    std::string src(archive_path);
    std::string root(target_root_dir);
    worker_ = std::thread([this, src = std::move(src), root = std::move(root)]() {
        char dest[SL_FS_PATH_SIZE] = {};
        char err[160] = {};
        const sl_result r = fs::extract_archive_to_subdir(src.c_str(), root.c_str(), dest, err, &cancel_);
        {
            std::lock_guard lock(mutex_);
            result_ = r;
            std::snprintf(dest_, sizeof dest_, "%s", dest);
            std::snprintf(error_, sizeof error_, "%s", err);
        }
        running_.store(false, std::memory_order_release);
        finished_.store(true, std::memory_order_release);
    });
    return SL_OK;
#endif
}

bool ArchiveInstallJob::take_finished(sl_result& out_result, char (&out_dest)[SL_FS_PATH_SIZE], char (&out_error)[160],
                                      char (&out_name)[96], bool& out_is_user_dir) {
#if defined(SL_PLATFORM_CONSOLE)
    (void)out_result;
    (void)out_dest;
    (void)out_error;
    (void)out_name;
    (void)out_is_user_dir;
    return false;
#else
    if (!finished_.exchange(false, std::memory_order_acq_rel))
        return false;
    if (worker_.joinable())
        worker_.join();
    std::lock_guard lock(mutex_);
    out_result = result_;
    std::snprintf(out_dest, sizeof out_dest, "%s", dest_);
    std::snprintf(out_error, sizeof out_error, "%s", error_);
    std::snprintf(out_name, sizeof out_name, "%s", label_);
    out_is_user_dir = is_user_dir_;
    return true;
#endif
}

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
        set_notice("Select or enter a texture pack folder or archive path first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (fs::is_archive_path(path))
        return add_archive(path);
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

sl_result TexturePacksPage::add_archive(const char* path) {
    if (!path || !path[0]) {
        set_notice("Select a .zip or .7z archive first", true);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    char root[SL_FS_PATH_SIZE] = {};
    bool is_user = false;
    if (!resolve_extract_root(path, "textures", root, is_user)) {
        set_notice("Could not locate textures folder for extraction", true);
        return SL_ERROR_IO;
    }
    const sl_result r = archive_job_.start(path, root, is_user);
    char msg[notice_size];
    if (r == SL_OK) {
        char lbl[96];
        archive_job_.label(lbl);
        add_path_[0] = '\0';
        std::snprintf(msg, sizeof msg, "Extracting \"%.96s\"\xE2\x80\xA6", lbl);
    } else if (r == SL_ERROR_BUSY) {
        std::snprintf(msg, sizeof msg, "Another texture pack archive is already extracting");
    } else {
        std::snprintf(msg, sizeof msg, "Could not start extraction: %s", sl_result_string(r));
    }
    set_notice(msg, r != SL_OK);
    return r;
}

void TexturePacksPage::poll_archive() {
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
    const std::string_view pack_name = base_name_of(dest);
    char add_target[SL_FS_PATH_SIZE];
    if (is_user && !pack_name.empty())
        std::snprintf(add_target, sizeof add_target, "user:textures/%.*s",
                      static_cast<int>(pack_name.size() < 256 ? pack_name.size() : 256), pack_name.data());
    else
        std::snprintf(add_target, sizeof add_target, "%s", dest);
    const sl_result lr = sl_texture_pack_add(add_target);
    if (lr == SL_OK) {
        std::snprintf(msg, sizeof msg, "Installed & loaded texture pack \"%.*s\"",
                      static_cast<int>(pack_name.size() < 80 ? pack_name.size() : 80), pack_name.data());
    } else {
        std::snprintf(msg, sizeof msg, "Extracted pack, but load failed: %s", sl_result_string(lr));
    }
    set_notice(msg, lr != SL_OK);
    refresh();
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

void TexturePacksPage::on_archive_picked(void* user, sl_file_dialog_status status, const char* path) {
    auto* page = static_cast<TexturePacksPage*>(user);
    if (!page || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        page->set_notice("Could not pick texture pack archive", true);
        return;
    }
    (void)page->add_archive(path);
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
    if (archive_job_.active()) {
        char lbl[96];
        archive_job_.label(lbl);
        m.leaf("div", "tp-extracting", "statusline");
        m.raw("Extracting archive &quot;");
        m.text(lbl);
        m.raw("&quot;&#x2026; The pack will load automatically when finished.");
    }
    m.open("div", "tp-add-box", "rows");
    m.stop("div", "tp-path-row", "field-row", action_stop(StopKind::field, "", "tp-path-in"));
    m.raw("<span class=\"k\">Pack folder / archive</span><input type=\"text\" class=\"field wide\" id=\"tp-path-in\" "
          "data-field=\"tp-add-path\" value=\"");
    m.text(add_path_);
    m.raw("\"/>");
    m.leaf("div", "tp-path-hint", "hint-line");
    m.raw("<b>Format:</b> Dolphin texture pack folder or archive (<span class=\"mono\">.7z</span>, "
          "<span class=\"mono\">.zip</span>, <span class=\"mono\">.tar.*</span>, <span class=\"mono\">.rar</span>) "
          "containing <span class=\"mono\">tex1_*.png</span> or <span class=\"mono\">tex1_*.dds</span> files. "
          "<b>Path:</b> Browse, drag &amp; drop a folder or archive onto the window, or enter a path.");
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
        m.stop("div", "tp-browse-archive", "btn", action_stop(StopKind::button, "tp-browse-archive", nullptr));
        m.raw("Import Archive (.zip / .7z)&#x2026;");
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
    if (std::strcmp(act, "tp-browse-archive") == 0) {
        static constexpr sl_file_dialog_filter filters[] = {
            {"Archives (*.7z, *.zip, *.tar, *.gz, *.xz, *.zst, *.rar)",
             "7z;zip;tar;gz;tgz;xz;txz;bz2;tbz2;zst;tzst;rar"},
            {"All Files", "*"},
        };
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FILE;
        desc.title = "Import Texture Pack Archive (.7z / .zip)";
        desc.default_location = "user:textures/";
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
