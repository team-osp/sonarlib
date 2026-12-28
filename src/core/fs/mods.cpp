// SPDX-License-Identifier: GPL-3.0-or-later
#include "fs/mods.hpp"

#include "fs/file_system.hpp"
#include "fs/host_io.hpp"
#include "render/render.hpp"
#include "render/user_files.hpp"
#include "runtime/toml.hpp"

#include <sonar/base/sized.h>
#include <sonar/fs.h>
#include <sonar/log.h>
#include <sonar/mods.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string_view>

namespace sonar {
namespace {

constexpr const char* log_module = "mods";
constexpr const char* mods_root = "user:mods";
constexpr const char* key_order = "sonar.mods.order";
constexpr const char* key_disabled = "sonar.mods.disabled";
constexpr const char* key_paths = "sonar.mods.paths";
constexpr uint32_t max_mods = 64;

struct ModEntry {
    String id;
    String name;
    String version;
    String author;
    String description;
    String path;          // VFS path (user:mods/<id>) or host path
    String files_host;    // host path to files/ or game/ overlay, if any
    String textures_root; // VFS root to textures/ overlay, if any
    sl_mount tex_mount{0};
    bool enabled = true;
    bool external = false;
    bool has_files = false;
    bool has_textures = false;
};

struct ModsState {
    std::mutex mutex;
    Vector<ModEntry> mods;
    Vector<String> external_paths;
    Vector<String> order;
    Vector<String> disabled;
    Vector<sl_mount> file_mounts;
    uint32_t next_tex_mount = 1;
    bool settings_loaded = false;
};

ModsState& state() {
    static ModsState s;
    return s;
}

sl_setting ensure_hidden_string(const char* key, const char* label) {
    sl_setting s = sl_settings_find(key);
    if (s.id)
        return s;
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = SL_SETTING_STRING;
    desc.apply = SL_SETTING_APPLY_NOW;
    desc.flags = SL_SETTING_HIDDEN;
    desc.label = label;
    (void)sl_settings_register(&desc, &s);
    return s;
}

void split_lines(std::string_view text, Vector<String>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string_view::npos)
            end = text.size();
        std::string_view line = text.substr(pos, end - pos);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
            line.remove_suffix(1);
        while (!line.empty() && line.front() == ' ')
            line.remove_prefix(1);
        if (!line.empty()) {
            String item;
            if (item.assign(line))
                (void)out.push_back(std::move(item));
        }
        pos = end + 1;
    }
}

void join_lines(const Vector<String>& items, String& out) {
    (void)out.assign("");
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0)
            (void)out.append("\n");
        (void)out.append(items[i].view());
    }
}

void load_persisted(ModsState& st) {
    if (st.settings_loaded || !sl_is_initialized())
        return;
    st.settings_loaded = true;
    char buf[4096];
    size_t len = 0;
    if (const sl_setting s = ensure_hidden_string(key_order, "Mod load order");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_lines({buf, len}, st.order);
    if (const sl_setting s = ensure_hidden_string(key_disabled, "Disabled mods");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_lines({buf, len}, st.disabled);
    if (const sl_setting s = ensure_hidden_string(key_paths, "External mod paths");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_lines({buf, len}, st.external_paths);
}

void save_persisted(const ModsState& st) {
    if (!sl_is_initialized())
        return;
    String text;
    if (const sl_setting s = ensure_hidden_string(key_order, "Mod load order"); s.id) {
        join_lines(st.order, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
    if (const sl_setting s = ensure_hidden_string(key_disabled, "Disabled mods"); s.id) {
        join_lines(st.disabled, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
    if (const sl_setting s = ensure_hidden_string(key_paths, "External mod paths"); s.id) {
        join_lines(st.external_paths, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
}

bool contains(const Vector<String>& list, std::string_view value) {
    for (const String& s : list)
        if (s.view() == value)
            return true;
    return false;
}

size_t index_of(const Vector<String>& list, std::string_view value) {
    for (size_t i = 0; i < list.size(); ++i)
        if (list[i].view() == value)
            return i;
    return list.size();
}

bool is_vfs_path(std::string_view p) {
    const size_t colon = p.find(':');
    return colon != std::string_view::npos && colon > 1;
}

std::string_view base_folder_name(std::string_view path) {
    while (!path.empty() && (path.back() == '/' || path.back() == '\\'))
        path.remove_suffix(1);
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string_view::npos)
        return path.substr(slash + 1);
    const size_t colon = path.rfind(':');
    if (colon != std::string_view::npos)
        return path.substr(colon + 1);
    return path;
}

bool read_vfs_text(const char* path, ByteBuffer& out) {
    sl_file f{0};
    if (sl_fs_open(path, 0, &f) != SL_OK)
        return false;
    uint64_t sz = 0;
    if (sl_fs_size(f, &sz) != SL_OK || sz > 65536) {
        (void)sl_fs_close(f);
        return false;
    }
    if (!out.resize(static_cast<size_t>(sz))) {
        (void)sl_fs_close(f);
        return false;
    }
    size_t done = 0;
    while (done < sz) {
        size_t got = 0;
        if (sl_fs_read(f, done, out.data() + done, static_cast<size_t>(sz) - done, &got) != SL_OK || got == 0) {
            (void)sl_fs_close(f);
            return false;
        }
        done += got;
    }
    (void)sl_fs_close(f);
    return true;
}

void parse_manifest(const ByteBuffer& bytes, ModEntry& entry) {
    Vector<toml::Entry> entries;
    toml::Error err{};
    (void)toml::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()}, entries, err);
    for (const toml::Entry& e : entries) {
        if (e.type != toml::Type::string)
            continue;
        const std::string_view key = e.key.view();
        if (key == "name" || key == "mod.name")
            (void)entry.name.assign(e.string.view());
        else if (key == "version" || key == "mod.version")
            (void)entry.version.assign(e.string.view());
        else if (key == "author" || key == "mod.author")
            (void)entry.author.assign(e.string.view());
        else if (key == "description" || key == "mod.description")
            (void)entry.description.assign(e.string.view());
    }
}

void clear_mounts_locked(ModsState& st) {
    for (sl_mount m : st.file_mounts)
        if (m.id)
            (void)sl_fs_unmount(m);
    st.file_mounts.clear();
    for (ModEntry& e : st.mods) {
        if (e.tex_mount.id) {
            (void)sl_fs_unmount(e.tex_mount);
            e.tex_mount = sl_mount{0};
        }
    }
}

void apply_file_mounts_locked(ModsState& st) {
    for (sl_mount m : st.file_mounts)
        if (m.id)
            (void)sl_fs_unmount(m);
    st.file_mounts.clear();
    // Mount from lowest priority to highest so highest priority sits on top as newest_layer("game").
    for (size_t i = st.mods.size(); i > 0; --i) {
        const ModEntry& m = st.mods[i - 1];
        if (!m.enabled || !m.has_files || m.files_host.empty())
            continue;
        sl_mount_desc desc{};
        desc.name = "game";
        desc.host_path = m.files_host.c_str();
        desc.flags = SL_MOUNT_CASE_INSENSITIVE;
        sl_mount handle{0};
        if (sl_fs_mount(&desc, &handle) == SL_OK && handle.id) {
            (void)st.file_mounts.push_back(handle);
            SL_INFO(log_module, "mounted mod \"%s\" files overlay (%s)", m.id.c_str(), m.files_host.c_str());
        }
    }
}

void populate_user_mod(ModsState& st, const char* folder_name, Vector<ModEntry>& found) {
    if (!folder_name || !folder_name[0] || folder_name[0] == '.')
        return;
    ModEntry entry;
    (void)entry.id.assign(folder_name);
    (void)entry.name.assign(folder_name);
    String vpath;
    if (!vpath.assign(mods_root) || !vpath.append("/") || !vpath.append(folder_name))
        return;
    (void)entry.path.assign(vpath.view());
    entry.external = false;
    entry.enabled = !contains(st.disabled, entry.id.view());

    String sub;
    ByteBuffer manifest;
    if (sub.assign(vpath.view()) && sub.append("/mod.toml") && read_vfs_text(sub.c_str(), manifest))
        parse_manifest(manifest, entry);

    // Check textures/ subfolder.
    sl_file_info info{};
    if (sub.assign(vpath.view()) && sub.append("/textures") && sl_fs_stat(sub.c_str(), &info) == SL_OK &&
        info.is_directory) {
        entry.has_textures = true;
        (void)entry.textures_root.assign(sub.view());
    }

    // Check files/ or game/ subfolder and resolve host path under user data dir.
    char user_data[SL_FS_PATH_SIZE];
    if (sl_fs_user_dir(SL_USER_DIR_DATA, user_data, sizeof user_data, nullptr) == SL_OK) {
        for (const char* subname : {"files", "game"}) {
            if (sub.assign(vpath.view()) && sub.append("/") && sub.append(subname) &&
                sl_fs_stat(sub.c_str(), &info) == SL_OK && info.is_directory) {
                String host;
                if (host.assign(user_data) && host.append("/mods/") && host.append(folder_name) && host.append("/") &&
                    host.append(subname) && fs::host_stat(host.c_str()).kind == fs::HostKind::directory) {
                    entry.has_files = true;
                    (void)entry.files_host.assign(host.view());
                    break;
                }
            }
        }
    }
    (void)found.push_back(std::move(entry));
}

void populate_external_mod(ModsState& st, std::string_view raw_path, Vector<ModEntry>& found) {
    if (raw_path.empty() || is_vfs_path(raw_path))
        return;
    String host_path;
    if (!host_path.assign(raw_path))
        return;
    if (fs::host_stat(host_path.c_str()).kind != fs::HostKind::directory)
        return;
    const std::string_view base = base_folder_name(raw_path);
    if (base.empty())
        return;
    // Skip duplicate id.
    for (const ModEntry& existing : found)
        if (existing.id.view() == base)
            return;

    ModEntry entry;
    (void)entry.id.assign(base);
    (void)entry.name.assign(base);
    (void)entry.path.assign(raw_path);
    entry.external = true;
    entry.enabled = !contains(st.disabled, entry.id.view());

    char sub[SL_FS_PATH_SIZE];
    std::snprintf(sub, sizeof sub, "%s/mod.toml", host_path.c_str());
    ByteBuffer manifest;
    if (fs::host_stat(sub).kind == fs::HostKind::file && fs::host_read_file(sub, manifest) == SL_OK)
        parse_manifest(manifest, entry);

    for (const char* subname : {"files", "game"}) {
        std::snprintf(sub, sizeof sub, "%s/%s", host_path.c_str(), subname);
        if (fs::host_stat(sub).kind == fs::HostKind::directory) {
            entry.has_files = true;
            (void)entry.files_host.assign(sub);
            break;
        }
    }
    std::snprintf(sub, sizeof sub, "%s/textures", host_path.c_str());
    if (fs::host_stat(sub).kind == fs::HostKind::directory) {
        char mname[32];
        std::snprintf(mname, sizeof mname, "modtex%u", st.next_tex_mount++);
        sl_mount_desc mdesc{};
        mdesc.name = mname;
        mdesc.host_path = sub;
        sl_mount handle{0};
        if (sl_fs_mount(&mdesc, &handle) == SL_OK && handle.id) {
            entry.has_textures = true;
            entry.tex_mount = handle;
            char vroot[40];
            std::snprintf(vroot, sizeof vroot, "%s:", mname);
            (void)entry.textures_root.assign(vroot);
        }
    }
    (void)found.push_back(std::move(entry));
}

void rebuild_locked(ModsState& st) {
    clear_mounts_locked(st);
    st.mods.clear();
    load_persisted(st);

    Vector<ModEntry> found;
    struct DirScan {
        Vector<String> folders;
        static int on_entry(void* user, const char* entry_name, int is_directory) {
            if (!entry_name || !is_directory)
                return 0;
            auto* self = static_cast<DirScan*>(user);
            String s;
            if (s.assign(entry_name))
                (void)self->folders.push_back(std::move(s));
            return 0;
        }
    };
    DirScan scan;
    (void)sl_fs_list(mods_root, DirScan::on_entry, &scan);
    std::sort(scan.folders.begin(), scan.folders.end(),
              [](const String& a, const String& b) { return a.view() < b.view(); });
    for (const String& folder : scan.folders) {
        if (found.size() >= max_mods)
            break;
        populate_user_mod(st, folder.c_str(), found);
    }
    for (const String& ext : st.external_paths) {
        if (found.size() >= max_mods)
            break;
        populate_external_mod(st, ext.view(), found);
    }

    // Order by persisted load order, then alphabetical for newly discovered mods.
    std::sort(found.begin(), found.end(), [&](const ModEntry& a, const ModEntry& b) {
        const size_t ia = index_of(st.order, a.id.view());
        const size_t ib = index_of(st.order, b.id.view());
        if (ia != ib)
            return ia < ib;
        return a.id.view() < b.id.view();
    });

    st.mods = std::move(found);
    // Sync order list to discovered mods.
    st.order.clear();
    for (const ModEntry& m : st.mods) {
        String id;
        if (id.assign(m.id.view()))
            (void)st.order.push_back(std::move(id));
    }
    apply_file_mounts_locked(st);
}

void notify_texture_packs() {
    if (sl_render_is_initialized())
        (void)sl_texture_pack_reload();
}

} // namespace

void mods_texture_sources(Vector<ModTextureSource>& out) {
    out.clear();
    ModsState& st = state();
    std::lock_guard lock(st.mutex);
    for (const ModEntry& m : st.mods) {
        if (!m.enabled || !m.has_textures || m.textures_root.empty())
            continue;
        ModTextureSource src;
        char idbuf[SL_MOD_ID_SIZE + 8];
        std::snprintf(idbuf, sizeof idbuf, "mod:%s", m.id.c_str());
        if (src.id.assign(idbuf) && src.vfs_root.assign(m.textures_root.view()))
            (void)out.push_back(std::move(src));
    }
}

void mods_shutdown() {
    ModsState& st = state();
    std::lock_guard lock(st.mutex);
    if (sonar::fs::global_file_system().running())
        clear_mounts_locked(st);
    st.file_mounts.clear();
    st.mods.clear();
    st.external_paths.clear();
    st.order.clear();
    st.disabled.clear();
    st.settings_loaded = false;
    st.next_tex_mount = 1;
}

} // namespace sonar

using namespace sonar;

extern "C" {

sl_result sl_mods_scan(void) {
    if (!sl_is_initialized() || !sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    {
        ModsState& st = state();
        std::lock_guard lock(st.mutex);
        rebuild_locked(st);
    }
    notify_texture_packs();
    return SL_OK;
}

uint32_t sl_mods_list(sl_mod_info* out, uint32_t capacity) {
    ModsState& st = state();
    std::lock_guard lock(st.mutex);
    const auto count = static_cast<uint32_t>(st.mods.size());
    for (uint32_t i = 0; out && i < capacity && i < count; ++i) {
        const ModEntry& m = st.mods[i];
        sl_mod_info info{};
        std::snprintf(info.id, sizeof info.id, "%s", m.id.c_str());
        std::snprintf(info.name, sizeof info.name, "%s", m.name.c_str());
        std::snprintf(info.version, sizeof info.version, "%s", m.version.c_str());
        std::snprintf(info.author, sizeof info.author, "%s", m.author.c_str());
        std::snprintf(info.description, sizeof info.description, "%s", m.description.c_str());
        std::snprintf(info.path, sizeof info.path, "%s", m.path.c_str());
        info.enabled = m.enabled ? 1 : 0;
        info.external = m.external ? 1 : 0;
        info.has_files = m.has_files ? 1 : 0;
        info.has_textures = m.has_textures ? 1 : 0;
        info.priority = i;
        out[i] = info;
    }
    return count;
}

sl_result sl_mods_add(const char* raw_path) {
    if (!sl_is_initialized() || !sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    if (!raw_path || !raw_path[0])
        return SL_ERROR_INVALID_ARGUMENT;
    std::string_view sv(raw_path);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
    if (sv.size() >= 2 && ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    if (sv.empty() || sv.size() >= SL_FS_PATH_SIZE)
        return SL_ERROR_INVALID_ARGUMENT;
    char resolved[SL_FS_PATH_SIZE];
    if (is_vfs_path(sv)) {
        if (sv.size() < 5 || sv.substr(0, 5) != "user:")
            return SL_ERROR_INVALID_ARGUMENT;
        std::string_view rest = sv.substr(5);
        while (!rest.empty() && (rest.front() == '/' || rest.front() == '\\'))
            rest.remove_prefix(1);
        char user_root[SL_FS_PATH_SIZE];
        if (sl_fs_user_dir(SL_USER_DIR_DATA, user_root, sizeof user_root, nullptr) != SL_OK || !user_root[0])
            return SL_ERROR_NOT_FOUND;
        size_t ulen = std::strlen(user_root);
        while (ulen > 1 && (user_root[ulen - 1] == '/' || user_root[ulen - 1] == '\\'))
            user_root[--ulen] = '\0';
        const int written = rest.empty() ? std::snprintf(resolved, sizeof resolved, "%s", user_root)
                                         : std::snprintf(resolved, sizeof resolved, "%s/%.*s", user_root,
                                                         static_cast<int>(rest.size()), rest.data());
        if (written <= 0 || static_cast<size_t>(written) >= sizeof resolved)
            return SL_ERROR_INVALID_ARGUMENT;
    } else {
        std::memcpy(resolved, sv.data(), sv.size());
        resolved[sv.size()] = '\0';
    }
    const char* path = resolved;
    if (fs::host_stat(path).kind != fs::HostKind::directory)
        return SL_ERROR_NOT_FOUND;
    {
        ModsState& st = state();
        std::lock_guard lock(st.mutex);
        load_persisted(st);
        if (!contains(st.external_paths, path)) {
            String p;
            if (!p.assign(path) || !st.external_paths.push_back(std::move(p)))
                return SL_ERROR_OUT_OF_MEMORY;
        }
        const std::string_view id = base_folder_name(path);
        // Remove from disabled if previously disabled, and place at top of order.
        for (size_t i = 0; i < st.disabled.size(); ++i)
            if (st.disabled[i].view() == id) {
                st.disabled.erase(i);
                break;
            }
        for (size_t i = 0; i < st.order.size(); ++i)
            if (st.order[i].view() == id) {
                st.order.erase(i);
                break;
            }
        String top;
        if (top.assign(id) && st.order.push_back(std::move(top))) {
            for (size_t i = st.order.size() - 1; i > 0; --i)
                std::swap(st.order[i], st.order[i - 1]);
        }
        rebuild_locked(st);
        save_persisted(st);
    }
    notify_texture_packs();
    return SL_OK;
}

sl_result sl_mods_remove(const char* id) {
    if (!sl_is_initialized() || !sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    if (!id || !id[0])
        return SL_ERROR_INVALID_ARGUMENT;
    {
        ModsState& st = state();
        std::lock_guard lock(st.mutex);
        bool removed = false;
        for (size_t i = 0; i < st.external_paths.size(); ++i) {
            if (base_folder_name(st.external_paths[i].view()) == id) {
                st.external_paths.erase(i);
                removed = true;
                break;
            }
        }
        if (!removed)
            return SL_ERROR_NOT_FOUND;
        rebuild_locked(st);
        save_persisted(st);
    }
    notify_texture_packs();
    return SL_OK;
}

sl_result sl_mods_set_enabled(const char* id, int enabled) {
    if (!sl_is_initialized() || !sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    if (!id || !id[0])
        return SL_ERROR_INVALID_ARGUMENT;
    {
        ModsState& st = state();
        std::lock_guard lock(st.mutex);
        bool found = false;
        for (ModEntry& m : st.mods) {
            if (m.id.view() == id) {
                m.enabled = enabled != 0;
                found = true;
                break;
            }
        }
        if (!found)
            return SL_ERROR_NOT_FOUND;
        st.disabled.clear();
        for (const ModEntry& m : st.mods) {
            if (!m.enabled) {
                String s;
                if (s.assign(m.id.view()))
                    (void)st.disabled.push_back(std::move(s));
            }
        }
        apply_file_mounts_locked(st);
        save_persisted(st);
    }
    notify_texture_packs();
    return SL_OK;
}

sl_result sl_mods_move(const char* id, int32_t delta) {
    if (!sl_is_initialized() || !sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    if (!id || !id[0])
        return SL_ERROR_INVALID_ARGUMENT;
    {
        ModsState& st = state();
        std::lock_guard lock(st.mutex);
        size_t pos = st.mods.size();
        for (size_t i = 0; i < st.mods.size(); ++i)
            if (st.mods[i].id.view() == id) {
                pos = i;
                break;
            }
        if (pos == st.mods.size())
            return SL_ERROR_NOT_FOUND;
        if (delta == 0)
            return SL_OK;
        const int64_t target_i =
            std::clamp<int64_t>(static_cast<int64_t>(pos) + delta, 0, static_cast<int64_t>(st.mods.size()) - 1);
        const auto target = static_cast<size_t>(target_i);
        if (target == pos)
            return SL_OK;
        ModEntry moved = std::move(st.mods[pos]);
        st.mods.erase(pos);
        // Insert at target by pushing and shifting right.
        if (!st.mods.push_back(std::move(moved)))
            return SL_ERROR_OUT_OF_MEMORY;
        for (size_t i = st.mods.size() - 1; i > target; --i)
            std::swap(st.mods[i], st.mods[i - 1]);
        st.order.clear();
        for (const ModEntry& m : st.mods) {
            String s;
            if (s.assign(m.id.view()))
                (void)st.order.push_back(std::move(s));
        }
        apply_file_mounts_locked(st);
        save_persisted(st);
    }
    notify_texture_packs();
    return SL_OK;
}

void sl_mods_shutdown(void) { mods_shutdown(); }

} // extern "C"
