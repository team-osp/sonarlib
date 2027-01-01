// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/texture_pack.hpp"

#include "fs/host_io.hpp"
#include "fs/file_system.hpp"
#include "fs/mods.hpp"
#include "render/dds.hpp"
#include "render/texture_levels.hpp"
#include "render/user_files.hpp"

#include "platform/platform.hpp"

#include <sonar/base/memory.hpp>
#include <sonar/fs.h>
#include <sonar/log.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>
#include <sonar/time.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace sonar::render {
namespace {

std::atomic<uint32_t> g_generation{0};
std::atomic<uint32_t> g_generations{0}; // the last generation given

constexpr char root[] = "user:textures";
constexpr uint32_t max_loaders = 2;
constexpr const char* key_pack_order = "sonar.video.texture_pack_order";
constexpr const char* key_pack_disabled = "sonar.video.texture_pack_disabled";
constexpr const char* key_pack_paths = "sonar.video.texture_pack_paths";

sl_setting ensure_pack_setting(const char* key, const char* label) {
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

void split_pack_lines(std::string_view text, Vector<String>& out) {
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

void join_pack_lines(const Vector<String>& items, String& out) {
    (void)out.assign("");
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0)
            (void)out.append("\n");
        (void)out.append(items[i].view());
    }
}

bool list_has(const Vector<String>& items, std::string_view value) {
    for (const String& s : items)
        if (s.view() == value)
            return true;
    return false;
}

size_t list_index(const Vector<String>& items, std::string_view value) {
    for (size_t i = 0; i < items.size(); ++i)
        if (items[i].view() == value)
            return i;
    return items.size();
}

bool is_vfs_root(std::string_view path) {
    const size_t colon = path.find(':');
    return colon != std::string_view::npos && colon > 1;
}

std::string_view pack_base_name(std::string_view path) {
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

// The GX format a pack name ends in (`_<format>`), 0 to 14; 255 for another ending.
uint8_t name_gx_format(std::string_view name) {
    const size_t underscore = name.rfind('_');
    if (underscore == std::string_view::npos || underscore + 1 == name.size() || name.size() - underscore > 3)
        return 255;
    uint32_t value = 0;
    for (size_t i = underscore + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9')
            return 255;
        value = value * 10 + static_cast<uint32_t>(name[i] - '0');
    }
    return value <= 14 ? static_cast<uint8_t>(value) : 255;
}

uint32_t next_generation() {
    uint32_t generation = 0;
    while (generation == 0)
        generation = g_generations.fetch_add(1, std::memory_order_relaxed) + 1;
    return generation;
}

const char* format_name(sl_texture_format format) {
    switch (format) {
    case SL_TEXTURE_RGBA8: return "RGBA8";
    case SL_TEXTURE_BC1: return "BC1";
    case SL_TEXTURE_BC2: return "BC2";
    case SL_TEXTURE_BC3: return "BC3";
    case SL_TEXTURE_BC7: return "BC7";
    default: return "this format";
    }
}

} // namespace

uint32_t texture_pack_generation() { return g_generation.load(std::memory_order_acquire); }

struct TexturePacks::Index {
    struct File {
        uint32_t path; // in chars, NUL-terminated
        uint32_t name; // in chars, name_size of them
        uint32_t name_size;
        uint32_t folder;
        uint8_t gx_format;
        bool arb; // its name held _arb: arbitrary levels, which the texture detail's LOD bias reads
    };
    uint32_t generation = 0;
    Vector<char> chars;
    Vector<File> files;
    HashMap<std::string_view, uint32_t> names; // a name's first file
};

// ---- The index ------------------------------------------------------------------------------------------------

bool TexturePacks::start_jobs() {
    if (!jobs_started_)
        jobs_started_ = jobs_.start(max_loaders, 16);
    return jobs_started_;
}

void TexturePacks::set(bool on) {
    if (on == on_)
        return;
    on_ = on;
    Index* old = nullptr;
    {
        std::lock_guard lock(mutex_);
        index_serial_.fetch_add(1, std::memory_order_relaxed);
        old = index_;
        index_ = nullptr;
        g_generation.store(0, std::memory_order_release);
        files_.store(0, std::memory_order_relaxed);
        if (on)
            user_files_game_id(game_id_);
    }
    mem_delete(old);
    if (!on)
        return;
    if (!start_jobs())
        SL_WARN("render", "texture packs: no worker thread started, so they are indexed and loaded on the caller's");
    jobs_.submit(group_, &index_job, this);
}

void TexturePacks::set_levels(bool on) {
    std::lock_guard lock(mutex_);
    if (on == levels_)
        return;
    levels_ = on;
    if (index_) {
        index_->generation = next_generation();
        g_generation.store(index_->generation, std::memory_order_release);
    }
}

void TexturePacks::load_stack_settings_locked() {
    if (stack_settings_loaded_ || !sl_is_initialized())
        return;
    stack_settings_loaded_ = true;
    char buf[4096];
    size_t len = 0;
    if (const sl_setting s = ensure_pack_setting(key_pack_order, "Texture pack order");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_pack_lines({buf, len}, pack_order_);
    if (const sl_setting s = ensure_pack_setting(key_pack_disabled, "Disabled texture packs");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_pack_lines({buf, len}, pack_disabled_);
    if (const sl_setting s = ensure_pack_setting(key_pack_paths, "External texture pack paths");
        s.id && sl_settings_get_string(s, buf, sizeof buf, &len) == SL_OK && len > 0)
        split_pack_lines({buf, len}, pack_external_paths_);
}

void TexturePacks::save_stack_settings_locked() const {
    if (!sl_is_initialized())
        return;
    String text;
    if (const sl_setting s = ensure_pack_setting(key_pack_order, "Texture pack order"); s.id) {
        join_pack_lines(pack_order_, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
    if (const sl_setting s = ensure_pack_setting(key_pack_disabled, "Disabled texture packs"); s.id) {
        join_pack_lines(pack_disabled_, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
    if (const sl_setting s = ensure_pack_setting(key_pack_paths, "External texture pack paths"); s.id) {
        join_pack_lines(pack_external_paths_, text);
        (void)sl_settings_set_string(s, text.c_str());
    }
}

void TexturePacks::clear_external_mounts_locked() {
    for (PackEntry& p : packs_) {
        if (p.mount.id && sonar::fs::global_file_system().running())
            (void)sl_fs_unmount(p.mount);
        p.mount = sl_mount{0};
    }
}

void TexturePacks::discover_packs_locked(const char* id, Vector<PackEntry>& out) {
    out.clear();
    load_stack_settings_locked();
    if (!sonar::fs::global_file_system().running())
        return;

    // 1. Built-in Dolphin user:textures folders matching game ID or marker files.
    if (id && id[0]) {
        const std::string_view game(id), game3 = game.substr(0, 3);
        static constexpr std::string_view marker_suffix[] = {".txt"};
        UserWalk walk;
        walk.suffixes = marker_suffix;
        walk.suffix_count = 1;
        if (walk.walk(root)) {
            Vector<String> folders;
            const auto exists = [&](std::string_view folder) {
                char p[SL_FS_PATH_SIZE];
                std::snprintf(p, sizeof p, "%s/%.*s", root, static_cast<int>(folder.size()), folder.data());
                sl_file_info info{};
                return sl_fs_stat(p, &info) == SL_OK;
            };
            auto add_folder = [&](std::string_view folder) {
                if (folder.empty() || list_has(folders, folder))
                    return;
                String s;
                if (s.assign(folder))
                    (void)folders.push_back(std::move(s));
            };
            if (exists(game))
                add_folder(game);
            else if (exists(game3))
                add_folder(game3);
            for (uint32_t i = 0; i < walk.files.size(); ++i) {
                const std::string_view file = walk.file(i);
                if (!ends_with_folded(file, ".txt"))
                    continue;
                const size_t slash = file.rfind('/');
                if (slash == std::string_view::npos)
                    continue;
                const std::string_view stem = file.substr(slash + 1, file.size() - (slash + 1) - 4);
                if (stem == game || stem == game3 || stem == "all")
                    add_folder(file.substr(0, file.find('/')));
            }
            std::sort(folders.begin(), folders.end(),
                      [](const String& a, const String& b) { return a.view() < b.view(); });
            for (const String& folder : folders) {
                PackEntry e;
                char p[SL_FS_PATH_SIZE];
                std::snprintf(p, sizeof p, "%s/%s", root, folder.c_str());
                if (e.name.assign(folder.view()) && e.path.assign(p) && e.vfs_root.assign(p)) {
                    e.enabled = !list_has(pack_disabled_, e.name.view());
                    (void)out.push_back(std::move(e));
                }
            }
        }
    }

    // 2. External user-added pack directories.
    for (const String& raw : pack_external_paths_) {
        const std::string_view base = pack_base_name(raw.view());
        if (base.empty())
            continue;
        bool dup = false;
        for (const PackEntry& existing : out)
            if (existing.name.view() == base) {
                dup = true;
                break;
            }
        if (dup)
            continue;
        PackEntry e;
        if (!e.name.assign(base) || !e.path.assign(raw.view()))
            continue;
        e.external = true;
        e.enabled = !list_has(pack_disabled_, e.name.view());
        if (is_vfs_root(raw.view())) {
            sl_file_info info{};
            if (sl_fs_stat(raw.c_str(), &info) != SL_OK || !info.is_directory)
                continue;
            (void)e.vfs_root.assign(raw.view());
        } else {
            if (fs::host_stat(raw.c_str()).kind != fs::HostKind::directory)
                continue;
            char mname[32];
            std::snprintf(mname, sizeof mname, "texpack%u", next_ext_mount_++);
            sl_mount_desc mdesc{};
            mdesc.name = mname;
            mdesc.host_path = raw.c_str();
            sl_mount handle{0};
            if (sl_fs_mount(&mdesc, &handle) != SL_OK || !handle.id)
                continue;
            e.mount = handle;
            char vroot[40];
            std::snprintf(vroot, sizeof vroot, "%s:", mname);
            (void)e.vfs_root.assign(vroot);
        }
        (void)out.push_back(std::move(e));
    }

    // 3. Enabled mods that provide a textures/ folder.
    Vector<ModTextureSource> mod_sources;
    mods_texture_sources(mod_sources);
    for (const ModTextureSource& ms : mod_sources) {
        PackEntry e;
        if (e.name.assign(ms.id.view()) && e.path.assign(ms.vfs_root.view()) && e.vfs_root.assign(ms.vfs_root.view())) {
            e.from_mod = true;
            e.enabled = !list_has(pack_disabled_, e.name.view());
            (void)out.push_back(std::move(e));
        }
    }

    // Order by persisted stack priority, preserving discovery order for newly seen packs.
    std::stable_sort(out.begin(), out.end(), [&](const PackEntry& a, const PackEntry& b) {
        const size_t ia = list_index(pack_order_, a.name.view());
        const size_t ib = list_index(pack_order_, b.name.view());
        return ia < ib;
    });
}

void TexturePacks::trigger_reindex_locked() {
    index_serial_.fetch_add(1, std::memory_order_relaxed);
    if (!on_)
        return;
    user_files_game_id(game_id_);
}

void TexturePacks::build_index() {
    char id[16];
    uint64_t serial = 0;
    Vector<String> pack_names;
    Vector<String> pack_roots;
    Vector<uint8_t> pack_enabled;
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            return;
        serial = index_serial_.load(std::memory_order_relaxed);
        std::memcpy(id, game_id_, sizeof id);
        clear_external_mounts_locked();
        discover_packs_locked(id, packs_);
        for (const PackEntry& p : packs_) {
            String n, r;
            if (n.assign(p.name.view()) && r.assign(p.vfs_root.view())) {
                (void)pack_names.push_back(std::move(n));
                (void)pack_roots.push_back(std::move(r));
                (void)pack_enabled.push_back(p.enabled ? 1 : 0);
            }
        }
    }
    if (pack_names.empty()) {
        if (id[0] == '\0')
            SL_INFO("render", "texture packs: the game gave no ID, so no pack is in use");
        else
            SL_INFO("render", "texture packs: %s holds no pack of %s", root, id);
        Index* old = nullptr;
        {
            std::lock_guard lock(mutex_);
            if (!stopping_ && index_serial_.load(std::memory_order_relaxed) == serial) {
                old = index_;
                index_ = nullptr;
                files_.store(0, std::memory_order_relaxed);
                g_generation.store(0, std::memory_order_release);
            }
        }
        mem_delete(old);
        return;
    }

    static constexpr std::string_view tex_suffixes[] = {".dds", ".png"};
    Index* index = mem_new<Index>();
    if (!index)
        return;
    bool ok = true;
    Vector<uint32_t> pack_file_counts;
    ok = pack_file_counts.resize(pack_names.size(), 0);
    for (uint32_t f = 0; ok && f < pack_names.size(); ++f) {
        if (!pack_enabled[f])
            continue;
        UserWalk walk;
        walk.suffixes = tex_suffixes;
        walk.suffix_count = 2;
        walk.serial = &index_serial_;
        walk.wanted = serial;
        if (!walk.walk(pack_roots[f].c_str())) {
            if (walk.stopped()) {
                mem_delete(index);
                return;
            }
            continue;
        }
        walk.sort();
        const std::string_view root_str = pack_roots[f].view();
        const bool ends_colon = !root_str.empty() && root_str.back() == ':';
        for (uint32_t i = 0; ok && i < walk.files.size(); ++i) {
            const std::string_view file = walk.file(i);
            const size_t slash = file.rfind('/');
            const std::string_view base = slash == std::string_view::npos ? file : file.substr(slash + 1);
            const size_t dot = base.rfind('.');
            if (dot == std::string_view::npos)
                continue;
            const std::string_view stem = base.substr(0, dot);
            if (stem.substr(0, 5) != "tex1_")
                continue;
            if (index->files.size() >= max_files) {
                SL_WARN("render", "texture packs: past %u files, the rest are not indexed", max_files);
                break;
            }
            const size_t arb = stem.rfind("_arb");
            Index::File entry{};
            entry.folder = f;
            entry.arb = arb != std::string_view::npos;
            const size_t at = index->chars.size();
            const size_t name_size = stem.size() - (entry.arb ? 4 : 0);
            const size_t path_size = root_str.size() + (ends_colon ? 0 : 1) + file.size() + 1;
            ok = index->chars.resize(at + name_size + path_size);
            if (!ok)
                break;
            char* name = index->chars.data() + at;
            if (entry.arb) {
                std::memcpy(name, stem.data(), arb);
                std::memcpy(name + arb, stem.data() + arb + 4, stem.size() - arb - 4);
            } else {
                std::memcpy(name, stem.data(), stem.size());
            }
            if (ends_colon)
                std::snprintf(name + name_size, path_size, "%.*s%.*s", static_cast<int>(root_str.size()),
                              root_str.data(), static_cast<int>(file.size()), file.data());
            else
                std::snprintf(name + name_size, path_size, "%.*s/%.*s", static_cast<int>(root_str.size()),
                              root_str.data(), static_cast<int>(file.size()), file.data());
            entry.name = static_cast<uint32_t>(at);
            entry.name_size = static_cast<uint32_t>(name_size);
            entry.path = static_cast<uint32_t>(at + name_size);
            entry.gx_format = name_gx_format(std::string_view(name, name_size));
            ok = index->files.push_back(entry);
            ++pack_file_counts[f];
        }
    }

    Vector<uint8_t> repeated;
    ok = ok && index->names.reserve(index->files.size()) && repeated.resize(pack_names.size(), 0);
    for (uint32_t i = 0; ok && i < index->files.size(); ++i) {
        const Index::File& entry = index->files[i];
        const auto inserted =
            index->names.try_emplace(std::string_view(index->chars.data() + entry.name, entry.name_size), i);
        ok = inserted.value != nullptr;
        if (ok && !inserted.inserted)
            repeated[entry.folder] = 1;
    }
    if (!ok) {
        SL_WARN("render", "texture packs: memory ran out while indexing %s", root);
        mem_delete(index);
        return;
    }
    for (uint32_t f = 0; f < pack_names.size(); ++f) {
        if (!pack_enabled[f])
            continue;
        SL_INFO("render", "texture packs: %s is in use (#%u, %u files)", pack_roots[f].c_str(), f + 1,
                pack_file_counts[f]);
        if (repeated[f])
            SL_WARN("render", "texture packs: %s repeats names already indexed: higher-priority pack wins",
                    pack_names[f].c_str());
    }

    const auto count = static_cast<uint32_t>(index->names.size());
    Index* old = nullptr;
    {
        std::lock_guard lock(mutex_);
        if (!stopping_ && index_serial_.load(std::memory_order_relaxed) == serial) {
            for (uint32_t f = 0; f < packs_.size() && f < pack_file_counts.size(); ++f)
                packs_[f].file_count = pack_file_counts[f];
            old = index_;
            if (count > 0) {
                index->generation = next_generation();
                index_ = index;
                index = nullptr;
                files_.store(count, std::memory_order_relaxed);
                g_generation.store(index_->generation, std::memory_order_release);
            } else {
                index_ = nullptr;
                files_.store(0, std::memory_order_relaxed);
                g_generation.store(0, std::memory_order_release);
            }
        }
    }
    mem_delete(old);
    if (index && count == 0)
        SL_INFO("render", "texture packs: the enabled packs hold no texture");
    else if (!index)
        SL_INFO("render", "texture packs: %u texture%s indexed for %s", count, count == 1 ? "" : "s",
                id[0] ? id : "packs");
    mem_delete(index);
}

uint32_t TexturePacks::list_packs(sl_texture_pack_info* out, uint32_t capacity) {
    std::lock_guard lock(mutex_);
    if (packs_.empty() && sonar::fs::global_file_system().running()) {
        char id[16] = {};
        user_files_game_id(id);
        discover_packs_locked(id, packs_);
    }
    const auto count = static_cast<uint32_t>(packs_.size());
    for (uint32_t i = 0; out && i < capacity && i < count; ++i) {
        const PackEntry& p = packs_[i];
        sl_texture_pack_info info{};
        std::snprintf(info.name, sizeof info.name, "%s", p.name.c_str());
        std::snprintf(info.path, sizeof info.path, "%s", p.path.c_str());
        info.enabled = p.enabled ? 1 : 0;
        info.external = p.external ? 1 : 0;
        info.priority = i;
        info.file_count = p.file_count;
        out[i] = info;
    }
    return count;
}

sl_result TexturePacks::add_pack(const char* raw_path) {
    if (!raw_path || !raw_path[0])
        return SL_ERROR_INVALID_ARGUMENT;
    if (!sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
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
    char path[SL_FS_PATH_SIZE];
    std::memcpy(path, sv.data(), sv.size());
    path[sv.size()] = '\0';
    if (is_vfs_root(sv)) {
        sl_file_info info{};
        if (sl_fs_stat(path, &info) != SL_OK || !info.is_directory)
            return SL_ERROR_NOT_FOUND;
    } else {
        if (fs::host_stat(path).kind != fs::HostKind::directory)
            return SL_ERROR_NOT_FOUND;
    }
    const std::string_view name = pack_base_name(sv);
    if (name.empty())
        return SL_ERROR_INVALID_ARGUMENT;
    {
        std::lock_guard lock(mutex_);
        load_stack_settings_locked();
        if (!list_has(pack_external_paths_, sv)) {
            String s;
            if (!s.assign(sv) || !pack_external_paths_.push_back(std::move(s)))
                return SL_ERROR_OUT_OF_MEMORY;
        }
        // Ensure enabled and placed at highest priority (0).
        for (size_t i = 0; i < pack_disabled_.size(); ++i)
            if (pack_disabled_[i].view() == name) {
                pack_disabled_.erase(i);
                break;
            }
        for (size_t i = 0; i < pack_order_.size(); ++i)
            if (pack_order_[i].view() == name) {
                pack_order_.erase(i);
                break;
            }
        String top;
        if (top.assign(name) && pack_order_.push_back(std::move(top))) {
            for (size_t i = pack_order_.size() - 1; i > 0; --i)
                std::swap(pack_order_[i], pack_order_[i - 1]);
        }
        save_stack_settings_locked();
        char id[16] = {};
        user_files_game_id(id);
        clear_external_mounts_locked();
        discover_packs_locked(id, packs_);
        trigger_reindex_locked();
    }
    if (const sl_setting s = sl_settings_find("sonar.video.texture_packs"); s.id && !sl_settings_get_bool(s))
        (void)sl_settings_set_bool(s, 1);
    if (on_) {
        (void)start_jobs();
        jobs_.submit(group_, &index_job, this);
    }
    return SL_OK;
}

sl_result TexturePacks::remove_pack(const char* name) {
    if (!name || !name[0])
        return SL_ERROR_INVALID_ARGUMENT;
    bool rescan = false;
    {
        std::lock_guard lock(mutex_);
        load_stack_settings_locked();
        bool removed = false;
        for (size_t i = 0; i < pack_external_paths_.size(); ++i) {
            if (pack_base_name(pack_external_paths_[i].view()) == name) {
                pack_external_paths_.erase(i);
                removed = true;
                break;
            }
        }
        if (!removed)
            return SL_ERROR_NOT_FOUND;
        for (size_t i = 0; i < pack_order_.size(); ++i)
            if (pack_order_[i].view() == name) {
                pack_order_.erase(i);
                break;
            }
        for (size_t i = 0; i < pack_disabled_.size(); ++i)
            if (pack_disabled_[i].view() == name) {
                pack_disabled_.erase(i);
                break;
            }
        save_stack_settings_locked();
        char id[16] = {};
        user_files_game_id(id);
        clear_external_mounts_locked();
        discover_packs_locked(id, packs_);
        trigger_reindex_locked();
        rescan = on_;
    }
    if (rescan) {
        (void)start_jobs();
        jobs_.submit(group_, &index_job, this);
    }
    return SL_OK;
}

sl_result TexturePacks::set_pack_enabled(const char* name, bool enabled) {
    if (!name || !name[0])
        return SL_ERROR_INVALID_ARGUMENT;
    bool rescan = false;
    {
        std::lock_guard lock(mutex_);
        if (packs_.empty() && sonar::fs::global_file_system().running()) {
            char id[16] = {};
            user_files_game_id(id);
            discover_packs_locked(id, packs_);
        }
        bool found = false;
        for (PackEntry& p : packs_) {
            if (p.name.view() == name) {
                p.enabled = enabled;
                found = true;
                break;
            }
        }
        if (!found)
            return SL_ERROR_NOT_FOUND;
        pack_disabled_.clear();
        for (const PackEntry& p : packs_) {
            if (!p.enabled) {
                String s;
                if (s.assign(p.name.view()))
                    (void)pack_disabled_.push_back(std::move(s));
            }
        }
        save_stack_settings_locked();
        trigger_reindex_locked();
        rescan = on_;
    }
    if (rescan) {
        (void)start_jobs();
        jobs_.submit(group_, &index_job, this);
    }
    return SL_OK;
}

sl_result TexturePacks::move_pack(const char* name, int32_t delta) {
    if (!name || !name[0])
        return SL_ERROR_INVALID_ARGUMENT;
    bool rescan = false;
    {
        std::lock_guard lock(mutex_);
        if (packs_.empty() && sonar::fs::global_file_system().running()) {
            char id[16] = {};
            user_files_game_id(id);
            discover_packs_locked(id, packs_);
        }
        size_t pos = packs_.size();
        for (size_t i = 0; i < packs_.size(); ++i)
            if (packs_[i].name.view() == name) {
                pos = i;
                break;
            }
        if (pos == packs_.size())
            return SL_ERROR_NOT_FOUND;
        if (delta == 0)
            return SL_OK;
        const int64_t dst_i =
            std::clamp<int64_t>(static_cast<int64_t>(pos) + delta, 0, static_cast<int64_t>(packs_.size()) - 1);
        const auto dst = static_cast<size_t>(dst_i);
        if (dst == pos)
            return SL_OK;
        PackEntry moved = std::move(packs_[pos]);
        packs_.erase(pos);
        if (!packs_.push_back(std::move(moved)))
            return SL_ERROR_OUT_OF_MEMORY;
        for (size_t i = packs_.size() - 1; i > dst; --i)
            std::swap(packs_[i], packs_[i - 1]);
        pack_order_.clear();
        for (const PackEntry& p : packs_) {
            String s;
            if (s.assign(p.name.view()))
                (void)pack_order_.push_back(std::move(s));
        }
        save_stack_settings_locked();
        trigger_reindex_locked();
        rescan = on_;
    }
    if (rescan) {
        (void)start_jobs();
        jobs_.submit(group_, &index_job, this);
    }
    return SL_OK;
}

sl_result TexturePacks::reload_packs() {
    bool rescan = false;
    {
        std::lock_guard lock(mutex_);
        char id[16] = {};
        user_files_game_id(id);
        clear_external_mounts_locked();
        discover_packs_locked(id, packs_);
        trigger_reindex_locked();
        rescan = on_;
    }
    if (rescan) {
        (void)start_jobs();
        jobs_.submit(group_, &index_job, this);
    }
    return SL_OK;
}

uint64_t TexturePacks::find(const char* const* names, uint32_t count) {
    if (!names || texture_pack_generation() == 0)
        return 0;
    std::lock_guard lock(mutex_);
    if (!index_)
        return 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!names[i])
            continue;
        if (const uint32_t* file = index_->names.find(std::string_view(names[i]))) {
            return uint64_t{index_->generation} << 32 | uint64_t{index_->files[*file].gx_format} << 24 |
                   uint64_t{*file + 1};
        }
    }
    return 0;
}

// ---- Loads ----------------------------------------------------------------------------------------------------

void TexturePacks::texture_made(uint32_t id, const Texture& texture, uint64_t serial) {
    const uint32_t generation = texture_pack_entry_generation(texture.pack);
    if (generation != loads_generation_)
        follow(generation);
    const uint32_t file = static_cast<uint32_t>(texture.pack & 0xffffff) - 1;
    const auto gx_format = static_cast<uint8_t>(texture.pack >> 24);
    found_.fetch_add(1, std::memory_order_relaxed);
    ++counts_[std::min<uint32_t>(gx_format, 15)].found;
    Load* load = loads_.find(file);
    if (!load) {
        load = loads_.try_emplace(file).value;
        if (!load) {
            sink_->texture_kept(id); // drawn as it is: memory ran out
            return;
        }
        load->gx_format = gx_format;
        bool start = false;
        {
            std::lock_guard lock(mutex_);
            if (!requests_.push_back(Request{file, generation, texture.width, texture.height})) {
                (void)loads_.erase(file);
                sink_->texture_kept(id);
                return;
            }
            start = loaders_ < max_loaders;
            loaders_ += start ? 1 : 0;
        }
        ++loading_;
        if (start)
            jobs_.submit(group_, &load_job, this);
        load = loads_.find(file); // unchanged: nothing was inserted since
    } else if (load->state == State::refused) {
        sink_->texture_kept(id);
        return;
    }
    if (!waiting_.push_back(Waiting{id, file, serial, gx_format})) {
        sink_->texture_kept(id);
        return;
    }
    ++load->users;
    load->last_used = serial;
}

void TexturePacks::drop(uint32_t id) {
    for (Vector<Waiting>* list : {&waiting_, &leveling_}) {
        for (size_t i = 0; i < list->size(); ++i) {
            if ((*list)[i].id != id)
                continue;
            if (Load* load = loads_.find((*list)[i].file))
                --load->users;
            list->erase(i);
            return;
        }
    }
}

void TexturePacks::run_loads() {
    String path;
    for (;;) {
        Request request{};
        LevelJob job;
        bool have = false, have_job = false, named = false, levels = false;
        {
            std::lock_guard lock(mutex_);
            while (!have && !stopping_ && next_request_ < requests_.size()) {
                request = requests_[next_request_++];
                have = index_ && request.generation == index_->generation && request.file < index_->files.size();
                if (have)
                    named = path.assign(index_->chars.data() + index_->files[request.file].path);
            }
            levels = levels_;
            if (!have) {
                requests_.clear();
                next_request_ = 0;
                // No load waits: a levels job released, those of packs no longer in use dropped.
                while (!have_job && !stopping_ && !level_jobs_.empty()) {
                    job = std::move(level_jobs_[0]);
                    level_jobs_.erase(0);
                    have_job = index_ && job.generation == index_->generation && job.file < index_->files.size();
                    if (have_job)
                        named = path.assign(index_->chars.data() + index_->files[job.file].path);
                }
                if (!have_job) {
                    --loaders_;
                    return;
                }
            }
        }
        Completion completion;
        completion.file = have ? request.file : job.file;
        completion.generation = have ? request.generation : job.generation;
        completion.levels_only = have_job;
        if (named && have)
            load(path.c_str(), request, levels, &completion);
        else if (named)
            make_job_levels(path.c_str(), job, &completion);
        std::lock_guard lock(mutex_);
        if (!completions_.push_back(std::move(completion)))
            SL_WARN("render", "texture packs: memory ran out: %s waits for nothing", path.c_str());
    }
}

void TexturePacks::load(const char* path, const Request& request, bool make, Completion* out) const {
    const std::string_view file(path);
    const size_t dot = file.rfind('.');
    const std::string_view stem = file.substr(0, dot), extension = file.substr(dot);
    const bool dds = ends_with_folded(extension, ".dds");
    const char* why = nullptr;
    Vector<uint8_t> bytes;
    DdsLevels levels;

    // Its own levels: a DDS file's, as its header counts them, or a PNG file's one.
    const auto read_level = [&](const char* at, bool mip, DdsLevels* into) {
        if (!read_user_file(at, bytes, &why))
            return false;
        if (dds)
            return read_dds(bytes.data(), bytes.size(), mip, into, &why);
        *into = {};
        if (!platform::decode_png(bytes.data(), bytes.size(), &into->width, &into->height, &into->bytes)) {
            why = "it is not a PNG file this build reads";
            return false;
        }
        into->format = SL_TEXTURE_RGBA8;
        into->count = into->read = 1;
        return true;
    };
    if (!read_level(path, false, &levels)) {
        SL_WARN("render", "texture packs: %s is not used: %s", path, why);
        return;
    }

    // More levels from <stem>_mip<N> files, N counting on from the levels read, until one is missing: Dolphin's
    // LoadMips, then PurgeInvalidMipsFromTextureData. A level not half the one before, or a second 1 x 1, is dropped
    // with every level after it, which are still read; a level that cannot be read refuses the replacement.
    uint32_t kept = levels.count;
    bool dropping = levels.read > levels.count;
    DdsLevels mip;
    for (uint32_t n = levels.read;; ++n) {
        char at[SL_FS_PATH_SIZE];
        const int size = std::snprintf(at, sizeof at, "%.*s_mip%u%.*s", static_cast<int>(stem.size()), stem.data(), n,
                                       static_cast<int>(extension.size()), extension.data());
        sl_file_info info{};
        if (size < 0 || static_cast<size_t>(size) >= sizeof at || sl_fs_stat(at, &info) != SL_OK)
            break;
        if (!read_level(at, true, &mip)) {
            SL_WARN("render", "texture packs: %s is not used: its level %s: %s", path, at, why);
            return;
        }
        if (dropping)
            continue;
        const uint32_t width = texture_level_side(levels.width, kept - 1);
        const uint32_t height = texture_level_side(levels.height, kept - 1);
        if (width == 1 && height == 1) {
            SL_WARN("render", "texture packs: %s has more than one 1 x 1 level: %s and those after it are dropped",
                    path, at);
            dropping = true;
            continue;
        }
        if (mip.width != std::max<uint32_t>(width / 2, 1u) || mip.height != std::max<uint32_t>(height / 2, 1u)) {
            SL_WARN("render",
                    "texture packs: %s's level %s is %" PRIu32 " x %" PRIu32 ", not %" PRIu32 " x %" PRIu32
                    ": it and those after it are dropped",
                    path, at, mip.width, mip.height, std::max<uint32_t>(width / 2, 1u),
                    std::max<uint32_t>(height / 2, 1u));
            dropping = true;
            continue;
        }
        if (mip.format != levels.format) {
            SL_WARN("render", "texture packs: %s is not used: its levels' formats differ", path);
            return;
        }
        const size_t at_byte = levels.bytes.size();
        if (!levels.bytes.resize(at_byte + mip.bytes.size())) {
            SL_WARN("render", "texture packs: %s is not used: memory ran out", path);
            return;
        }
        std::memcpy(levels.bytes.data() + at_byte, mip.bytes.data(), mip.bytes.size());
        ++kept;
    }

    // What the device takes, and Dolphin's notices of sizes.
    if (levels.width > max_side || levels.height > max_side) {
        SL_WARN("render", "texture packs: %s is not used: it is %" PRIu32 " x %" PRIu32 ", larger than %" PRIu32, path,
                levels.width, levels.height, max_side);
        return;
    }
    // Levels made for a replacement of one level (texture_levels.hpp): BC1, BC2 and BC3 become BC7, so they are made
    // only where the device samples BC7. Where it samples the file's format, the replacement is handed over at that
    // level first and its levels are made by a job after it; where it does not, they are made now.
    bool made = false, follows = false;
    if (make && kept == 1 && (levels.width > 1 || levels.height > 1) &&
        (levels.format == SL_TEXTURE_RGBA8 || levels.format == SL_TEXTURE_BC7 || sink_->can_sample(SL_TEXTURE_BC7))) {
        follows = sink_->can_sample(levels.format);
        if (!follows) {
            const uint64_t start = sl_time_now_ns();
            made = make_levels(&levels.format, levels.width, levels.height, &levels.bytes, &kept);
            if (made)
                levels_ns_.fetch_add(sl_time_now_ns() - start, std::memory_order_relaxed);
            else
                SL_WARN("render", "texture packs: %s is used without levels: memory ran out making them", path);
        }
    }
    if (!sink_->can_sample(levels.format)) {
        SL_WARN("render", "texture packs: %s is not used: the device cannot sample %s", path,
                format_name(levels.format));
        return;
    }
    if (levels.bytes.size() > cache_bytes) {
        SL_WARN("render", "texture packs: %s is not used: it is larger than the 256 MiB cache", path);
        return;
    }
    if (uint64_t{levels.width} * request.height != uint64_t{levels.height} * request.width)
        SL_WARN("render",
                "texture packs: %s is %" PRIu32 " x %" PRIu32 ", a ratio of sides other than the game's "
                "texture's, %" PRIu32 " x %" PRIu32,
                path, levels.width, levels.height, request.width, request.height);
    else if (levels.width % request.width != 0 || levels.height % request.height != 0)
        SL_WARN("render",
                "texture packs: %s is %" PRIu32 " x %" PRIu32 ", not a whole multiple of the game's "
                "texture's %" PRIu32 " x %" PRIu32,
                path, levels.width, levels.height, request.width, request.height);
    if (follows && !out->first.assign(levels.bytes.data(), levels.bytes.size()))
        SL_WARN("render", "texture packs: %s is used without levels: memory ran out making them", path);
    out->ok = true;
    out->made = made;
    out->format = levels.format;
    out->width = levels.width;
    out->height = levels.height;
    out->levels = kept;
    out->bytes = std::move(levels.bytes);
}

void TexturePacks::make_job_levels(const char* path, LevelJob& job, Completion* out) const {
    const uint64_t start = sl_time_now_ns();
    sl_texture_format format = job.format;
    uint32_t levels = 1;
    if (!make_levels(&format, job.width, job.height, &job.bytes, &levels)) {
        SL_WARN("render", "texture packs: %s is used without levels: memory ran out making them", path);
        return;
    }
    levels_ns_.fetch_add(sl_time_now_ns() - start, std::memory_order_relaxed);
    if (job.bytes.size() > cache_bytes) {
        SL_WARN("render", "texture packs: %s is used without levels: they are larger than the 256 MiB cache", path);
        return;
    }
    out->ok = true;
    out->made = true;
    out->format = format;
    out->width = job.width;
    out->height = job.height;
    out->levels = levels;
    out->bytes = std::move(job.bytes);
}

// ---- Delivery -------------------------------------------------------------------------------------------------

void TexturePacks::follow(uint32_t generation) {
    if (loads_generation_ != 0)
        log_summary();
    if (delivered_) {
        sink_->textures_unreplaced();
        delivered_ = false;
    }
    loads_.clear();
    waiting_.clear();
    leveling_.clear();
    releasing_.clear();
    taken_.clear();
    loading_ = 0;
    levels_pending_ = 0;
    cached_bytes_ = 0;
    cached_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard lock(mutex_);
        requests_.clear();
        next_request_ = 0;
        level_jobs_.clear();
        completions_.clear();
        if (generation == 0) {
            requests_.reset();
            level_jobs_.reset();
            completions_.reset();
        }
    }
    if (generation == 0) {
        loads_ = {};
        waiting_.reset();
        leveling_.reset();
        releasing_.reset();
        taken_.reset();
    }
    loads_generation_ = generation;
}

void TexturePacks::deliver_loads(RenderSink& sink, uint64_t serial) {
    const uint32_t generation = texture_pack_generation();
    if (generation != loads_generation_)
        follow(generation);

    // The finished loads, and the levels made for loads taken before.
    if (loading_ > 0 || levels_pending_ > 0) {
        {
            std::lock_guard lock(mutex_);
            taken_.swap(completions_);
        }
        for (Completion& completion : taken_) {
            Load* load = completion.generation == loads_generation_ ? loads_.find(completion.file) : nullptr;
            if (completion.levels_only) {
                if (!load || !load->levels_pending)
                    continue;
                load->levels_pending = false;
                --levels_pending_;
                if (completion.ok) {
                    mipmapped_.fetch_add(1, std::memory_order_relaxed);
                    cached_bytes_ -= load->bytes.size();
                    load->format = completion.format;
                    load->levels = completion.levels;
                    load->made = true;
                    load->bytes = std::move(completion.bytes);
                    cached_bytes_ += load->bytes.size();
                }
                continue;
            }
            if (!load || load->state != State::loading)
                continue;
            --loading_;
            Counts& counts = counts_[std::min<uint32_t>(load->gx_format, 15)];
            if (!completion.ok) {
                load->state = State::refused;
                refused_.fetch_add(1, std::memory_order_relaxed);
                ++counts.refused;
                continue;
            }
            load->state = State::ready;
            load->format = completion.format;
            load->width = completion.width;
            load->height = completion.height;
            load->levels = completion.levels;
            load->made = completion.made;
            load->bytes = std::move(completion.bytes);
            cached_bytes_ += load->bytes.size();
            loads_done_.fetch_add(1, std::memory_order_relaxed);
            ++counts.loaded;
            if (completion.made)
                mipmapped_.fetch_add(1, std::memory_order_relaxed);
            if (!completion.first.empty()) {
                LevelJob job;
                job.file = completion.file;
                job.generation = completion.generation;
                job.format = completion.format;
                job.width = completion.width;
                job.height = completion.height;
                job.bytes = std::move(completion.first);
                if (releasing_.push_back(std::move(job))) {
                    load->levels_pending = true;
                    ++levels_pending_;
                }
            }
        }
        taken_.clear();
    }

    // The textures waiting, in the order they were made: the first always, the rest within the frame's bytes.
    uint64_t sent = 0;
    size_t kept = 0;
    for (size_t i = 0; i < waiting_.size(); ++i) {
        const Waiting wait = waiting_[i];
        Load* load = loads_.find(wait.file);
        if (load && load->state == State::loading) {
            waiting_[kept++] = wait;
            continue;
        }
        if (!load || load->state == State::refused) {
            if (load)
                --load->users;
            sink.texture_kept(wait.id);
            continue;
        }
        const uint64_t bytes = load->bytes.size();
        if (sent > 0 && sent + bytes > frame_bytes) {
            waiting_[kept++] = wait;
            continue;
        }
        Texture replacement;
        replacement.width = load->width;
        replacement.height = load->height;
        replacement.format = load->format;
        replacement.mip_count = load->levels;
        sink.texture_replaced(wait.id, replacement, load->bytes.data(), load->made);
        delivered_ = true;
        sent += bytes;
        // Its levels to come: it waits for them, kept a user of the load.
        if (!load->levels_pending || !leveling_.push_back(Waiting{wait.id, wait.file, serial, wait.gx_format}))
            --load->users;
        load->last_used = serial;
        ++counts_[std::min<uint32_t>(wait.gx_format, 15)].replaced;
        replaced_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t waited = serial > wait.serial ? serial - wait.serial : 0;
        wait_frames_.fetch_add(waited, std::memory_order_relaxed);
        const auto most = static_cast<uint32_t>(std::min<uint64_t>(waited, UINT32_MAX));
        if (most > wait_most_.load(std::memory_order_relaxed))
            wait_most_.store(most, std::memory_order_relaxed);
    }
    (void)waiting_.resize(kept);

    // The textures handed a load's one level whose levels are made, in the order they were handed it, within what
    // the frame's bytes leave; those whose levels were not made keep their first.
    kept = 0;
    for (size_t i = 0; i < leveling_.size(); ++i) {
        const Waiting wait = leveling_[i];
        Load* load = loads_.find(wait.file);
        if (load && load->levels_pending) {
            leveling_[kept++] = wait;
            continue;
        }
        if (!load || !load->made) {
            if (load)
                --load->users;
            continue;
        }
        const uint64_t bytes = load->bytes.size();
        if (sent > 0 && sent + bytes > frame_bytes) {
            leveling_[kept++] = wait;
            continue;
        }
        Texture replacement;
        replacement.width = load->width;
        replacement.height = load->height;
        replacement.format = load->format;
        replacement.mip_count = load->levels;
        sink.texture_replaced(wait.id, replacement, load->bytes.data(), true);
        sent += bytes;
        --load->users;
        load->last_used = serial;
        levels_replaced_.fetch_add(1, std::memory_order_relaxed);
        levels_wait_frames_.fetch_add(serial > wait.serial ? serial - wait.serial : 0, std::memory_order_relaxed);
    }
    (void)leveling_.resize(kept);

    // The levels jobs of the loads taken at this submit, released to the workers, one started if fewer than
    // max_loaders run.
    if (!releasing_.empty()) {
        bool start = false;
        size_t released = 0;
        {
            std::lock_guard lock(mutex_);
            while (released < releasing_.size() && level_jobs_.push_back(std::move(releasing_[released])))
                ++released;
            start = released > 0 && loaders_ < max_loaders;
            loaders_ += start ? 1 : 0;
        }
        for (size_t i = released; i < releasing_.size(); ++i) {
            SL_WARN("render", "texture packs: memory ran out: a replacement is used without levels");
            if (Load* load = loads_.find(releasing_[i].file); load && load->levels_pending) {
                load->levels_pending = false;
                --levels_pending_;
            }
        }
        releasing_.clear();
        if (start)
            jobs_.submit(group_, &load_job, this);
    }

    if (cached_bytes_ > cache_bytes)
        evict();
    cached_.store(cached_bytes_, std::memory_order_relaxed);
}

void TexturePacks::evict() {
    struct Candidate {
        uint64_t last_used;
        uint32_t file;
    };
    Vector<Candidate> candidates;
    for (auto [file, load] : loads_)
        if (load.state == State::ready && load.users == 0 && !load.levels_pending &&
            !candidates.push_back(Candidate{load.last_used, file}))
            return;
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.last_used != b.last_used ? a.last_used < b.last_used : a.file < b.file;
    });
    for (const Candidate& candidate : candidates) {
        if (cached_bytes_ <= cache_bytes / 8 * 7)
            break;
        cached_bytes_ -= loads_.find(candidate.file)->bytes.size();
        (void)loads_.erase(candidate.file);
    }
}

void TexturePacks::log_summary() {
    for (uint32_t f = 0; f < 16; ++f) {
        const Counts& c = counts_[f];
        if (c.found == 0 && c.loaded == 0 && c.refused == 0 && c.replaced == 0)
            continue;
        if (f < 15)
            SL_INFO("render",
                    "texture packs, GX format %" PRIu32 ": %" PRIu32 " found, %" PRIu32 " loaded, %" PRIu32
                    " refused, %" PRIu32 " replaced",
                    f, c.found, c.loaded, c.refused, c.replaced);
        else
            SL_INFO("render",
                    "texture packs, names of no GX format: %" PRIu32 " found, %" PRIu32 " loaded, %" PRIu32
                    " refused, %" PRIu32 " replaced",
                    c.found, c.loaded, c.refused, c.replaced);
        counts_[f] = {};
    }
    const uint64_t mipmapped = mipmapped_.load(std::memory_order_relaxed);
    const uint64_t levels_ns = levels_ns_.load(std::memory_order_relaxed);
    if (mipmapped != logged_mipmapped_)
        SL_INFO("render", "texture packs: levels made for %" PRIu64 " loads in %.1f ms on their workers",
                mipmapped - logged_mipmapped_, static_cast<double>(levels_ns - logged_levels_ns_) / 1e6);
    logged_mipmapped_ = mipmapped;
    logged_levels_ns_ = levels_ns;
}

// ---- Lifetime -------------------------------------------------------------------------------------------------

void TexturePacks::shutdown() {
    if (!sink_)
        return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        index_serial_.fetch_add(1, std::memory_order_relaxed);
        requests_.clear();
        next_request_ = 0;
        level_jobs_.clear();
    }
    if (jobs_started_) {
        jobs_.stop(); // the jobs queued return at once
        jobs_started_ = false;
    }
    follow(0);
    Index* old = nullptr;
    {
        std::lock_guard lock(mutex_);
        old = index_;
        index_ = nullptr;
        loaders_ = 0;
        stopping_ = false;
        levels_ = false;
        clear_external_mounts_locked();
        packs_.clear();
        pack_order_.clear();
        pack_disabled_.clear();
        pack_external_paths_.clear();
        stack_settings_loaded_ = false;
        next_ext_mount_ = 1;
    }
    mem_delete(old);
    g_generation.store(0, std::memory_order_release);
    on_ = false;
    sink_ = nullptr;
    files_.store(0, std::memory_order_relaxed);
    for (auto* counter : {&made_, &found_, &loads_done_, &refused_, &replaced_, &wait_frames_, &levels_replaced_,
                          &levels_wait_frames_, &cached_, &mipmapped_, &levels_ns_})
        counter->store(0, std::memory_order_relaxed);
    logged_mipmapped_ = logged_levels_ns_ = 0;
    wait_most_.store(0, std::memory_order_relaxed);
}

void TexturePacks::stats(sl_render_stats& out) const {
    out.pack_files = files_.load(std::memory_order_relaxed);
    out.pack_textures_made = made_.load(std::memory_order_relaxed);
    out.pack_textures_found = found_.load(std::memory_order_relaxed);
    out.pack_loads = loads_done_.load(std::memory_order_relaxed);
    out.pack_loads_refused = refused_.load(std::memory_order_relaxed);
    out.pack_textures_replaced = replaced_.load(std::memory_order_relaxed);
    out.pack_wait_frames = wait_frames_.load(std::memory_order_relaxed);
    out.pack_wait_most = wait_most_.load(std::memory_order_relaxed);
    out.pack_cached_bytes = cached_.load(std::memory_order_relaxed);
    out.pack_mipmapped = mipmapped_.load(std::memory_order_relaxed);
    out.pack_levels_replaced = levels_replaced_.load(std::memory_order_relaxed);
    out.pack_levels_wait_frames = levels_wait_frames_.load(std::memory_order_relaxed);
}

} // namespace sonar::render
