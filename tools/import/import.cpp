// SPDX-License-Identifier: GPL-3.0-or-later
// sonar::import (sonar/import.h): reads the player's disc, lists and checks its files, runs a port's conversions,
// keeps their outputs in a cache keyed by what made them, and writes the package fs mounts
// (src/core/fs/package_format.hpp), copying the bytes it takes as they are straight from the disc.
//
// A converted entry's cache file is the XXH3-64 of the bytes after it, then: a u32, the number of entries its convert
// derived (sl_import_write_entry), and for each a u32, its path's size, the path, a u64, its size, and a u64, its
// hash; a u64, the entry's hash; and the entry's bytes, to the file's end. Each derived entry has a file of its own,
// the convert's file's name, '.' and its index in decimal: its hash, then its bytes. Numbers are little-endian.
//
// A key holds the importer program's identity, the SHA-1 of its executable file: a convert's code is the program's,
// and a change to it that writes otherwise, with no recipe's version bumped, must not reuse what the old code wrote.
// A finished import removes the cache files no add of its own used, so the cache holds one import's outputs.
#include <sonar/import.h>

#include "fs/host_io.hpp"
#include "fs/package_format.hpp"

#include <sonar/endian.h>
#include <sonar/hash.h>
#include <sonar/base/config.h>
#include <sonar/base/sha1.h>
#include <sonar/fmt/disc/disc.h>

#if defined(SL_PLATFORM_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(SL_PLATFORM_MACOS)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = sonar::fs;
namespace package = sonar::fs::package;

constexpr size_t max_recipe = 63;
constexpr size_t cache_hash_size = 8;
// The cache files' layout, in every key, so a build that lays them out otherwise reuses none of an earlier one's: the
// second, whose convert's file lists its derived entries.
constexpr uint8_t cache_format = 2;
constexpr size_t sha1_hex_size = 2 * SL_SHA1_SIZE;
constexpr int system_area_count = SL_DISC_FST + 1;
constexpr uint32_t no_file = UINT32_MAX;
// What a copy's provenance names it, as if a convert had written its input.
constexpr const char* copy_recipe = "copy";
constexpr uint32_t copy_recipe_version = 1;
// The bytes a copy or a check reads at a time.
constexpr size_t read_chunk = size_t{1} << 20;

// The running program's executable file, or "" where the host does not say.
std::string program_path() {
#if defined(SL_PLATFORM_LINUX)
    return "/proc/self/exe";
#elif defined(SL_PLATFORM_WINDOWS)
    std::vector<wchar_t> wide(MAX_PATH);
    for (;;) {
        const DWORD size = GetModuleFileNameW(nullptr, wide.data(), static_cast<DWORD>(wide.size()));
        if (size == 0)
            return {};
        if (size < wide.size())
            break;
        wide.resize(2 * wide.size());
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, wide.data(), -1, nullptr, 0, nullptr, nullptr);
    if (size <= 0)
        return {};
    std::string path(static_cast<size_t>(size), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, wide.data(), -1, path.data(), size, nullptr, nullptr) <= 0)
        return {};
    path.resize(static_cast<size_t>(size) - 1);
    return path;
#elif defined(SL_PLATFORM_MACOS)
    uint32_t size = 0;
    (void)_NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (size == 0 || _NSGetExecutablePath(path.data(), &size) != 0)
        return {};
    path.resize(std::strlen(path.c_str()));
    return path;
#else
    return {};
#endif
}

// The SHA-1 of the running program's executable file: false where it cannot be read.
bool program_identity(unsigned char out[SL_SHA1_SIZE]) {
    const std::string path = program_path();
    fs::HostFile file;
    if (path.empty() || file.open_read(path.c_str()) != SL_OK)
        return false;
    std::vector<uint8_t> buffer(read_chunk);
    sl_sha1_state state;
    sl_sha1_reset(&state);
    for (uint64_t at = 0;;) {
        size_t read = 0;
        if (file.read_at(at, buffer.data(), buffer.size(), &read) != SL_OK)
            return false;
        if (read == 0)
            break;
        sl_sha1_update(&state, buffer.data(), read);
        at += read;
    }
    sl_sha1_digest(&state, out);
    return true;
}

// Whether a name in the cache directory is a cache file's: a key's 40 hex digits, then for a derived entry's '.' and
// its index.
bool cache_file_name(const std::string& name) {
    constexpr size_t key_size = 2 * SL_SHA1_SIZE;
    if (name.size() < key_size || (name.size() > key_size && (name[key_size] != '.' || name.size() == key_size + 1)))
        return false;
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool digit = c >= '0' && c <= '9';
        if (i < key_size ? !(digit || (c >= 'a' && c <= 'f')) : i > key_size && !digit)
            return false;
    }
    return true;
}

bool valid_recipe(const char* recipe) {
    if (!recipe)
        return false;
    size_t size = 0;
    for (; recipe[size] != '\0'; ++size) {
        const char c = recipe[size];
        if (size == max_recipe ||
            !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
            return false;
    }
    return size > 0;
}

bool has_control(const std::string& text) {
    return std::any_of(text.begin(), text.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; });
}

std::string folded(const std::string& text) {
    std::string out = text;
    for (char& c : out)
        c = fs::fold_ascii(c);
    return out;
}

bool is_system_path(const std::string& path) {
    sl_disc_system area;
    return sl_disc_system_from_path(path.c_str(), &area) == SL_DISC_OK;
}

// The directory a host path is in: "." when it has none.
std::string parent_of(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    if (at == std::string::npos)
        return ".";
    return path.substr(0, at == 0 ? 1 : at);
}

void append_le(std::string& out, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

std::string entry_line(const std::string& path, const char* recipe, uint32_t version) {
    return "entry\t" + path + "\t" + recipe + "\t" + std::to_string(version) + "\n";
}

std::string input_line(const std::string& found, uint64_t offset, uint64_t size, const std::string& sha1_hex) {
    return "input\t" + found + "\t" + std::to_string(offset) + "\t" + std::to_string(size) + "\t" + sha1_hex + "\n";
}

int read_host(void* user, uint64_t offset, void* buffer, size_t size) {
    size_t read = 0;
    return static_cast<const fs::HostFile*>(user)->read_at(offset, buffer, size, &read) == SL_OK && read == size;
}

struct MemorySource {
    const uint8_t* data;
    size_t size;
};

int read_memory(void* user, uint64_t offset, void* buffer, size_t size) {
    const auto* memory = static_cast<const MemorySource*>(user);
    if (offset > memory->size || size > memory->size - offset)
        return 0;
    std::memcpy(buffer, memory->data + offset, size);
    return 1;
}

// The names in a host directory. Running out of memory throws, once the listing has ended.
struct NameList {
    std::vector<std::string> names;
    bool out_of_memory = false;

    sl_result read(const std::string& directory) {
        const sl_result result = fs::host_list(directory.c_str(), &visit, this);
        if (out_of_memory)
            throw std::bad_alloc();
        return result;
    }

    // The name equal to `name` under ASCII folding, the byte-wise smallest when several are, as fs's
    // case-insensitive mounts choose; NULL when none is.
    const std::string* fold_match(const std::string& name) const {
        const std::string want = folded(name);
        const std::string* best = nullptr;
        for (const std::string& candidate : names) {
            if (folded(candidate) == want && (!best || candidate < *best))
                best = &candidate;
        }
        return best;
    }

  private:
    static bool visit(void* user, const char* name, bool) {
        auto& self = *static_cast<NameList*>(user);
        try {
            self.names.emplace_back(name);
        } catch (const std::bad_alloc&) {
            self.out_of_memory = true;
            return false;
        }
        return true;
    }
};

// Folded entry paths and their directories: a new path may equal neither, nor lie under a path.
struct PathClaims {
    std::set<std::string> paths;
    std::set<std::string> directories;

    bool refuses(const std::string& folded_path) const {
        if (paths.count(folded_path) || directories.count(folded_path))
            return true;
        for (size_t at = folded_path.find('/'); at != std::string::npos; at = folded_path.find('/', at + 1)) {
            if (paths.count(folded_path.substr(0, at)))
                return true;
        }
        return false;
    }

    void claim(const std::string& folded_path) {
        paths.insert(folded_path);
        for (size_t at = folded_path.find('/'); at != std::string::npos; at = folded_path.find('/', at + 1))
            directories.insert(folded_path.substr(0, at));
    }
};

// A file of the source, as the listing holds it.
struct SourceFile {
    std::string path; // as the source spells it
    uint64_t size;
    uint64_t image_offset; // an image's file: where its bytes start in the image
    std::string host;      // a directory's file: its host path
    int system;            // the system area it is, or -1 for a file of the disc's
    uint32_t entry;        // an image's file of the disc's: its index in the table
};

// Adds the files under a host directory to `files` as `prefix` and their names, but for those a system area's path
// hides: a source directory's files/.
sl_result list_directory(const std::string& host, const std::string& prefix, std::vector<SourceFile>& files) {
    NameList list;
    sl_result result = list.read(host);
    for (size_t i = 0; i < list.names.size() && result == SL_OK; ++i) {
        const std::string host_path = host + "/" + list.names[i];
        const std::string path = prefix + list.names[i];
        const fs::HostEntry found = fs::host_stat(host_path.c_str());
        if (found.kind == fs::HostKind::directory)
            result = list_directory(host_path, path + "/", files);
        else if (found.kind == fs::HostKind::file && !is_system_path(path))
            files.push_back(SourceFile{path, found.size, 0, host_path, -1, 0});
    }
    return result;
}

// One input of a converted entry, as its add found and read it.
struct Input {
    uint32_t file; // in the listing
    uint64_t offset;
    std::vector<uint8_t> bytes;
};

// What finish needs of an added entry.
struct Added {
    std::string path;
    uint64_t size;
    uint64_t hash;          // a copy's, once finish has read its bytes
    std::string provenance; // its "entry" and "input" lines; finish writes a copy's input SHA-1 into its last
    std::string cache_file; // a converted or derived entry's
    uint32_t copy_file;     // a copy's file in the listing; no_file for a converted or derived entry
    uint64_t copy_offset;   // where a copy starts in that file
    uint64_t cache_offset;  // where a converted or derived entry's bytes start in its cache file
    uint64_t cache_hash;    // its cache file's hash, of the bytes after it
};

// A path sl_import_leave recorded.
struct Left {
    std::string path;
    sl_import_left kind;
    std::string reason;
};

// An entry a convert wrote beside its own, by sl_import_write_entry.
struct Derived {
    std::string path; // as the package holds it
    uint64_t hash;    // the bytes' XXH3-64
    std::vector<uint8_t> bytes;
};

} // namespace

struct sl_import_output {
    std::vector<uint8_t> bytes;
    sl_result failure = SL_OK;
    // What sl_import_write_entry checks a path against: the import's entries, and the paths of the entry being
    // converted and of those its convert derived.
    const sl_import* import = nullptr;
    PathClaims claims;
    std::vector<Derived> derived;
    std::map<std::string, size_t> derived_at; // each derived entry's folded path: its index in derived
};

struct sl_import {
    std::string output;
    std::string cache;
    std::string importer;
    uint32_t importer_version = 0;
    // The program's identity, in every key (program_identity). Where it is unknown nothing is reused: a cache file
    // from another build of the importer could not be told apart.
    std::array<unsigned char, SL_SHA1_SIZE> program{};
    bool program_known = false;
    std::set<std::string> cache_used; // the names of the cache files this import's adds read or wrote

    // An image, or a directory in sl-disc's layout.
    fs::HostFile image;
    sl_disc* disc = nullptr;
    std::string root;
    std::string id;
    uint8_t disc_number = 0;
    uint8_t revision = 0;

    // Every file of the source, in the byte order of their paths.
    std::vector<SourceFile> listing;
    std::array<uint32_t, system_area_count> system_files; // each area's file in the listing, or no_file
    std::vector<uint32_t> table_files;                    // an image's: each table entry's file, or no_file

    std::vector<Added> entries;
    std::vector<Left> left;                   // the paths left out, which claims holds too
    PathClaims claims;                        // the entries' paths and their directories, folded
    std::map<std::string, size_t> derived_at; // each derived entry's folded path: its index in entries
    sl_result failure = SL_OK;
    uint32_t converted = 0;
    uint32_t reused = 0;

    ~sl_import() { sl_disc_close(disc); }

    sl_result open_source(const char* source);
    sl_result locate(const char* path, uint32_t& file) const;
    sl_result read_file(const SourceFile& file, fs::HostFile& host, uint64_t offset, void* buffer, size_t size) const;
    sl_result verify(const sl_import_check* checks, uint32_t count, sl_import_check_result* results) const;
    sl_result add(const sl_import_entry& entry);
    sl_result add_copy(const char* path, const sl_import_input& input);
    sl_result leave(const char* path, sl_import_left kind, const char* reason);
    sl_result finish(sl_import_stats* stats);
    void prune_cache() const;
    sl_result parse_path(const char* text, std::string& path, std::string& folded_path) const;
    bool holds_derived(const std::string& path, const std::string& folded_path, uint64_t size, uint64_t hash) const;

  private:
    sl_result entry_path(const char* text, std::string& path, std::string& folded_path) const;
    sl_result open_image(const char* source);
    sl_result open_directory(const char* source);
    sl_result locate_in_directory(const char* path, uint32_t& file) const;
    sl_result find_input(const sl_import_input& input, uint32_t& file, uint64_t& size) const;
    bool read_cached(const sl_import_entry& entry, const std::string& input_lines, Added& added,
                     std::vector<Added>& derived) const;
    sl_result store_converted(const sl_import_entry& entry, const std::string& input_lines,
                              sl_import_output& convert_output, Added& added, std::vector<Added>& derived) const;
    sl_result read_cache_file(const Added& added, sonar::ByteBuffer& cached) const;
    sl_result write_cached(const fs::HostFile& out, uint64_t at, const Added& added) const;
    sl_result write_copy(const fs::HostFile& out, uint64_t at, Added& added, char* sha1_hex,
                         std::vector<uint8_t>& chunk) const;
    sl_result write_package(const std::string& temporary, uint64_t& size);
};

sl_result sl_import::open_source(const char* source) {
    const fs::HostKind kind = fs::host_stat(source).kind;
    if (kind == fs::HostKind::missing)
        return SL_ERROR_NOT_FOUND;
    system_files.fill(no_file);
    sl_result result = kind == fs::HostKind::file ? open_image(source) : open_directory(source);
    if (result != SL_OK)
        return result;
    // The listing's order, and where locate finds each file in it.
    std::sort(listing.begin(), listing.end(), [](const SourceFile& a, const SourceFile& b) {
        return a.path != b.path ? a.path < b.path : a.entry < b.entry;
    });
    for (uint32_t i = 0; i < listing.size(); ++i) {
        if (listing[i].system >= 0)
            system_files[static_cast<size_t>(listing[i].system)] = i;
        else if (disc)
            table_files[listing[i].entry] = i;
    }
    return SL_OK;
}

sl_result sl_import::open_image(const char* source) {
    uint64_t size = 0;
    if (image.open_read(source) != SL_OK || image.size(&size) != SL_OK)
        return SL_ERROR_IO;
    const sl_disc_source disc_source{.read = read_host, .user = &image, .size = size};
    if (sl_disc_open(&disc_source, &disc) != SL_DISC_OK)
        return SL_ERROR_IO;
    const sl_disc_info* info = sl_disc_get_info(disc);
    id = info->id;
    disc_number = info->disc_number;
    revision = info->revision;

    // The five system areas, and the table's files but for those a system area's path hides.
    for (int area = 0; area < system_area_count; ++area) {
        sl_disc_range range;
        if (sl_disc_get_system(disc, static_cast<sl_disc_system>(area), &range) != SL_DISC_OK)
            return SL_ERROR_IO;
        listing.push_back(SourceFile{std::string("sys/") + sl_disc_system_name(static_cast<sl_disc_system>(area)),
                                     range.size,
                                     range.offset,
                                     {},
                                     area,
                                     0});
    }
    table_files.assign(info->entry_count, no_file);
    for (uint32_t index = 1; index < info->entry_count; ++index) {
        sl_disc_entry entry;
        if (sl_disc_entry_get(disc, index, &entry) != SL_DISC_OK)
            return SL_ERROR_IO;
        if (entry.is_directory)
            continue;
        size_t length = 0;
        (void)sl_disc_entry_path(disc, index, nullptr, 0, &length);
        std::string path(length + 1, '\0');
        if (sl_disc_entry_path(disc, index, path.data(), path.size(), nullptr) != SL_DISC_OK)
            return SL_ERROR_IO;
        path.resize(length);
        if (!is_system_path(path))
            listing.push_back(SourceFile{std::move(path), entry.size, entry.offset, {}, -1, index});
    }
    return SL_OK;
}

sl_result sl_import::open_directory(const char* source) {
    root = source;
    sonar::ByteBuffer boot;
    if (fs::host_read_file((root + "/sys/boot.bin").c_str(), boot) != SL_OK)
        return SL_ERROR_IO;
    MemorySource memory{boot.data(), boot.size()};
    const sl_disc_source boot_source{.read = read_memory, .user = &memory, .size = boot.size()};
    sl_disc_format format = SL_DISC_FORMAT_UNKNOWN;
    if (sl_disc_identify(&boot_source, &format) != SL_DISC_OK || format != SL_DISC_FORMAT_GCM)
        return SL_ERROR_IO;
    const char* boot_id = reinterpret_cast<const char*>(boot.data());
    id.assign(boot_id, strnlen(boot_id, 6));
    disc_number = boot.data()[6];
    revision = boot.data()[7];

    // The system areas sys/ holds, and the files under files/ but for those a system area's path hides.
    for (int area = 0; area < system_area_count; ++area) {
        const std::string name = sl_disc_system_name(static_cast<sl_disc_system>(area));
        const std::string host = root + "/sys/" + name;
        const fs::HostEntry found = fs::host_stat(host.c_str());
        if (found.kind == fs::HostKind::file)
            listing.push_back(SourceFile{"sys/" + name, found.size, 0, host, area, 0});
    }
    const std::string files = root + "/files";
    if (fs::host_stat(files.c_str()).kind != fs::HostKind::directory)
        return SL_OK;
    return list_directory(files, "", listing);
}

// The file in the listing that a path names: a system area, as sl_disc_locate finds one, or a file of the disc's.
sl_result sl_import::locate(const char* path, uint32_t& file) const {
    sl_disc_system area;
    if (sl_disc_system_from_path(path, &area) == SL_DISC_OK) {
        file = system_files[static_cast<size_t>(area)];
    } else if (disc) {
        uint32_t index = 0;
        if (sl_disc_find(disc, path, &index) != SL_DISC_OK)
            return SL_ERROR_NOT_FOUND;
        file = table_files[index]; // no_file for a directory
    } else {
        return locate_in_directory(path, file);
    }
    return file == no_file ? SL_ERROR_NOT_FOUND : SL_OK;
}

// A directory's file: each name found under files/ as fs's case-insensitive mounts find one.
sl_result sl_import::locate_in_directory(const char* path, uint32_t& file) const {
    // The path's names, "." and ".." resolved as the disc's own lookup resolves them.
    std::vector<std::string> parts;
    for (const char* p = path; *p != '\0';) {
        const char* end = p;
        while (*end != '\0' && *end != '/')
            ++end;
        const std::string part(p, end);
        if (part == "..") {
            if (!parts.empty())
                parts.pop_back();
        } else if (!part.empty() && part != ".") {
            parts.push_back(part);
        }
        p = *end == '/' ? end + 1 : end;
    }
    if (parts.empty())
        return SL_ERROR_NOT_FOUND; // the root is not a file

    std::string exact;
    for (const std::string& part : parts)
        exact += (exact.empty() ? "" : "/") + part;
    const auto exact_at = std::lower_bound(listing.begin(), listing.end(), exact,
                                           [](const SourceFile& a, const std::string& b) { return a.path < b; });
    if (exact_at != listing.end() && exact_at->path == exact && exact_at->system < 0) {
        file = static_cast<uint32_t>(exact_at - listing.begin());
        return SL_OK;
    }

    std::string host = root + "/files";
    std::string found;
    for (size_t i = 0; i < parts.size(); ++i) {
        const fs::HostKind want = i + 1 == parts.size() ? fs::HostKind::file : fs::HostKind::directory;
        NameList list;
        const std::string* match = list.read(host) == SL_OK ? list.fold_match(parts[i]) : nullptr;
        if (!match || fs::host_stat((host + "/" + *match).c_str()).kind != want)
            return SL_ERROR_NOT_FOUND;
        host += "/" + *match;
        found += (found.empty() ? "" : "/") + *match;
    }
    const auto at = std::lower_bound(listing.begin(), listing.end(), found,
                                     [](const SourceFile& a, const std::string& b) { return a.path < b; });
    if (at == listing.end() || at->path != found || at->system >= 0)
        return SL_ERROR_NOT_FOUND;
    file = static_cast<uint32_t>(at - listing.begin());
    return SL_OK;
}

// Reads exactly `size` bytes at `offset` in a listed file; `host` keeps a directory's file open between calls.
sl_result sl_import::read_file(const SourceFile& file, fs::HostFile& host, uint64_t offset, void* buffer,
                               size_t size) const {
    if (size == 0)
        return SL_OK;
    if (disc)
        return sl_disc_read(disc, file.image_offset + offset, buffer, size) == SL_DISC_OK ? SL_OK : SL_ERROR_IO;
    size_t read = 0;
    if ((!host.is_open() && host.open_read(file.host.c_str()) != SL_OK) ||
        host.read_at(offset, buffer, size, &read) != SL_OK || read != size)
        return SL_ERROR_IO;
    return SL_OK;
}

sl_result sl_import::verify(const sl_import_check* checks, uint32_t count, sl_import_check_result* results) const {
    std::vector<std::array<unsigned char, SL_SHA1_SIZE>> wanted(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (!checks[i].path || !checks[i].sha1 || !sl_sha1_parse(checks[i].sha1, wanted[i].data()))
            return SL_ERROR_INVALID_ARGUMENT;
    }
    // A failure's rank in what the call returns.
    const auto rank = [](sl_result result) {
        return result == SL_ERROR_IO ? 3 : result == SL_ERROR_NOT_FOUND ? 2 : result != SL_OK ? 1 : 0;
    };
    std::vector<uint8_t> chunk;
    sl_result worst = SL_OK;
    for (uint32_t i = 0; i < count; ++i) {
        sl_import_check_result found{};
        uint32_t file = 0;
        found.result = locate(checks[i].path, file);
        if (found.result == SL_OK) {
            const SourceFile& source = listing[file];
            if (chunk.empty())
                chunk.resize(read_chunk);
            sl_sha1_state state;
            sl_sha1_reset(&state);
            fs::HostFile host;
            for (uint64_t done = 0; done < source.size && found.result == SL_OK;) {
                const size_t size = static_cast<size_t>(std::min<uint64_t>(chunk.size(), source.size - done));
                found.result = read_file(source, host, done, chunk.data(), size);
                if (found.result == SL_OK)
                    sl_sha1_update(&state, chunk.data(), size);
                done += size;
            }
            if (found.result == SL_OK) {
                unsigned char digest[SL_SHA1_SIZE];
                sl_sha1_digest(&state, digest);
                sl_sha1_hex(digest, found.sha1);
                if (std::memcmp(digest, wanted[i].data(), SL_SHA1_SIZE) != 0)
                    found.result = SL_ERROR_VERSION_MISMATCH;
            }
        }
        if (results)
            results[i] = found;
        if (rank(found.result) > rank(worst))
            worst = found.result;
    }
    return worst;
}

// Finds an input's file and checks its range, whose size goes to `size`.
sl_result sl_import::find_input(const sl_import_input& input, uint32_t& file, uint64_t& size) const {
    if (!input.path)
        return SL_ERROR_INVALID_ARGUMENT;
    const sl_result result = locate(input.path, file);
    if (result != SL_OK)
        return result;
    const SourceFile& found = listing[file];
    if (has_control(found.path)) // the provenance's lines could not hold it
        return SL_ERROR_INVALID_ARGUMENT;
    if (input.offset > found.size || input.size > found.size - input.offset)
        return SL_ERROR_INVALID_ARGUMENT;
    size = input.size ? input.size : found.size - input.offset;
    return SL_OK;
}

// An entry's path as the package holds it, and that folded: refused when fs would refuse it or when it has a byte below
// 0x20.
sl_result sl_import::parse_path(const char* text, std::string& path, std::string& folded_path) const {
    if (!text)
        return SL_ERROR_INVALID_ARGUMENT;
    const std::string virtual_path = std::string("package:") + text;
    fs::VirtualPath parsed;
    if (fs::parse_virtual_path(virtual_path.c_str(), parsed) != SL_OK || parsed.rel_size == 0)
        return SL_ERROR_INVALID_ARGUMENT;
    path.assign(parsed.rel, parsed.rel_size);
    folded_path = folded(path);
    return has_control(path) ? SL_ERROR_INVALID_ARGUMENT : SL_OK;
}

// An entry's path, as parse_path gives it, refused too when it would be both a file and a directory with an entry's.
sl_result sl_import::entry_path(const char* text, std::string& path, std::string& folded_path) const {
    const sl_result result = parse_path(text, path, folded_path);
    if (result != SL_OK)
        return result;
    return claims.refuses(folded_path) ? SL_ERROR_INVALID_ARGUMENT : SL_OK;
}

// Whether an earlier add derived an entry at path, spelled so, of size bytes whose XXH3-64 is hash.
bool sl_import::holds_derived(const std::string& path, const std::string& folded_path, uint64_t size,
                              uint64_t hash) const {
    const auto at = derived_at.find(folded_path);
    if (at == derived_at.end())
        return false;
    const Added& earlier = entries[at->second];
    return earlier.path == path && earlier.size == size && earlier.hash == hash;
}

// Reads a converted or derived entry's cache file, checked against its add: SL_ERROR_IO when it changed.
sl_result sl_import::read_cache_file(const Added& added, sonar::ByteBuffer& cached) const {
    const sl_result result = fs::host_read_file(added.cache_file.c_str(), cached);
    if (result != SL_OK)
        return result;
    if (cached.size() != added.cache_offset + added.size || sl_load_le64(cached.data()) != added.cache_hash ||
        sl_hash_xxh3(cached.data() + cache_hash_size, cached.size() - cache_hash_size, 0) != added.cache_hash)
        return SL_ERROR_IO;
    return SL_OK;
}

// An earlier run's cache files for an entry: its own, into `added`, and each of its derived entries', into `derived`.
// False when one is missing, damaged or laid out otherwise, and the convert must run again.
bool sl_import::read_cached(const sl_import_entry& entry, const std::string& input_lines, Added& added,
                            std::vector<Added>& derived) const {
    sonar::ByteBuffer cached;
    if (fs::host_read_file(added.cache_file.c_str(), cached) != SL_OK || cached.size() < cache_hash_size ||
        sl_load_le64(cached.data()) !=
            sl_hash_xxh3(cached.data() + cache_hash_size, cached.size() - cache_hash_size, 0))
        return false;
    size_t at = cache_hash_size;
    const auto take = [&](size_t bytes) -> const uint8_t* {
        if (cached.size() - at < bytes)
            return nullptr;
        at += bytes;
        return cached.data() + at - bytes;
    };
    const uint8_t* count = take(4);
    if (!count)
        return false;
    for (uint32_t i = 0, n = sl_load_le32(count); i < n; ++i) {
        const uint8_t* path_size = take(4);
        const uint8_t* path = path_size ? take(sl_load_le32(path_size)) : nullptr;
        const uint8_t* fields = path ? take(16) : nullptr;
        if (!fields)
            return false;
        const std::string text(reinterpret_cast<const char*>(path), sl_load_le32(path_size));
        const uint64_t hash = sl_load_le64(fields + 8);
        Added one{text,
                  sl_load_le64(fields),
                  hash,
                  entry_line(text, entry.recipe, entry.recipe_version) + input_lines,
                  added.cache_file + "." + std::to_string(i),
                  no_file,
                  0,
                  cache_hash_size,
                  hash};
        sonar::ByteBuffer bytes;
        if (read_cache_file(one, bytes) != SL_OK)
            return false;
        derived.push_back(std::move(one));
    }
    const uint8_t* hash = take(8);
    if (!hash)
        return false;
    added.hash = sl_load_le64(hash);
    added.size = cached.size() - at;
    added.cache_offset = at;
    added.cache_hash = sl_load_le64(cached.data());
    return true;
}

// Stores a convert's output in the cache: each derived entry's file, then the entry's own, which lists them, so a
// good file of the entry's was written after its derived entries' files.
sl_result sl_import::store_converted(const sl_import_entry& entry, const std::string& input_lines,
                                     sl_import_output& convert_output, Added& added,
                                     std::vector<Added>& derived) const {
    std::vector<uint8_t> file;
    for (size_t i = 0; i < convert_output.derived.size(); ++i) {
        Derived& made = convert_output.derived[i];
        const uint64_t hash = made.hash;
        Added one{made.path,
                  made.bytes.size(),
                  hash,
                  entry_line(made.path, entry.recipe, entry.recipe_version) + input_lines,
                  added.cache_file + "." + std::to_string(i),
                  no_file,
                  0,
                  cache_hash_size,
                  hash};
        file.assign(cache_hash_size, 0);
        sl_store_le64(file.data(), hash);
        file.insert(file.end(), made.bytes.begin(), made.bytes.end());
        made.bytes.clear();
        made.bytes.shrink_to_fit();
        const sl_result result = fs::host_write_atomic(one.cache_file.c_str(), file.data(), file.size());
        if (result != SL_OK)
            return result;
        derived.push_back(std::move(one));
    }

    std::string table;
    append_le(table, derived.size(), 4);
    for (const Added& one : derived) {
        append_le(table, one.path.size(), 4);
        table += one.path;
        append_le(table, one.size, 8);
        append_le(table, one.hash, 8);
    }
    added.size = convert_output.bytes.size();
    added.hash = sl_hash_xxh3(convert_output.bytes.data(), convert_output.bytes.size(), 0);
    append_le(table, added.hash, 8);
    file.assign(cache_hash_size, 0);
    file.insert(file.end(), table.begin(), table.end());
    added.cache_offset = file.size();
    file.insert(file.end(), convert_output.bytes.begin(), convert_output.bytes.end());
    convert_output.bytes.clear();
    convert_output.bytes.shrink_to_fit();
    added.cache_hash = sl_hash_xxh3(file.data() + cache_hash_size, file.size() - cache_hash_size, 0);
    sl_store_le64(file.data(), added.cache_hash);
    return fs::host_write_atomic(added.cache_file.c_str(), file.data(), file.size());
}

sl_result sl_import::add(const sl_import_entry& entry) {
    // 1. The path and the conversion.
    std::string path;
    std::string folded_path;
    sl_result result = entry_path(entry.path, path, folded_path);
    if (result != SL_OK)
        return result;
    if (!entry.convert || !valid_recipe(entry.recipe) || (entry.input_count && !entry.inputs))
        return SL_ERROR_INVALID_ARGUMENT;

    // 2. The inputs.
    std::vector<Input> inputs(entry.input_count);
    for (uint32_t i = 0; i < entry.input_count; ++i) {
        uint64_t size = 0;
        result = find_input(entry.inputs[i], inputs[i].file, size);
        if (result != SL_OK)
            return result;
        if (size > SIZE_MAX)
            return SL_ERROR_OUT_OF_MEMORY;
        inputs[i].offset = entry.inputs[i].offset;
        inputs[i].bytes.resize(static_cast<size_t>(size));
        fs::HostFile host;
        result =
            read_file(listing[inputs[i].file], host, inputs[i].offset, inputs[i].bytes.data(), inputs[i].bytes.size());
        if (result != SL_OK)
            return result;
    }

    // 3. The key: what the conversion's output depends on.
    std::string head = importer;
    head.push_back('\0');
    append_le(head, importer_version, 4);
    head.push_back(static_cast<char>(cache_format));
    head.append(reinterpret_cast<const char*>(program.data()), program.size());
    head.push_back(static_cast<char>(package::abi_pointer_size));
    head.push_back(static_cast<char>(package::abi_long_size));
    head.push_back(static_cast<char>(package::abi_byte_order));
    head += entry.recipe;
    head.push_back('\0');
    append_le(head, entry.recipe_version, 4);
    append_le(head, entry.input_count, 4);
    sl_sha1_state key_state;
    sl_sha1_reset(&key_state);
    sl_sha1_update(&key_state, head.data(), head.size());
    for (const Input& input : inputs) {
        std::string size;
        append_le(size, input.bytes.size(), 8);
        sl_sha1_update(&key_state, size.data(), size.size());
        if (!input.bytes.empty()) // an empty input's data() may be NULL, which base's update copies from
            sl_sha1_update(&key_state, input.bytes.data(), input.bytes.size());
    }
    unsigned char key[SL_SHA1_SIZE];
    char key_hex[sha1_hex_size + 1];
    sl_sha1_digest(&key_state, key);
    sl_sha1_hex(key, key_hex);

    std::string input_lines;
    for (const Input& input : inputs) {
        unsigned char digest[SL_SHA1_SIZE];
        char hex[sha1_hex_size + 1];
        sl_sha1(input.bytes.data(), input.bytes.size(), digest);
        sl_sha1_hex(digest, hex);
        input_lines += input_line(listing[input.file].path, input.offset, input.bytes.size(), hex);
    }
    Added added{path, 0, 0, {}, cache + "/" + key_hex, no_file, 0, 0, 0};
    added.provenance = entry_line(path, entry.recipe, entry.recipe_version) + input_lines;

    // 4. Good cache files are reused; otherwise the convert runs and its outputs are stored.
    std::vector<Added> derived;
    if (program_known && read_cached(entry, input_lines, added, derived)) {
        ++reused;
    } else {
        derived.clear();
        std::vector<const void*> pointers(inputs.size());
        std::vector<size_t> sizes(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            pointers[i] = inputs[i].bytes.data();
            sizes[i] = inputs[i].bytes.size();
        }
        // 5. A failed convert, or one that went on after a write failed, fails the add.
        sl_import_output converted_output;
        converted_output.import = this;
        converted_output.claims.claim(folded_path);
        result = entry.convert(entry.user, pointers.data(), sizes.data(), &converted_output);
        if (result == SL_OK)
            result = converted_output.failure;
        if (result != SL_OK)
            return result;
        inputs.clear();
        result = store_converted(entry, input_lines, converted_output, added, derived);
        if (result != SL_OK)
            return result;
        ++converted;
    }
    cache_used.insert(key_hex);
    for (size_t i = 0; i < derived.size(); ++i)
        cache_used.insert(std::string(key_hex) + "." + std::to_string(i));

    // 6. The derived entries' paths, checked again for a reused file's: an earlier entry of this run may hold one. One
    // an earlier add derived, with the same bytes, is that entry, kept once.
    PathClaims pending;
    pending.claim(folded_path);
    std::vector<std::string> derived_folded(derived.size());
    std::vector<bool> shared(derived.size());
    for (size_t i = 0; i < derived.size(); ++i) {
        std::string derived_path;
        result = parse_path(derived[i].path.c_str(), derived_path, derived_folded[i]);
        if (result != SL_OK)
            return result;
        if (pending.refuses(derived_folded[i]))
            return SL_ERROR_INVALID_ARGUMENT;
        if (claims.refuses(derived_folded[i])) {
            if (!holds_derived(derived_path, derived_folded[i], derived[i].size, derived[i].hash))
                return SL_ERROR_INVALID_ARGUMENT;
            shared[i] = true;
        }
        pending.claim(derived_folded[i]);
    }

    claims.claim(folded_path);
    entries.push_back(std::move(added));
    for (size_t i = 0; i < derived.size(); ++i) {
        if (shared[i])
            continue;
        claims.claim(derived_folded[i]);
        derived_at.emplace(derived_folded[i], entries.size());
        entries.push_back(std::move(derived[i]));
    }
    return SL_OK;
}

sl_result sl_import::add_copy(const char* text, const sl_import_input& input) {
    std::string path;
    std::string folded_path;
    sl_result result = entry_path(text, path, folded_path);
    uint32_t file = 0;
    uint64_t size = 0;
    if (result == SL_OK)
        result = find_input(input, file, size);
    if (result != SL_OK)
        return result;
    // The input's SHA-1 is written once finish has read the bytes; its 40 digits hold its place until then.
    std::string provenance = entry_line(path, copy_recipe, copy_recipe_version) +
                             input_line(listing[file].path, input.offset, size, std::string(sha1_hex_size, '0'));
    claims.claim(folded_path);
    entries.push_back(Added{path, size, 0, std::move(provenance), {}, file, input.offset, 0, 0});
    return SL_OK;
}

sl_result sl_import::leave(const char* text, sl_import_left kind, const char* reason) {
    std::string path;
    std::string folded_path;
    const sl_result result = entry_path(text, path, folded_path);
    if (result != SL_OK)
        return result;
    if ((kind != SL_IMPORT_LEFT_PENDING && kind != SL_IMPORT_LEFT_UNUSED && kind != SL_IMPORT_LEFT_DEFERRED) || !reason)
        return SL_ERROR_INVALID_ARGUMENT;
    std::string why(reason);
    if (why.empty() || why.size() >= SL_IMPORT_REASON_SIZE || has_control(why))
        return SL_ERROR_INVALID_ARGUMENT;
    claims.claim(folded_path);
    left.push_back(Left{std::move(path), kind, std::move(why)});
    return SL_OK;
}

// Writes a converted or derived entry's bytes at `at`, from its cache file, checked again.
sl_result sl_import::write_cached(const fs::HostFile& out, uint64_t at, const Added& added) const {
    sonar::ByteBuffer cached;
    const sl_result result = read_cache_file(added, cached);
    if (result != SL_OK)
        return result;
    return out.write_at(at, cached.data() + added.cache_offset, static_cast<size_t>(added.size));
}

// Streams a copy's bytes from the source to `at`, a chunk at a time, keeping their hash in the entry and their
// SHA-1's 40 digits at sha1_hex.
sl_result sl_import::write_copy(const fs::HostFile& out, uint64_t at, Added& added, char* sha1_hex,
                                std::vector<uint8_t>& chunk) const {
    const SourceFile& source = listing[added.copy_file];
    if (chunk.empty())
        chunk.resize(read_chunk);
    sl_hash_state hash;
    sl_hash_reset(&hash, 0);
    sl_sha1_state sha1;
    sl_sha1_reset(&sha1);
    fs::HostFile host;
    for (uint64_t done = 0; done < added.size;) {
        const size_t size = static_cast<size_t>(std::min<uint64_t>(chunk.size(), added.size - done));
        sl_result result = read_file(source, host, added.copy_offset + done, chunk.data(), size);
        if (result == SL_OK)
            result = out.write_at(at + done, chunk.data(), size);
        if (result != SL_OK)
            return result;
        sl_hash_update(&hash, chunk.data(), size);
        sl_sha1_update(&sha1, chunk.data(), size);
        done += size;
    }
    added.hash = sl_hash_digest(&hash);
    unsigned char digest[SL_SHA1_SIZE];
    char hex[sha1_hex_size + 1];
    sl_sha1_digest(&sha1, digest);
    sl_sha1_hex(digest, hex);
    std::memcpy(sha1_hex, hex, sha1_hex_size);
    return SL_OK;
}

// Writes the package to `temporary`, flushed to the disk. The entries' bytes go first and the tables after them, as
// a copy's hash and SHA-1 are known only once its bytes are read; the tables' size is known before.
sl_result sl_import::write_package(const std::string& temporary, uint64_t& size) {
    std::sort(entries.begin(), entries.end(), [](const Added& a, const Added& b) { return a.path < b.path; });

    // The layout: the header, the entry table, the names and the provenance, then each entry's bytes, aligned.
    const uint64_t names_offset = package::header_size + uint64_t{package::entry_size} * entries.size();
    std::string names;
    std::string provenance =
        "source\t" + id + "\t" + std::to_string(disc_number) + "\t" + std::to_string(revision) + "\n";
    std::sort(left.begin(), left.end(), [](const Left& a, const Left& b) { return a.path < b.path; });
    for (const Left& l : left) {
        const char* const kind = l.kind == SL_IMPORT_LEFT_PENDING  ? "\tpending\t"
                                 : l.kind == SL_IMPORT_LEFT_UNUSED ? "\tunused\t"
                                                                   : "\tdeferred\t";
        provenance += std::string("left\t") + l.path + kind + l.reason + "\n";
    }
    std::vector<size_t> sha1_at(entries.size()); // where a copy's input SHA-1 goes in the provenance
    for (size_t i = 0; i < entries.size(); ++i) {
        names += entries[i].path;
        names.push_back('\0');
        provenance += entries[i].provenance;
        sha1_at[i] = provenance.size() - 1 - sha1_hex_size;
    }
    const uint64_t provenance_offset = names_offset + names.size();
    const uint64_t tables_end = provenance_offset + provenance.size();
    std::vector<uint64_t> offsets(entries.size());
    uint64_t end = tables_end;
    for (size_t i = 0; i < entries.size(); ++i) {
        offsets[i] = package::align_data(end);
        end = offsets[i] + entries[i].size;
    }

    // The entries' bytes, each after the zeros of its gap.
    fs::HostFile file;
    sl_result result = file.open_write(temporary.c_str());
    const uint8_t zeros[package::data_alignment] = {};
    std::vector<uint8_t> chunk;
    uint64_t written = tables_end;
    for (size_t i = 0; i < entries.size() && result == SL_OK; ++i) {
        if (offsets[i] > written)
            result = file.write_at(written, zeros, static_cast<size_t>(offsets[i] - written));
        if (result == SL_OK)
            result = entries[i].copy_file == no_file
                         ? write_cached(file, offsets[i], entries[i])
                         : write_copy(file, offsets[i], entries[i], provenance.data() + sha1_at[i], chunk);
        written = offsets[i] + entries[i].size;
    }
    if (result != SL_OK)
        return result;

    // Then the tables, and the header that hashes them.
    std::vector<uint8_t> tables(static_cast<size_t>(names_offset) - package::header_size);
    uint64_t name_at = names_offset;
    for (size_t i = 0; i < entries.size(); ++i) {
        const Added& added = entries[i];
        package::store_entry(
            package::Entry{name_at, static_cast<uint32_t>(added.path.size()), offsets[i], added.size, added.hash},
            tables.data() + i * package::entry_size);
        name_at += added.path.size() + 1;
    }
    tables.insert(tables.end(), names.begin(), names.end());
    tables.insert(tables.end(), provenance.begin(), provenance.end());

    package::Header header{};
    header.pointer_size = package::abi_pointer_size;
    header.long_size = package::abi_long_size;
    header.byte_order = package::abi_byte_order;
    header.importer_version = importer_version;
    header.entry_count = static_cast<uint32_t>(entries.size());
    header.file_size = end;
    header.names_offset = names_offset;
    header.names_size = names.size();
    header.provenance_offset = provenance_offset;
    header.provenance_size = provenance.size();
    header.tables_hash = sl_hash_xxh3(tables.data(), tables.size(), 0);
    std::memcpy(header.importer, importer.c_str(), importer.size() + 1);
    uint8_t header_bytes[package::header_size];
    package::store_header(header, header_bytes);

    result = file.write_at(package::header_size, tables.data(), tables.size());
    if (result == SL_OK)
        result = file.write_at(0, header_bytes, sizeof header_bytes);
    if (result == SL_OK)
        result = file.sync();
    file.close();
    size = end;
    return result;
}

sl_result sl_import::finish(sl_import_stats* stats) {
    if (failure != SL_OK)
        return failure;
    const std::string temporary = output + ".tmp";
    const std::string directory = parent_of(output);
    sl_result result = fs::host_create_directories(directory.c_str());
    uint64_t size = 0;
    if (result == SL_OK)
        result = write_package(temporary, size);
    if (result == SL_OK)
        result = fs::host_rename(temporary.c_str(), output.c_str());
    if (result != SL_OK) {
        (void)fs::host_remove(temporary.c_str());
        return result;
    }
    result = fs::host_sync_directory(directory.c_str());
    if (result == SL_OK && stats)
        *stats = sl_import_stats{static_cast<uint32_t>(entries.size()), converted, reused, size};
    if (result == SL_OK)
        prune_cache();
    return result;
}

// Removes the cache files no add of this import used: an earlier import's, of another program or other inputs, which
// no later import of this program reuses. One that cannot be removed stays, as do all when memory runs out: the
// package is written by then.
void sl_import::prune_cache() const {
    try {
        NameList list;
        if (list.read(cache) != SL_OK)
            return;
        for (const std::string& name : list.names) {
            if (cache_file_name(name) && !cache_used.count(name))
                (void)fs::host_remove((cache + "/" + name).c_str());
        }
    } catch (const std::bad_alloc&) {}
}

sl_result sl_import_begin(const sl_import_desc* desc, sl_import** out) {
    if (!desc || !out || !desc->source || !desc->source[0] || !desc->output || !desc->output[0] || !desc->cache ||
        !desc->cache[0] || !package::valid_importer_id(desc->importer))
        return SL_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    sl_import* imp = nullptr;
    try {
        imp = new sl_import;
        imp->output = desc->output;
        imp->cache = desc->cache;
        imp->importer = desc->importer;
        imp->importer_version = desc->importer_version;
        imp->program_known = program_identity(imp->program.data());
        sl_result result = imp->open_source(desc->source);
        if (result == SL_OK)
            result = fs::host_create_directories(desc->cache);
        if (result != SL_OK) {
            delete imp;
            return result;
        }
    } catch (const std::bad_alloc&) {
        delete imp;
        return SL_ERROR_OUT_OF_MEMORY;
    }
    *out = imp;
    return SL_OK;
}

sl_result sl_import_add(sl_import* imp, const sl_import_entry* entry) {
    if (!imp)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_result result = SL_ERROR_INVALID_ARGUMENT;
    try {
        if (entry)
            result = imp->add(*entry);
    } catch (const std::bad_alloc&) { result = SL_ERROR_OUT_OF_MEMORY; }
    if (result != SL_OK && imp->failure == SL_OK)
        imp->failure = result;
    return result;
}

sl_result sl_import_write_entry(sl_import_output* out, const char* path, const void* data, size_t size) {
    if (!out)
        return SL_ERROR_INVALID_ARGUMENT;
    if (out->failure != SL_OK)
        return out->failure;
    try {
        std::string normalized;
        std::string folded_path;
        const sl_import& imp = *out->import;
        sl_result result = SL_ERROR_INVALID_ARGUMENT;
        if (data || !size)
            result = imp.parse_path(path, normalized, folded_path);
        if (result != SL_OK)
            return out->failure = result;
        const auto* bytes = static_cast<const uint8_t*>(data);
        // The same path and bytes as an earlier write of this convert's: that entry, kept once.
        const auto earlier = out->derived_at.find(folded_path);
        if (earlier != out->derived_at.end()) {
            const Derived& made = out->derived[earlier->second];
            if (made.path == normalized && made.bytes.size() == size &&
                std::equal(bytes, bytes + size, made.bytes.begin()))
                return SL_OK;
            return out->failure = SL_ERROR_INVALID_ARGUMENT;
        }
        const uint64_t hash = sl_hash_xxh3(data, size, 0);
        if (out->claims.refuses(folded_path) ||
            (imp.claims.refuses(folded_path) && !imp.holds_derived(normalized, folded_path, size, hash)))
            return out->failure = SL_ERROR_INVALID_ARGUMENT;
        out->derived_at.emplace(folded_path, out->derived.size());
        out->derived.push_back(Derived{std::move(normalized), hash, std::vector<uint8_t>(bytes, bytes + size)});
        out->claims.claim(folded_path);
    } catch (const std::bad_alloc&) { out->failure = SL_ERROR_OUT_OF_MEMORY; } catch (const std::length_error&) {
        out->failure = SL_ERROR_OUT_OF_MEMORY;
    }
    return out->failure;
}

sl_result sl_import_write(sl_import_output* out, const void* data, size_t size) {
    if (!out || (!data && size))
        return SL_ERROR_INVALID_ARGUMENT;
    if (out->failure != SL_OK)
        return out->failure;
    try {
        const auto* bytes = static_cast<const uint8_t*>(data);
        out->bytes.insert(out->bytes.end(), bytes, bytes + size);
    } catch (const std::bad_alloc&) { out->failure = SL_ERROR_OUT_OF_MEMORY; } catch (const std::length_error&) {
        out->failure = SL_ERROR_OUT_OF_MEMORY;
    }
    return out->failure;
}

sl_result sl_import_finish(sl_import* imp, sl_import_stats* stats) {
    if (!imp)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_result result = SL_ERROR_OUT_OF_MEMORY;
    try {
        result = imp->finish(stats);
    } catch (const std::bad_alloc&) { (void)fs::host_remove((imp->output + ".tmp").c_str()); }
    delete imp;
    return result;
}

void sl_import_abort(sl_import* imp) { delete imp; }

sl_result sl_import_get_source_info(const sl_import* imp, sl_import_source_info* info) {
    if (!imp || !info)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_import_source_info out{};
    std::memcpy(out.id, imp->id.data(), std::min(imp->id.size(), sizeof out.id - 1));
    out.disc_number = imp->disc_number;
    out.revision = imp->revision;
    out.kind = imp->disc ? SL_IMPORT_SOURCE_IMAGE : SL_IMPORT_SOURCE_DIRECTORY;
    *info = out;
    return SL_OK;
}

uint32_t sl_import_source_count(const sl_import* imp) { return imp ? static_cast<uint32_t>(imp->listing.size()) : 0; }

sl_result sl_import_source_file(const sl_import* imp, uint32_t index, sl_import_file* file) {
    if (!imp || !file || index >= imp->listing.size())
        return SL_ERROR_INVALID_ARGUMENT;
    *file = sl_import_file{imp->listing[index].path.c_str(), imp->listing[index].size};
    return SL_OK;
}

sl_result sl_import_source_find(const sl_import* imp, const char* path, uint32_t* index) {
    if (!imp || !path || !index)
        return SL_ERROR_INVALID_ARGUMENT;
    try {
        uint32_t file = 0;
        const sl_result result = imp->locate(path, file);
        if (result == SL_OK)
            *index = file;
        return result;
    } catch (const std::bad_alloc&) { return SL_ERROR_OUT_OF_MEMORY; }
}

sl_result sl_import_source_read(sl_import* imp, const char* path, uint64_t offset, void* buffer, size_t size) {
    if (!imp || !path || (!buffer && size))
        return SL_ERROR_INVALID_ARGUMENT;
    try {
        uint32_t file = 0;
        const sl_result result = imp->locate(path, file);
        if (result != SL_OK)
            return result;
        const SourceFile& found = imp->listing[file];
        if (offset > found.size || size > found.size - offset)
            return SL_ERROR_INVALID_ARGUMENT;
        fs::HostFile host;
        return imp->read_file(found, host, offset, buffer, size);
    } catch (const std::bad_alloc&) { return SL_ERROR_OUT_OF_MEMORY; }
}

sl_result sl_import_verify(sl_import* imp, const sl_import_check* checks, uint32_t count,
                           sl_import_check_result* results) {
    if (!imp || (!checks && count))
        return SL_ERROR_INVALID_ARGUMENT;
    try {
        return imp->verify(checks, count, results);
    } catch (const std::bad_alloc&) { return SL_ERROR_OUT_OF_MEMORY; }
}

sl_result sl_import_leave(sl_import* imp, const char* path, sl_import_left kind, const char* reason) {
    if (!imp)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_result result = SL_ERROR_OUT_OF_MEMORY;
    try {
        result = imp->leave(path, kind, reason);
    } catch (const std::bad_alloc&) {}
    if (result != SL_OK && imp->failure == SL_OK)
        imp->failure = result;
    return result;
}

sl_result sl_import_add_copy(sl_import* imp, const char* path, const sl_import_input* input) {
    if (!imp)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_result result = SL_ERROR_INVALID_ARGUMENT;
    try {
        if (input)
            result = imp->add_copy(path, *input);
    } catch (const std::bad_alloc&) { result = SL_ERROR_OUT_OF_MEMORY; }
    if (result != SL_OK && imp->failure == SL_OK)
        imp->failure = result;
    return result;
}
