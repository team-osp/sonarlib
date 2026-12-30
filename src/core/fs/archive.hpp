// SPDX-License-Identifier: GPL-3.0-or-later
// Archive inspection and safe extraction (.zip, .7z, .tar*, .rar) for desktop texture packs and mods.
// Uses libarchive in-process when available (SONAR_WITH_LIBARCHIVE), with a shell-free native tool fallback.
#ifndef SONAR_CORE_FS_ARCHIVE_HPP
#define SONAR_CORE_FS_ARCHIVE_HPP

#include <sonar/fs.h>

#include <atomic>
#include <cstdint>
#include <string_view>

namespace sonar::fs {

struct ArchiveHint {
    bool inspected = false;
    bool looks_texture_pack = false;
    bool looks_mod = false;
    uint32_t entry_count = 0;
};

// True for supported archive extensions (.zip, .7z, .tar, .tgz, .tar.gz, .tar.xz, .txz, .tar.bz2, .tbz2, .tar.zst,
// .tzst, .rar), case-insensitive.
bool is_archive_path(std::string_view path);

// Builds a sanitized folder name stem from an archive path (stripping double extensions like .tar.gz).
void archive_stem(std::string_view path, char* out, size_t capacity);

// Peeks archive entry names without decompressing payload blocks when libarchive is built in.
// Never modifies disk; sets out.inspected = false if fast header inspection is unavailable.
void inspect_archive(const char* archive_path, ArchiveHint& out);

// Safely extracts `archive_path` into a new unique subdirectory under `target_root_dir` using an atomic staging
// directory, unwrapping a single top-level wrapper folder when present, and rejecting path traversal or symlinks.
// On SL_OK, writes the created destination directory path into `out_dest`. On failure, cleans up staging and writes
// a short human-readable reason into `out_error`.
sl_result extract_archive_to_subdir(const char* archive_path, const char* target_root_dir,
                                    char (&out_dest)[SL_FS_PATH_SIZE], char (&out_error)[160],
                                    const std::atomic<bool>* cancel = nullptr);

} // namespace sonar::fs

#endif
