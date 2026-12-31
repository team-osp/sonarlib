// SPDX-License-Identifier: GPL-3.0-or-later
#include "fs/archive.hpp"

#include <sonar/base/config.h>
#include <sonar/log.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

#if !defined(SL_PLATFORM_CONSOLE)
#include <filesystem>
#include <string>
#include <vector>
#if defined(SONAR_WITH_LIBARCHIVE)
#include <archive.h>
#include <archive_entry.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif
#endif

namespace sonar::fs {
namespace {

bool ends_with_ci(std::string_view text, std::string_view suffix) {
    if (text.size() < suffix.size())
        return false;
    const size_t off = text.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(text[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    return true;
}

#if !defined(SL_PLATFORM_CONSOLE) && defined(SONAR_WITH_LIBARCHIVE)
bool starts_with_ci(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size())
        return false;
    for (size_t i = 0; i < prefix.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(text[i])) != std::tolower(static_cast<unsigned char>(prefix[i])))
            return false;
    return true;
}

bool is_tex_image_name(std::string_view filename) {
    if (!starts_with_ci(filename, "tex1_"))
        return false;
    return ends_with_ci(filename, ".png") || ends_with_ci(filename, ".dds") || ends_with_ci(filename, ".jpg") ||
           ends_with_ci(filename, ".jpeg") || ends_with_ci(filename, ".webp") || ends_with_ci(filename, ".bmp") ||
           ends_with_ci(filename, ".tga");
}
#endif

#if !defined(SL_PLATFORM_CONSOLE)

bool is_ignored_metadata_name(std::string_view name) {
    return name == "__MACOSX" || name == ".DS_Store" || name == "Thumbs.db" || name == "desktop.ini";
}

#if defined(SONAR_WITH_LIBARCHIVE)
// Validates and normalizes an archive member path into a safe relative path (no absolute paths, no drive letters, no
// ".." segments, no NUL bytes). Returns false if unsafe or empty.
bool sanitize_member_path(std::string_view raw, std::filesystem::path& out) {
    out.clear();
    if (raw.empty())
        return false;
    if (raw[0] == '/' || raw[0] == '\\')
        return false;
    if (raw.size() >= 2 && std::isalpha(static_cast<unsigned char>(raw[0])) && raw[1] == ':')
        return false;

    size_t pos = 0;
    while (pos < raw.size()) {
        size_t end = raw.find_first_of("/\\", pos);
        if (end == std::string_view::npos)
            end = raw.size();
        const std::string_view seg = raw.substr(pos, end - pos);
        pos = end + 1;
        if (seg.empty() || seg == ".")
            continue;
        if (seg == "..")
            return false;
        if (seg.find(':') != std::string_view::npos)
            return false;
        out /= std::string(seg);
    }
    return !out.empty();
}

void classify_entry_path(std::string_view raw, ArchiveHint& hint) {
    // Check each path component for mod.toml / files / game, and the basename for tex1_*.png/.dds.
    size_t pos = 0;
    std::string_view last;
    while (pos < raw.size()) {
        size_t end = raw.find_first_of("/\\", pos);
        if (end == std::string_view::npos)
            end = raw.size();
        const std::string_view seg = raw.substr(pos, end - pos);
        pos = end + 1;
        if (seg.empty() || seg == ".")
            continue;
        last = seg;
        if (seg == "files" || seg == "game" || seg == "mod.toml")
            hint.looks_mod = true;
    }
    if (!last.empty() && is_tex_image_name(last))
        hint.looks_texture_pack = true;
}

sl_result extract_with_libarchive(const char* archive_path, const std::filesystem::path& stage_dir,
                                  char (&out_error)[160], const std::atomic<bool>* cancel) {
    archive* a = archive_read_new();
    if (!a) {
        std::snprintf(out_error, sizeof out_error, "out of memory");
        return SL_ERROR_OUT_OF_MEMORY;
    }
    archive_read_support_format_all(a);
    archive_read_support_filter_all(a);

    if (archive_read_open_filename(a, archive_path, 65536) != ARCHIVE_OK) {
        std::snprintf(out_error, sizeof out_error, "%s",
                      archive_error_string(a) ? archive_error_string(a) : "cannot open archive");
        archive_read_free(a);
        return SL_ERROR_IO;
    }

    archive_entry* entry = nullptr;
    int r = ARCHIVE_OK;
    uint64_t files_written = 0;
    std::error_code ec;

    while ((r = archive_read_next_header(a, &entry)) == ARCHIVE_OK) {
        if (cancel && cancel->load(std::memory_order_acquire)) {
            std::snprintf(out_error, sizeof out_error, "extraction cancelled");
            archive_read_free(a);
            return SL_ERROR_BUSY;
        }
        const char* raw_name = archive_entry_pathname(entry);
        if (!raw_name || !raw_name[0])
            continue;
        std::filesystem::path rel;
        if (!sanitize_member_path(raw_name, rel)) {
            std::snprintf(out_error, sizeof out_error, "unsafe path in archive");
            archive_read_free(a);
            return SL_ERROR_INVALID_ARGUMENT;
        }
        // Skip macOS archive metadata forks.
        const std::string first_part = rel.begin() != rel.end() ? rel.begin()->string() : std::string();
        if (is_ignored_metadata_name(first_part)) {
            archive_read_data_skip(a);
            continue;
        }

        const auto ftype = archive_entry_filetype(entry);
        const std::filesystem::path full = stage_dir / rel;
        if (ftype == AE_IFDIR) {
            std::filesystem::create_directories(full, ec);
            continue;
        }
        if (ftype != AE_IFREG) {
            // Skip symlinks, hardlinks, FIFOs, devices for safety.
            archive_read_data_skip(a);
            continue;
        }

        std::filesystem::create_directories(full.parent_path(), ec);
        if (ec) {
            std::snprintf(out_error, sizeof out_error, "could not create directory");
            archive_read_free(a);
            return SL_ERROR_IO;
        }
        std::FILE* fp = std::fopen(full.string().c_str(), "wb");
        if (!fp) {
            std::snprintf(out_error, sizeof out_error, "could not write extracted file");
            archive_read_free(a);
            return SL_ERROR_IO;
        }
        const void* buf = nullptr;
        size_t size = 0;
        la_int64_t offset = 0;
        int dr = ARCHIVE_OK;
        while ((dr = archive_read_data_block(a, &buf, &size, &offset)) == ARCHIVE_OK) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                std::fclose(fp);
                std::snprintf(out_error, sizeof out_error, "extraction cancelled");
                archive_read_free(a);
                return SL_ERROR_BUSY;
            }
            if (size > 0 && std::fwrite(buf, 1, size, fp) != size) {
                std::fclose(fp);
                std::snprintf(out_error, sizeof out_error, "disk write failed while extracting");
                archive_read_free(a);
                return SL_ERROR_IO;
            }
        }
        const bool closed = std::fclose(fp) == 0;
        if (dr != ARCHIVE_EOF || !closed) {
            std::snprintf(out_error, sizeof out_error, "%s",
                          archive_error_string(a) ? archive_error_string(a) : "corrupt archive data");
            archive_read_free(a);
            return SL_ERROR_IO;
        }
        ++files_written;
    }

    if (r != ARCHIVE_EOF) {
        std::snprintf(out_error, sizeof out_error, "%s",
                      archive_error_string(a) ? archive_error_string(a) : "archive read failed");
        archive_read_free(a);
        return SL_ERROR_IO;
    }
    archive_read_free(a);
    if (files_written == 0) {
        std::snprintf(out_error, sizeof out_error, "archive is empty");
        return SL_ERROR_NOT_FOUND;
    }
    return SL_OK;
}

#endif // SONAR_WITH_LIBARCHIVE

// Shell-free subprocess invocation for fallback extraction when libarchive is unavailable or declines a format.
int run_tool(const std::vector<std::string>& args) {
    if (args.empty())
        return -1;
#if defined(_WIN32)
    auto quote = [](const std::string& s) {
        std::string out = "\"";
        for (char c : s) {
            if (c == '"')
                out += "\\\"";
            else
                out += c;
        }
        out += "\"";
        return out;
    };
    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0)
            cmd += ' ';
        cmd += quote(args[i]);
    }
    std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back('\0');
    STARTUPINFOA si{};
    si.cb = static_cast<DWORD>(sizeof si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si,
                        &pi))
        return -1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
#else
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& a : args)
        argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    pid_t pid = 0;
    const int err = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (err != 0)
        return -1;
    int status = 0;
    if (waitpid(pid, &status, 0) < 0)
        return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
#endif
}

sl_result extract_with_tools(const char* archive_path, const std::filesystem::path& stage_dir, char (&out_error)[160]) {
    const std::string src(archive_path);
    const std::string dst = stage_dir.string();
    const std::string_view sv(src);
    std::vector<std::vector<std::string>> tries;

    if (ends_with_ci(sv, ".7z")) {
        const std::string out_flag = "-o" + dst;
        tries.push_back({"7zz", "x", "-y", out_flag, src});
        tries.push_back({"7z", "x", "-y", out_flag, src});
        tries.push_back({"7za", "x", "-y", out_flag, src});
#if defined(_WIN32)
        tries.push_back({"C:\\Program Files\\7-Zip\\7z.exe", "x", "-y", out_flag, src});
        tries.push_back({"tar.exe", "-xf", src, "-C", dst});
#endif
        tries.push_back({"bsdtar", "-xf", src, "-C", dst});
    } else if (ends_with_ci(sv, ".zip")) {
        const std::string out_flag = "-o" + dst;
        tries.push_back({"bsdtar", "-xf", src, "-C", dst});
#if defined(_WIN32)
        tries.push_back({"tar.exe", "-xf", src, "-C", dst});
#endif
        tries.push_back({"unzip", "-q", "-o", src, "-d", dst});
        tries.push_back({"7zz", "x", "-y", out_flag, src});
        tries.push_back({"7z", "x", "-y", out_flag, src});
        tries.push_back({"7za", "x", "-y", out_flag, src});
    } else if (ends_with_ci(sv, ".rar")) {
        const std::string out_flag = "-o" + dst;
        tries.push_back({"bsdtar", "-xf", src, "-C", dst});
        tries.push_back({"7zz", "x", "-y", out_flag, src});
        tries.push_back({"7z", "x", "-y", out_flag, src});
        tries.push_back({"unrar", "x", "-y", src, dst + "/"});
    } else {
        tries.push_back({"bsdtar", "-xf", src, "-C", dst});
        tries.push_back({"tar", "-xf", src, "-C", dst});
    }

    std::error_code ec;
    for (const auto& cmd : tries) {
        if (run_tool(cmd) == 0) {
            // Strip any symlinks and verify at least one regular file exists.
            uint64_t regular_count = 0;
            for (auto it = std::filesystem::recursive_directory_iterator(stage_dir, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
                if (it->is_symlink(ec)) {
                    std::filesystem::remove(it->path(), ec);
                } else if (it->is_regular_file(ec)) {
                    ++regular_count;
                }
            }
            if (regular_count > 0)
                return SL_OK;
        }
        // Clean partial files before trying the next extractor.
        for (const auto& entry : std::filesystem::directory_iterator(stage_dir, ec))
            std::filesystem::remove_all(entry.path(), ec);
    }

    std::snprintf(out_error, sizeof out_error, "no compatible extractor found (install 7z or bsdtar)");
    return SL_ERROR_UNSUPPORTED;
}

std::filesystem::path pick_unique_subdir(const std::filesystem::path& root, const char* stem) {
    std::error_code ec;
    std::filesystem::path candidate = root / stem;
    if (!std::filesystem::exists(candidate, ec))
        return candidate;
    for (uint32_t i = 2; i < 1000; ++i) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "%.64s-%u", stem, i);
        candidate = root / buf;
        if (!std::filesystem::exists(candidate, ec))
            return candidate;
    }
    return root / stem;
}

#endif // !SL_PLATFORM_CONSOLE

} // namespace

bool is_archive_path(std::string_view path) {
    return ends_with_ci(path, ".zip") || ends_with_ci(path, ".7z") || ends_with_ci(path, ".tar") ||
           ends_with_ci(path, ".tgz") || ends_with_ci(path, ".tar.gz") || ends_with_ci(path, ".tar.xz") ||
           ends_with_ci(path, ".txz") || ends_with_ci(path, ".tar.bz2") || ends_with_ci(path, ".tbz2") ||
           ends_with_ci(path, ".tar.zst") || ends_with_ci(path, ".tzst") || ends_with_ci(path, ".rar");
}

void archive_stem(std::string_view path, char* out, size_t capacity) {
    if (!out || capacity == 0)
        return;
    while (!path.empty() && (path.back() == '/' || path.back() == '\\'))
        path.remove_suffix(1);
    const size_t sep = path.find_last_of("/\\:");
    if (sep != std::string_view::npos)
        path = path.substr(sep + 1);

    static constexpr std::string_view double_exts[] = {".tar.gz", ".tar.xz", ".tar.bz2", ".tar.zst"};
    bool stripped = false;
    for (std::string_view ext : double_exts) {
        if (ends_with_ci(path, ext) && path.size() > ext.size()) {
            path.remove_suffix(ext.size());
            stripped = true;
            break;
        }
    }
    if (!stripped) {
        const size_t dot = path.rfind('.');
        if (dot != std::string_view::npos && dot > 0)
            path = path.substr(0, dot);
    }

    size_t n = 0;
    for (char c : path) {
        if (n + 1 >= capacity)
            break;
        const auto uc = static_cast<unsigned char>(c);
        if ((uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') || (uc >= '0' && uc <= '9') || uc == '-' ||
            uc == '_' || uc == ' ' || uc == '.')
            out[n++] = static_cast<char>(uc);
        else
            out[n++] = '_';
    }
    while (n > 0 && (out[0] == '.' || out[0] == ' ' || out[0] == '-'))
        std::memmove(out, out + 1, --n);
    while (n > 0 && (out[n - 1] == '.' || out[n - 1] == ' '))
        --n;
    out[n] = '\0';
    if (n == 0)
        std::snprintf(out, capacity, "imported_pack");
}

void inspect_archive(const char* archive_path, ArchiveHint& out) {
    out = ArchiveHint{};
#if !defined(SL_PLATFORM_CONSOLE) && defined(SONAR_WITH_LIBARCHIVE)
    if (!archive_path || !archive_path[0])
        return;
    archive* a = archive_read_new();
    if (!a)
        return;
    archive_read_support_format_all(a);
    archive_read_support_filter_all(a);
    if (archive_read_open_filename(a, archive_path, 65536) != ARCHIVE_OK) {
        archive_read_free(a);
        return;
    }
    archive_entry* entry = nullptr;
    constexpr uint32_t max_inspect = 4096;
    while (out.entry_count < max_inspect && archive_read_next_header(a, &entry) == ARCHIVE_OK) {
        ++out.entry_count;
        if (const char* name = archive_entry_pathname(entry))
            classify_entry_path(name, out);
        archive_read_data_skip(a);
        if (out.looks_texture_pack && out.looks_mod)
            break;
    }
    archive_read_free(a);
    out.inspected = out.entry_count > 0;
#else
    (void)archive_path;
#endif
}

sl_result extract_archive_to_subdir(const char* archive_path, const char* target_root_dir,
                                    char (&out_dest)[SL_FS_PATH_SIZE], char (&out_error)[160],
                                    const std::atomic<bool>* cancel) {
    out_dest[0] = '\0';
    out_error[0] = '\0';
#if defined(SL_PLATFORM_CONSOLE)
    (void)archive_path;
    (void)target_root_dir;
    (void)cancel;
    std::snprintf(out_error, sizeof out_error, "archive extraction is unsupported on consoles");
    return SL_ERROR_UNSUPPORTED;
#else
    if (!archive_path || !archive_path[0] || !target_root_dir || !target_root_dir[0]) {
        std::snprintf(out_error, sizeof out_error, "invalid archive or destination path");
        return SL_ERROR_INVALID_ARGUMENT;
    }
    std::error_code ec;
    const std::filesystem::path src(archive_path);
    if (!std::filesystem::is_regular_file(src, ec)) {
        std::snprintf(out_error, sizeof out_error, "archive file not found");
        return SL_ERROR_NOT_FOUND;
    }
    const std::filesystem::path root(target_root_dir);
    std::filesystem::create_directories(root, ec);
    if (ec) {
        std::snprintf(out_error, sizeof out_error, "could not create destination folder");
        return SL_ERROR_IO;
    }

    char stem[64];
    archive_stem(archive_path, stem, sizeof stem);

    // Stage into a hidden temporary directory inside target_root_dir so partial extractions are invisible to rescans.
    std::filesystem::path stage_dir;
    for (uint32_t i = 0; i < 1000; ++i) {
        char sname[96];
        std::snprintf(sname, sizeof sname, ".extract-%.48s-%u", stem, i);
        const std::filesystem::path cand = root / sname;
        if (!std::filesystem::exists(cand, ec)) {
            stage_dir = cand;
            break;
        }
    }
    if (stage_dir.empty() || !std::filesystem::create_directories(stage_dir, ec)) {
        std::snprintf(out_error, sizeof out_error, "could not create temporary staging directory");
        return SL_ERROR_IO;
    }

    sl_result r = SL_ERROR_UNSUPPORTED;
#if defined(SONAR_WITH_LIBARCHIVE)
    r = extract_with_libarchive(archive_path, stage_dir, out_error, cancel);
    if (r != SL_OK && r != SL_ERROR_BUSY && r != SL_ERROR_INVALID_ARGUMENT) {
        // Fallback to system tools if libarchive lacks a codec (e.g. RAR5).
        for (const auto& entry : std::filesystem::directory_iterator(stage_dir, ec))
            std::filesystem::remove_all(entry.path(), ec);
        char tool_err[160] = {};
        const sl_result tr = extract_with_tools(archive_path, stage_dir, tool_err);
        if (tr == SL_OK)
            r = SL_OK;
    }
#else
    (void)cancel;
    r = extract_with_tools(archive_path, stage_dir, out_error);
#endif

    if (r != SL_OK) {
        std::filesystem::remove_all(stage_dir, ec);
        return r;
    }

    // Remove macOS metadata junk at top level before checking for a single wrapper directory.
    std::vector<std::filesystem::path> top_entries;
    for (const auto& entry : std::filesystem::directory_iterator(stage_dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (is_ignored_metadata_name(name)) {
            std::filesystem::remove_all(entry.path(), ec);
            continue;
        }
        top_entries.push_back(entry.path());
    }

    std::filesystem::path move_src = stage_dir;
    if (top_entries.size() == 1 && std::filesystem::is_directory(top_entries[0], ec))
        move_src = top_entries[0];

    const std::filesystem::path dest = pick_unique_subdir(root, stem);
    std::filesystem::rename(move_src, dest, ec);
    if (ec) {
        std::filesystem::remove_all(stage_dir, ec);
        std::snprintf(out_error, sizeof out_error, "could not move extracted pack into place");
        return SL_ERROR_IO;
    }
    if (move_src != stage_dir)
        std::filesystem::remove_all(stage_dir, ec);

    const std::string dest_str = dest.string();
    if (dest_str.size() >= sizeof out_dest) {
        std::snprintf(out_error, sizeof out_error, "destination path too long");
        return SL_ERROR_INVALID_ARGUMENT;
    }
    std::snprintf(out_dest, sizeof out_dest, "%s", dest_str.c_str());
    SL_INFO("fs", "extracted archive \"%s\" to \"%s\"", archive_path, out_dest);
    return SL_OK;
#endif
}

} // namespace sonar::fs
