// SPDX-License-Identifier: GPL-3.0-or-later
// GameCube Memory Card Manager overlay sections (kits/card), attached to the overlay's Saves page via
// sl_ui_add_page_section with SL_UI_SECTION_REPLACE so raw internal .slsave plumbing is hidden.
#include "card_store.hpp"

#include <sonar/kit/card/store.h>

#include <sonar/base/byte_buffer.hpp>
#include <sonar/endian.h>
#include <sonar/fs.h>
#include <sonar/settings.h>
#if defined(SONAR_WITH_UI)
#include <sonar/ui.h>
#include <sonar/window.h>
#endif

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(SONAR_WITH_UI)
#include <filesystem>
#include <string>
#include <vector>
#endif
#include <string_view>

namespace {

#if defined(SONAR_WITH_UI)

constexpr uint32_t max_cards = 32;
constexpr uint32_t max_card_files = 64;
constexpr uint32_t max_snapshots = 24;
constexpr uint32_t max_snapshot_files = 8;
constexpr int64_t snapshot_window_ms = 15000; // group card files saved within 15s into one snapshot

struct CardEntry {
    char name[64];
    uint32_t total_blocks;
    uint32_t free_blocks;
    uint32_t file_count;
    int32_t inserted_slot;
};

struct CardFile {
    uint32_t file_no;
    char game_code[8];
    char file_name[40];
    char title[96];
    uint32_t blocks;
};

struct SnapshotFile {
    uint32_t file_no;
    uint32_t copy;
    char save_name[SL_SAVE_NAME_MAX_LEN + 1];
    char label[96];
};

struct CardSnapshot {
    int64_t saved_at_unix_ms;
    uint32_t file_count;
    SnapshotFile files[max_snapshot_files];
    char summary[160];
};

enum class ExportKind : uint8_t {
    raw_card = 0,
    gci_file = 1,
    gci_folder = 2,
};

struct CardUiState {
    sl_save_store store{0};
    sl_ui_section top_section{0};
    sl_ui_section bottom_section{0};
    sl_ui_drop_handler drop_handler{0};
    uint64_t seen_generation = 0;
    char seen_slot_a[64] = {};
    char seen_slot_b[64] = {};
    CardEntry cards[max_cards]{};
    uint32_t card_count = 0;
    int selected_card = -1;
    CardFile files[max_card_files]{};
    uint32_t file_count = 0;
    CardSnapshot snapshots[max_snapshots]{};
    uint32_t snapshot_count = 0;
    int pending_restore = -1;
    int pending_delete_file = -1;
    bool reload_ready = false;
    char drop_summary[192] = {};
    // Headless / no-dialog fallback fields (hidden on desktop where native file dialogs work).
    char fallback_import_path[SL_FS_PATH_SIZE] = {};
    char fallback_export_path[SL_FS_PATH_SIZE] = {};
    char pending_export_card[64] = {};
    uint32_t pending_export_file_no = 0;
    ExportKind pending_export_kind = ExportKind::raw_card;
};

CardUiState g_ui;
uint32_t g_ui_generation = 0;
sl_memcard_ui_reset_fn g_reset_fn = nullptr;
void* g_reset_user = nullptr;
sl_memcard_ui_gci_serial_fn g_gci_serial_fn = nullptr;
void* g_gci_serial_user = nullptr;

template <size_t N>
void copy_text(char (&to)[N], const char* from) {
    std::snprintf(to, N, "%s", from ? from : "");
}

bool is_vfs_path(const char* path) {
    if (!path)
        return false;
    const char* colon = std::strchr(path, ':');
    return colon && (colon - path) > 1;
}

bool clean_path(const char* raw, char (&out)[SL_FS_PATH_SIZE]) {
    if (!raw) {
        out[0] = '\0';
        return false;
    }
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
    if (sv.size() >= 2 && ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    if (sv.empty() || sv.size() >= SL_FS_PATH_SIZE) {
        out[0] = '\0';
        return false;
    }
    std::memcpy(out, sv.data(), sv.size());
    out[sv.size()] = '\0';
    return true;
}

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

bool is_savefile_ext(std::string_view sv) {
    return ends_with_ci(sv, ".gci") || ends_with_ci(sv, ".gcs") || ends_with_ci(sv, ".sav");
}

bool is_image_ext(std::string_view sv) { return ends_with_ci(sv, ".raw") || ends_with_ci(sv, ".gcp"); }

sl_result write_host_bytes(const char* path, const void* data, size_t size) {
    if (!path || !path[0])
        return SL_ERROR_INVALID_ARGUMENT;
    if (is_vfs_path(path))
        return sl_fs_write_atomic(path, data, size);
    std::FILE* f = std::fopen(path, "wb");
    if (!f)
        return SL_ERROR_IO;
    const bool ok = size == 0 || std::fwrite(data, 1, size, f) == size;
    const bool closed = std::fclose(f) == 0;
    return (ok && closed) ? SL_OK : SL_ERROR_IO;
}

sl_result read_bytes(const char* raw_path, sonar::ByteBuffer& out) {
    char path[SL_FS_PATH_SIZE];
    if (!clean_path(raw_path, path))
        return SL_ERROR_INVALID_ARGUMENT;
    if (is_vfs_path(path)) {
        sl_file file{0};
        sl_result r = sl_fs_open(path, 0, &file);
        if (r != SL_OK)
            return r;
        uint64_t sz = 0;
        r = sl_fs_size(file, &sz);
        if (r != SL_OK || sz > (32u << 20)) {
            (void)sl_fs_close(file);
            return r != SL_OK ? r : SL_ERROR_INVALID_ARGUMENT;
        }
        if (!out.resize(static_cast<size_t>(sz))) {
            (void)sl_fs_close(file);
            return SL_ERROR_OUT_OF_MEMORY;
        }
        size_t done = 0;
        while (done < sz) {
            size_t got = 0;
            r = sl_fs_read(file, done, out.data() + done, static_cast<size_t>(sz) - done, &got);
            if (r != SL_OK || got == 0) {
                (void)sl_fs_close(file);
                return r != SL_OK ? r : SL_ERROR_IO;
            }
            done += got;
        }
        (void)sl_fs_close(file);
        return SL_OK;
    }
    std::FILE* f = std::fopen(path, "rb");
    if (!f)
        return SL_ERROR_NOT_FOUND;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return SL_ERROR_IO;
    }
    const long sz = std::ftell(f);
    if (sz < 0 || static_cast<uint64_t>(sz) > (32u << 20) || std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (!out.resize(static_cast<size_t>(sz))) {
        std::fclose(f);
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (sz > 0 && std::fread(out.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        std::fclose(f);
        return SL_ERROR_IO;
    }
    std::fclose(f);
    return SL_OK;
}

sl_result to_sl_result(sl_memcard_result r) {
    switch (r) {
    case SL_MEMCARD_READY: return SL_OK;
    case SL_MEMCARD_BUSY: return SL_ERROR_BUSY;
    case SL_MEMCARD_NO_CARD:
    case SL_MEMCARD_NO_FILE: return SL_ERROR_NOT_FOUND;
    case SL_MEMCARD_IO_ERROR: return SL_ERROR_IO;
    default: return SL_ERROR_INVALID_ARGUMENT;
    }
}

int slot_of_card(const char* card_name) {
    if (!card_name || !card_name[0])
        return -1;
    char inserted[SL_MEMCARD_CARD_NAME_MAX_LEN + 1];
    for (uint32_t s = 0; s < 2; ++s) {
        if (sl_memcard_get_card(s, inserted, sizeof inserted) == SL_MEMCARD_READY &&
            std::strcmp(inserted, card_name) == 0)
            return static_cast<int>(s);
    }
    return -1;
}

bool get_slot_name(uint32_t slot, char (&out)[64]) {
    out[0] = '\0';
    return slot < 2 && sl_memcard_get_card(slot, out, sizeof out) == SL_MEMCARD_READY && out[0] != '\0';
}

// Formats Unix milliseconds as "YYYY-MM-DD hh:mm" UTC (H. Hinnant's civil-from-days algorithm).
void format_time(char* out, size_t capacity, int64_t unix_ms) {
    if (unix_ms <= 0) {
        std::snprintf(out, capacity, "-");
        return;
    }
    const int64_t seconds = unix_ms / 1000;
    const int64_t days = seconds / 86400;
    const int64_t in_day = seconds % 86400;
    const int64_t z = days + 719468;
    const int64_t era = z / 146097;
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp = (5 * doy + 2) / 153;
    const int64_t day = doy - (153 * mp + 2) / 5 + 1;
    const int64_t month = mp < 10 ? mp + 3 : mp - 9;
    const int64_t year = yoe + era * 400 + (month <= 2 ? 1 : 0);
    std::snprintf(out, capacity, "%04" PRId64 "-%02" PRId64 "-%02" PRId64 " %02" PRId64 ":%02" PRId64, year, month, day,
                  in_day / 3600, in_day / 60 % 60);
}

// Extracts the owning card name from either "<card>" or "<card>-fNNN".
bool card_name_from_save(const char* save_name, char (&out)[64]) {
    out[0] = '\0';
    if (!save_name || !save_name[0])
        return false;
    std::string_view sv(save_name);
    if (sv.size() > 5) {
        const std::string_view tail = sv.substr(sv.size() - 5);
        if (tail[0] == '-' && tail[1] == 'f' && tail[2] >= '0' && tail[2] <= '9' && tail[3] >= '0' && tail[3] <= '9' &&
            tail[4] >= '0' && tail[4] <= '9')
            sv.remove_suffix(5);
    }
    if (sv.empty() || sv.size() >= sizeof out)
        return false;
    std::memcpy(out, sv.data(), sv.size());
    out[sv.size()] = '\0';
    return sl_memcard_store_valid_name(out) != 0;
}

void on_save_store_changed(void*, sl_save_store store, const char* save_name) {
    char card[64];
    if (card_name_from_save(save_name, card)) {
        const bool was_inserted = slot_of_card(card) >= 0;
        (void)sl_memcard_reload_card(store, card);
        if (was_inserted)
            g_ui.reload_ready = true;
    }
    sonar::card::bump_store_generation();
}

void suggest_unique_card_name(std::string_view raw_stem, char (&out)[64]) {
    char stem[48] = {};
    size_t n = 0;
    for (char c : raw_stem) {
        if (n + 1 >= sizeof stem)
            break;
        const auto lower = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if ((lower >= 'a' && lower <= 'z') || (lower >= '0' && lower <= '9') || lower == '_' || lower == '-')
            stem[n++] = lower;
        else if (lower == ' ' || lower == '.')
            stem[n++] = '_';
    }
    while (n > 0 && (stem[0] == '_' || stem[0] == '-')) {
        std::memmove(stem, stem + 1, --n);
    }
    while (n > 0 && (stem[n - 1] == '_' || stem[n - 1] == '-'))
        --n;
    stem[n] = '\0';
    if (n == 0 || !sl_memcard_store_valid_name(stem))
        std::snprintf(stem, sizeof stem, "imported_card");

    const auto card_exists = [&](const char* candidate) {
        sl_card_image_info info{};
        return sl_memcard_store_info(g_ui.store, candidate, &info) != SL_MEMCARD_NO_CARD;
    };
    if (!card_exists(stem)) {
        std::snprintf(out, sizeof out, "%s", stem);
        return;
    }
    for (uint32_t suffix = 2; suffix < 1000; ++suffix) {
        char candidate[64];
        std::snprintf(candidate, sizeof candidate, "%.48s-%u", stem, suffix);
        if (sl_memcard_store_valid_name(candidate) && !card_exists(candidate)) {
            std::snprintf(out, sizeof out, "%s", candidate);
            return;
        }
    }
    std::snprintf(out, sizeof out, "%s", stem);
}

void suggest_new_card_name(const char* path, char (&out)[64]) {
    std::string_view sv = path ? std::string_view(path) : std::string_view{};
    while (!sv.empty() && (sv.back() == '/' || sv.back() == '\\'))
        sv.remove_suffix(1);
    const size_t sep = sv.find_last_of("/\\:");
    if (sep != std::string_view::npos)
        sv = sv.substr(sep + 1);
    const size_t dot = sv.rfind('.');
    if (dot != std::string_view::npos && dot > 0)
        sv = sv.substr(0, dot);
    suggest_unique_card_name(sv, out);
}

void suggest_empty_card_name(char (&out)[64]) {
    static constexpr const char* defaults[] = {"card-a", "card-b", "card-c", "card-d"};
    for (const char* name : defaults) {
        sl_card_image_info info{};
        if (sl_memcard_store_info(g_ui.store, name, &info) == SL_MEMCARD_NO_CARD) {
            std::snprintf(out, sizeof out, "%s", name);
            return;
        }
    }
    suggest_unique_card_name("card", out);
}

// Reads a standalone .gci/.gcs/.sav file into a normalized GCI buffer (64-byte header + block data).
bool read_normalized_gci(const char* path, sl_card_dir_entry& dir_out, std::vector<uint8_t>& gci_out) {
    sonar::ByteBuffer bytes;
    if (read_bytes(path, bytes) != SL_OK || bytes.empty())
        return false;
    size_t blocks_offset = 0;
    if (sl_card_savefile_read(bytes.data(), bytes.size(), &dir_out, &blocks_offset) != SL_CARD_OK)
        return false;
    const size_t body_size = static_cast<size_t>(dir_out.block_count) * SL_CARD_BLOCK_SIZE;
    if (blocks_offset + body_size > bytes.size())
        return false;
    gci_out.resize(SL_CARD_GCI_HEADER_SIZE + body_size);
    sl_card_dir_entry_encode(&dir_out, gci_out.data());
    std::memcpy(gci_out.data() + SL_CARD_GCI_HEADER_SIZE, bytes.data() + blocks_offset, body_size);
    return true;
}

struct CollectedGci {
    sl_card_dir_entry dir{};
    std::vector<uint8_t> gci;
};

// Scans a host directory for valid GameCube save files (.gci/.gcs/.sav). If game_filter is non-null (6 bytes:
// game_code[4] + maker_code[2]), only saves belonging to that game+maker are included.
void collect_gci_folder(const std::filesystem::path& dir_path, const uint8_t* game_filter,
                        std::vector<CollectedGci>& out) {
    out.clear();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir_path, ec))
        return;
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        if (ec)
            break;
        if (!entry.is_regular_file(ec))
            continue;
        const std::string fname = entry.path().filename().string();
        if (is_savefile_ext(fname))
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& p : files) {
        if (out.size() >= SL_CARD_MAX_FILES)
            break;
        CollectedGci item;
        const std::string pstr = p.string();
        if (!read_normalized_gci(pstr.c_str(), item.dir, item.gci))
            continue;
        if (game_filter && (std::memcmp(item.dir.game_code, game_filter, 4) != 0 ||
                            std::memcmp(item.dir.maker_code, game_filter + 4, 2) != 0))
            continue;
        // Deduplicate by (game_code, maker_code, file_name) in case a folder has duplicate exports.
        bool dup = false;
        for (const auto& existing : out) {
            if (std::memcmp(existing.dir.game_code, item.dir.game_code, 4) == 0 &&
                std::memcmp(existing.dir.maker_code, item.dir.maker_code, 2) == 0 &&
                std::memcmp(existing.dir.file_name, item.dir.file_name, SL_CARD_NAME_MAX_LEN) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup)
            out.push_back(std::move(item));
    }
}

uint16_t pick_card_mbits(const std::vector<CollectedGci>& items) {
    uint32_t total_blocks = 0;
    for (const auto& item : items)
        total_blocks += item.dir.block_count;
    static constexpr uint16_t sizes[] = {16, 32, 64, 128};
    for (uint16_t mb : sizes) {
        if (sonar::card::data_blocks(mb) >= total_blocks + 8u)
            return mb;
    }
    return 128;
}

sl_result import_gci_list_to_card(const char* card_name, const std::vector<CollectedGci>& items) {
    if (!g_ui.store.id || !card_name || !sl_memcard_store_valid_name(card_name) || items.empty())
        return SL_ERROR_INVALID_ARGUMENT;
    sl_card_format_desc fmt{};
    fmt.size_mbits = pick_card_mbits(items);
    sl_memcard_store_new_serial(card_name, 0, fmt.serial);
    if (g_gci_serial_fn) {
        for (const auto& item : items) {
            uint64_t want = 0;
            if (g_gci_serial_fn(g_gci_serial_user, &item.dir, item.gci.data(), item.gci.size(), &want) != 0) {
                // CARDGetSerialNo XORs the four big-endian 64-bit words of fmt.serial[0..31]; adjust the final word
                // so CARDGetSerialNo on the imported GCI-folder card matches the save's expected card serial exactly.
                const uint64_t prefix =
                    sl_load_be64(fmt.serial) ^ sl_load_be64(fmt.serial + 8) ^ sl_load_be64(fmt.serial + 16);
                sl_store_be64(fmt.serial + 24, prefix ^ want);
                break;
            }
        }
    }
    std::vector<const void*> ptrs;
    std::vector<size_t> sizes;
    ptrs.reserve(items.size());
    sizes.reserve(items.size());
    for (const auto& item : items) {
        ptrs.push_back(item.gci.data());
        sizes.push_back(item.gci.size());
    }
    return to_sl_result(sl_memcard_store_import_gcis(g_ui.store, card_name, &fmt, ptrs.data(), sizes.data(),
                                                     static_cast<uint32_t>(items.size()),
                                                     SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD));
}

// Imports a host path (Dolphin GCI folder, .raw/.gcp card image, or .gci/.gcs/.sav file with automatic sibling game
// set grouping) into a brand-new card without touching any existing card.
sl_result import_source_as_new_card(const char* raw_path, char (&out_card_name)[64], uint32_t* out_file_count) {
    out_card_name[0] = '\0';
    if (out_file_count)
        *out_file_count = 0;
    char path[SL_FS_PATH_SIZE];
    if (!g_ui.store.id || !clean_path(raw_path, path))
        return SL_ERROR_INVALID_ARGUMENT;

    if (!is_vfs_path(path)) {
        std::error_code ec;
        const std::filesystem::path fs_path(path);
        if (std::filesystem::is_directory(fs_path, ec)) {
            std::vector<CollectedGci> items;
            collect_gci_folder(fs_path, nullptr, items);
            if (items.empty())
                return SL_ERROR_NOT_FOUND;
            suggest_new_card_name(path, out_card_name);
            const sl_result r = import_gci_list_to_card(out_card_name, items);
            if (r == SL_OK && out_file_count)
                *out_file_count = static_cast<uint32_t>(items.size());
            return r;
        }
    }

    sonar::ByteBuffer bytes;
    if (const sl_result r = read_bytes(path, bytes); r != SL_OK)
        return r;
    if (bytes.empty())
        return SL_ERROR_INVALID_ARGUMENT;

    // Try standalone save file (.gci / .gcs / .sav) first, automatically grouping same-game siblings in its folder.
    sl_card_dir_entry dir{};
    size_t blocks_offset = 0;
    if (sl_card_savefile_read(bytes.data(), bytes.size(), &dir, &blocks_offset) == SL_CARD_OK) {
        std::vector<CollectedGci> items;
        if (!is_vfs_path(path)) {
            const std::filesystem::path fs_path(path);
            const std::filesystem::path parent = fs_path.parent_path();
            uint8_t game_filter[6];
            std::memcpy(game_filter, dir.game_code, 4);
            std::memcpy(game_filter + 4, dir.maker_code, 2);
            collect_gci_folder(parent, game_filter, items);
        }
        if (items.size() > 1) {
            const std::filesystem::path parent = std::filesystem::path(path).parent_path();
            const std::string parent_name = parent.filename().string();
            char game_stem[48];
            std::snprintf(game_stem, sizeof game_stem, "%.4s_%.32s", reinterpret_cast<const char*>(dir.game_code),
                          parent_name.empty() ? "card" : parent_name.c_str());
            suggest_unique_card_name(game_stem, out_card_name);
        } else {
            items.clear();
            const size_t body_size = static_cast<size_t>(dir.block_count) * SL_CARD_BLOCK_SIZE;
            CollectedGci single;
            single.dir = dir;
            single.gci.resize(SL_CARD_GCI_HEADER_SIZE + body_size);
            sl_card_dir_entry_encode(&dir, single.gci.data());
            std::memcpy(single.gci.data() + SL_CARD_GCI_HEADER_SIZE, bytes.data() + blocks_offset, body_size);
            items.push_back(std::move(single));
            suggest_new_card_name(path, out_card_name);
        }
        const sl_result r = import_gci_list_to_card(out_card_name, items);
        if (r == SL_OK && out_file_count)
            *out_file_count = static_cast<uint32_t>(items.size());
        return r;
    }

    // Otherwise import as a full memory card image (.raw / .gcp).
    suggest_new_card_name(path, out_card_name);
    const sl_result r = to_sl_result(sl_memcard_store_import_image(
        g_ui.store, out_card_name, bytes.data(), bytes.size(), SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD));
    if (r == SL_OK && out_file_count) {
        sl_card_image_info info{};
        if (sl_memcard_store_info(g_ui.store, out_card_name, &info) == SL_MEMCARD_READY)
            *out_file_count = info.file_count;
    }
    return r;
}

sl_result export_card_to_path(const char* card_name, const char* raw_path) {
    char path[SL_FS_PATH_SIZE];
    if (!g_ui.store.id || !card_name || !card_name[0] || !clean_path(raw_path, path))
        return SL_ERROR_INVALID_ARGUMENT;
    size_t sz = 0;
    sl_memcard_result r = sl_memcard_store_export_image(g_ui.store, card_name, nullptr, 0, &sz);
    if (r != SL_MEMCARD_READY && !(r == SL_MEMCARD_FATAL_ERROR && sz > 0))
        return to_sl_result(r);
    sonar::ByteBuffer raw;
    if (!raw.resize(sz))
        return SL_ERROR_OUT_OF_MEMORY;
    r = sl_memcard_store_export_image(g_ui.store, card_name, raw.data(), raw.size(), &sz);
    if (r != SL_MEMCARD_READY)
        return to_sl_result(r);
    return write_host_bytes(path, raw.data(), sz);
}

sl_result export_gci_to_path(const char* card_name, uint32_t file_no, const char* raw_path) {
    char path[SL_FS_PATH_SIZE];
    if (!g_ui.store.id || !card_name || !card_name[0] || !clean_path(raw_path, path))
        return SL_ERROR_INVALID_ARGUMENT;
    size_t sz = 0;
    sl_memcard_result r = sl_memcard_store_get_gci(g_ui.store, card_name, file_no, nullptr, 0, &sz);
    if (r != SL_MEMCARD_READY && !(r == SL_MEMCARD_FATAL_ERROR && sz > 0))
        return to_sl_result(r);
    sonar::ByteBuffer gci;
    if (!gci.resize(sz))
        return SL_ERROR_OUT_OF_MEMORY;
    r = sl_memcard_store_get_gci(g_ui.store, card_name, file_no, gci.data(), gci.size(), &sz);
    if (r != SL_MEMCARD_READY)
        return to_sl_result(r);
    return write_host_bytes(path, gci.data(), sz);
}

void format_dolphin_gci_filename(const sl_card_dir_entry& entry, char (&out)[96]) {
    char clean_name[SL_CARD_NAME_MAX_LEN + 1];
    size_t n = 0;
    for (size_t i = 0; i < SL_CARD_NAME_MAX_LEN && entry.file_name[i] != '\0'; ++i) {
        const unsigned char c = entry.file_name[i];
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|' ||
            c < 0x20 || c >= 0x7F)
            clean_name[n++] = '_';
        else
            clean_name[n++] = static_cast<char>(c);
    }
    clean_name[n] = '\0';
    if (n == 0)
        std::snprintf(clean_name, sizeof clean_name, "save");
    std::snprintf(out, sizeof out, "%.2s-%.4s-%s.gci", reinterpret_cast<const char*>(entry.maker_code),
                  reinterpret_cast<const char*>(entry.game_code), clean_name);
}

sl_result export_card_to_gci_folder(const char* card_name, const char* raw_dir, uint32_t* out_count) {
    if (out_count)
        *out_count = 0;
    char dir[SL_FS_PATH_SIZE];
    if (!g_ui.store.id || !card_name || !card_name[0] || !clean_path(raw_dir, dir))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!is_vfs_path(dir)) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(dir), ec);
    }
    struct ExportCtx {
        const char* dir;
        uint32_t exported = 0;
        sl_result err = SL_OK;
    } ctx{dir, 0, SL_OK};
    const sl_memcard_result r = sl_memcard_store_files(
        g_ui.store, card_name,
        [](void* user, uint32_t, const sl_card_dir_entry* entry, const void* gci, size_t size) -> int {
            auto* c = static_cast<ExportCtx*>(user);
            char fname[96];
            format_dolphin_gci_filename(*entry, fname);
            char full[SL_FS_PATH_SIZE];
            if (is_vfs_path(c->dir)) {
                const size_t len = std::strlen(c->dir);
                const bool slash = len > 0 && (c->dir[len - 1] == '/' || c->dir[len - 1] == ':');
                std::snprintf(full, sizeof full, "%s%s%s", c->dir, slash ? "" : "/", fname);
            } else {
                const std::string joined = (std::filesystem::path(c->dir) / fname).string();
                std::snprintf(full, sizeof full, "%s", joined.c_str());
            }
            const sl_result wr = write_host_bytes(full, gci, size);
            if (wr != SL_OK) {
                c->err = wr;
                return 1;
            }
            ++c->exported;
            return 0;
        },
        &ctx);
    if (r != SL_MEMCARD_READY)
        return to_sl_result(r);
    if (ctx.err != SL_OK)
        return ctx.err;
    if (ctx.exported == 0)
        return SL_ERROR_NOT_FOUND;
    if (out_count)
        *out_count = ctx.exported;
    return SL_OK;
}

sl_result set_slot_card(uint32_t slot, const char* card_name) {
    if (slot >= 2)
        return SL_ERROR_INVALID_ARGUMENT;
    const char* key = slot == 0 ? "kit.card.slot_a" : "kit.card.slot_b";
    if (const sl_setting s = sl_settings_find(key); s.id)
        return sl_settings_set_string(s, card_name ? card_name : "");
    sl_memcard_eject(slot);
    if (!card_name || !card_name[0])
        return SL_OK;
    sl_memcard_card_desc desc{};
    desc.name = card_name;
    return sl_memcard_insert(slot, &desc);
}

sl_result create_card(const char* card_name, uint32_t size_mbits) {
    if (!g_ui.store.id || !card_name || !sl_memcard_store_valid_name(card_name))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_card_format_desc fmt{};
    fmt.size_mbits = static_cast<uint16_t>(size_mbits ? size_mbits : 16);
    sl_memcard_store_new_serial(card_name, 0, fmt.serial);
    return to_sl_result(sl_memcard_store_create(g_ui.store, card_name, &fmt, 0));
}

void extract_title(const sl_card_dir_entry& entry, const uint8_t* gci, size_t gci_size, char* out, size_t cap) {
    out[0] = '\0';
    if (entry.comment_address != SL_CARD_ADDRESS_NONE &&
        SL_CARD_GCI_HEADER_SIZE + entry.comment_address + 64 <= gci_size) {
        const uint8_t* c = gci + SL_CARD_GCI_HEADER_SIZE + entry.comment_address;
        size_t n = 0;
        for (int line = 0; line < 2; ++line) {
            const uint8_t* p = c + line * 32;
            size_t len = 0;
            while (len < 32 && p[len] != '\0')
                ++len;
            while (len > 0 && p[len - 1] == ' ')
                --len;
            if (len == 0)
                continue;
            if (n > 0 && n + 3 < cap) {
                out[n++] = ' ';
                out[n++] = '-';
                out[n++] = ' ';
            }
            for (size_t i = 0; i < len && n + 1 < cap; ++i)
                out[n++] = (p[i] >= 0x20 && p[i] < 0x7F) ? static_cast<char>(p[i]) : '?';
        }
        out[n] = '\0';
    }
}

sl_result remove_file(const char* card_name, uint32_t file_no) {
    if (!g_ui.store.id || !card_name)
        return SL_ERROR_INVALID_ARGUMENT;
    return to_sl_result(sonar::card::remove_file_with_reload(g_ui.store, card_name, file_no));
}

void refresh_snapshots() {
    g_ui.snapshot_count = 0;
    g_ui.pending_restore = -1;
    if (!g_ui.store.id || g_ui.selected_card < 0 || static_cast<uint32_t>(g_ui.selected_card) >= g_ui.card_count)
        return;
    const char* card_name = g_ui.cards[g_ui.selected_card].name;

    struct RawBackup {
        uint32_t file_no;
        uint32_t copy;
        int64_t saved_at_unix_ms;
        char save_name[SL_SAVE_NAME_MAX_LEN + 1];
        char label[96];
    };
    std::vector<RawBackup> all;
    for (uint32_t i = 0; i < g_ui.file_count; ++i) {
        const CardFile& f = g_ui.files[i];
        char save_name[SL_SAVE_NAME_MAX_LEN + 1];
        sonar::card::file_save_name(card_name, f.file_no, save_name);
        struct Collect {
            const CardFile* file;
            const char* save_name;
            std::vector<RawBackup>* out;
        } ctx{&f, save_name, &all};
        (void)sl_save_list_backups(
            g_ui.store, save_name,
            [](void* user, const sl_save_backup_info* info) -> int {
                const auto* c = static_cast<const Collect*>(user);
                if (!info || !info->valid)
                    return 0;
                RawBackup bk{};
                bk.file_no = c->file->file_no;
                bk.copy = info->copy;
                bk.saved_at_unix_ms = info->saved_at_unix_ms;
                copy_text(bk.save_name, c->save_name);
                copy_text(bk.label, c->file->file_name[0] ? c->file->file_name : c->file->title);
                c->out->push_back(bk);
                return 0;
            },
            &ctx);
    }

    std::sort(all.begin(), all.end(), [](const RawBackup& a, const RawBackup& b) {
        if (a.saved_at_unix_ms != b.saved_at_unix_ms)
            return a.saved_at_unix_ms > b.saved_at_unix_ms;
        if (a.copy != b.copy)
            return a.copy < b.copy;
        return a.file_no < b.file_no;
    });

    // Group backups saved within snapshot_window_ms (at most one copy per file_no per snapshot) so paired files like
    // PSO_SYSTEM + PSO_CHARACTER + PSO_GUILDCARD restore together in sync.
    for (const RawBackup& bk : all) {
        int target = -1;
        for (uint32_t s = 0; s < g_ui.snapshot_count; ++s) {
            CardSnapshot& snap = g_ui.snapshots[s];
            if (snap.file_count >= max_snapshot_files)
                continue;
            const int64_t diff = snap.saved_at_unix_ms >= bk.saved_at_unix_ms
                                     ? snap.saved_at_unix_ms - bk.saved_at_unix_ms
                                     : bk.saved_at_unix_ms - snap.saved_at_unix_ms;
            if (diff > snapshot_window_ms)
                continue;
            bool has_file = false;
            for (uint32_t k = 0; k < snap.file_count; ++k)
                if (snap.files[k].file_no == bk.file_no) {
                    has_file = true;
                    break;
                }
            if (!has_file) {
                target = static_cast<int>(s);
                break;
            }
        }
        if (target < 0) {
            if (g_ui.snapshot_count >= max_snapshots)
                continue;
            target = static_cast<int>(g_ui.snapshot_count++);
            g_ui.snapshots[target] = CardSnapshot{};
            g_ui.snapshots[target].saved_at_unix_ms = bk.saved_at_unix_ms;
        }
        CardSnapshot& snap = g_ui.snapshots[target];
        SnapshotFile& sf = snap.files[snap.file_count++];
        sf.file_no = bk.file_no;
        sf.copy = bk.copy;
        copy_text(sf.save_name, bk.save_name);
        copy_text(sf.label, bk.label);
    }

    for (uint32_t s = 0; s < g_ui.snapshot_count; ++s) {
        CardSnapshot& snap = g_ui.snapshots[s];
        char summary[sizeof snap.summary] = {};
        size_t pos = 0;
        for (uint32_t k = 0; k < snap.file_count; ++k) {
            if (k > 0 && pos + 2 < sizeof summary) {
                summary[pos++] = ',';
                summary[pos++] = ' ';
                summary[pos] = '\0';
            }
            const int wrote = std::snprintf(summary + pos, sizeof summary - pos, "%s", snap.files[k].label);
            if (wrote > 0)
                pos = std::min(sizeof summary - 1, pos + static_cast<size_t>(wrote));
        }
        std::memcpy(snap.summary, summary, sizeof snap.summary);
    }
}

void refresh_files() {
    g_ui.file_count = 0;
    g_ui.pending_delete_file = -1;
    if (!g_ui.store.id || g_ui.selected_card < 0 || static_cast<uint32_t>(g_ui.selected_card) >= g_ui.card_count)
        return;
    struct Collect {
        CardFile* out;
        uint32_t cap;
        uint32_t total = 0;
    } ctx{g_ui.files, max_card_files, 0};
    (void)sl_memcard_store_files(
        g_ui.store, g_ui.cards[g_ui.selected_card].name,
        [](void* user, uint32_t file_no, const sl_card_dir_entry* entry, const void* gci, size_t size) -> int {
            auto* c = static_cast<Collect*>(user);
            if (c->total < c->cap) {
                CardFile f{};
                f.file_no = file_no;
                std::snprintf(f.game_code, sizeof f.game_code, "%.4s%.2s",
                              reinterpret_cast<const char*>(entry->game_code),
                              reinterpret_cast<const char*>(entry->maker_code));
                size_t fn_len = 0;
                while (fn_len < SL_CARD_NAME_MAX_LEN && entry->file_name[fn_len] != '\0')
                    ++fn_len;
                if (fn_len >= sizeof f.file_name)
                    fn_len = sizeof f.file_name - 1;
                std::memcpy(f.file_name, entry->file_name, fn_len);
                f.file_name[fn_len] = '\0';
                extract_title(*entry, static_cast<const uint8_t*>(gci), size, f.title, sizeof f.title);
                f.blocks = entry->block_count;
                c->out[c->total++] = f;
            }
            return 0;
        },
        &ctx);
    g_ui.file_count = ctx.total;
    if (g_ui.selected_card >= 0 && static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count)
        std::snprintf(g_ui.fallback_export_path, sizeof g_ui.fallback_export_path, "user:saves/%s.raw",
                      g_ui.cards[g_ui.selected_card].name);
    refresh_snapshots();
}

void refresh_cards() {
    char prev_sel[64] = {};
    if (g_ui.selected_card >= 0 && static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count)
        copy_text(prev_sel, g_ui.cards[g_ui.selected_card].name);
    g_ui.card_count = 0;
    g_ui.file_count = 0;
    g_ui.selected_card = -1;
    g_ui.seen_generation = sonar::card::store_generation();
    (void)get_slot_name(0, g_ui.seen_slot_a);
    (void)get_slot_name(1, g_ui.seen_slot_b);
    if (!g_ui.store.id)
        return;

    struct Collect {
        CardEntry* out;
        uint32_t cap;
        uint32_t total = 0;
    } ctx{g_ui.cards, max_cards, 0};
    (void)sl_memcard_store_cards(
        g_ui.store,
        [](void* user, const char* card) -> int {
            auto* c = static_cast<Collect*>(user);
            if (c->total < c->cap) {
                CardEntry entry{};
                std::snprintf(entry.name, sizeof entry.name, "%s", card);
                sl_card_image_info info{};
                if (sl_memcard_store_info(g_ui.store, card, &info) == SL_MEMCARD_READY) {
                    entry.total_blocks = info.blocks;
                    entry.free_blocks = info.free_blocks;
                    entry.file_count = info.file_count;
                }
                entry.inserted_slot = slot_of_card(card);
                c->out[c->total++] = entry;
            }
            return 0;
        },
        &ctx);
    g_ui.card_count = ctx.total;
    for (uint32_t i = 0; i < g_ui.card_count; ++i)
        if (prev_sel[0] && std::strcmp(g_ui.cards[i].name, prev_sel) == 0)
            g_ui.selected_card = static_cast<int>(i);
    if (g_ui.selected_card < 0 && g_ui.card_count > 0)
        g_ui.selected_card = 0;
    refresh_files();
}

void select_card_by_name(const char* name) {
    if (!name || !name[0])
        return;
    for (uint32_t i = 0; i < g_ui.card_count; ++i)
        if (std::strcmp(g_ui.cards[i].name, name) == 0) {
            g_ui.selected_card = static_cast<int>(i);
            refresh_files();
            return;
        }
}

void sync_state(int opened) {
    char slot_a[64] = {}, slot_b[64] = {};
    (void)get_slot_name(0, slot_a);
    (void)get_slot_name(1, slot_b);
    const uint64_t gen = sonar::card::store_generation();
    if (opened || gen != g_ui.seen_generation || std::strcmp(slot_a, g_ui.seen_slot_a) != 0 ||
        std::strcmp(slot_b, g_ui.seen_slot_b) != 0)
        refresh_cards();
}

// Top section (SL_UI_SECTION_BEFORE | SL_UI_SECTION_REPLACE, order 0):
// Active slots + Reload to Title + Memory Cards table + clean Import/Create buttons.
void write_top_section(void*, sl_ui_writer* w, int opened) {
    sync_state(opened);
    char slot_a[64] = {}, slot_b[64] = {};
    const bool has_a = get_slot_name(0, slot_a);
    const bool has_b = get_slot_name(1, slot_b);

    sl_ui_write_section(w, "Memory cards");
    sl_ui_write_leaf(w, "div", "mc-slot-a", "row first");
    sl_ui_write_markup(w, "<div class=\"lbl\"><span class=\"name\">Slot A</span>");
    if (has_a) {
        sl_ui_write_markup(w, "<span class=\"tag good\">");
        sl_ui_write_text(w, slot_a);
        sl_ui_write_markup(w, "</span>");
    } else {
        sl_ui_write_markup(w, "<span class=\"note\">Empty</span>");
    }
    sl_ui_write_markup(w, "</div><div class=\"ctl\">");
    if (has_a)
        sl_ui_write_inline_button(w, "mc-ej-0", "Eject", "0:", nullptr);
    sl_ui_write_markup(w, "</div>");

    sl_ui_write_leaf(w, "div", "mc-slot-b", "row");
    sl_ui_write_markup(w, "<div class=\"lbl\"><span class=\"name\">Slot B</span>");
    if (has_b) {
        sl_ui_write_markup(w, "<span class=\"tag accent\">");
        sl_ui_write_text(w, slot_b);
        sl_ui_write_markup(w, "</span>");
    } else {
        sl_ui_write_markup(w, "<span class=\"note\">Empty</span>");
    }
    sl_ui_write_markup(w, "</div><div class=\"ctl\">");
    if (has_b)
        sl_ui_write_inline_button(w, "mc-ej-1", "Eject", "1:", nullptr);
    sl_ui_write_markup(w, "</div>");

    if (g_reset_fn) {
        sl_ui_write_leaf(w, "div", "mc-reload-row", "row");
        sl_ui_write_markup(w, "<div class=\"lbl\"><span class=\"name\">Reload save</span><span class=\"note\">");
        sl_ui_write_text(w, g_ui.reload_ready ? "Card updated — return to Title without saving to load it"
                                              : "Return to Title without saving over the memory card");
        sl_ui_write_markup(w, "</span></div><div class=\"ctl\">");
        sl_ui_write_inline_button(w, "mc-reset-btn", "Reload to Title", "", g_ui.reload_ready ? "primary" : nullptr);
        sl_ui_write_markup(w, "</div>");
    }
    sl_ui_write_section_close(w);

    sl_ui_write_open(w, "div", "mc-list", "section");
    if (g_ui.card_count == 0) {
        sl_ui_write_leaf(w, "div", "mc-empty", "lines");
        sl_ui_write_markup(
            w,
            "<div class=\"line\">No memory cards yet. Import a Dolphin GCI folder or .raw card, or create one.</div>");
    } else {
        sl_ui_write_open(w, "div", "mc-list-box", "box");
        sl_ui_write_open(w, "table", "mc-table", "t");
        sl_ui_write_leaf(w, "tr", "mc-head", nullptr);
        sl_ui_write_markup(w, "<th>Card</th><th class=\"n\">Files</th><th class=\"n\">Free</th><th>Actions</th>");
        char id[32], val[32], nums[96];
        for (uint32_t i = 0; i < g_ui.card_count; ++i) {
            const CardEntry& c = g_ui.cards[i];
            std::snprintf(id, sizeof id, "mc-c%u", i);
            std::snprintf(val, sizeof val, "%u", i);
            sl_ui_write_stop(w, "tr", id, static_cast<int>(i) == g_ui.selected_card ? "pick sel" : "pick", val);
            sl_ui_write_markup(w, "<td><b>");
            sl_ui_write_text(w, c.name);
            sl_ui_write_markup(w, "</b>");
            if (c.inserted_slot == 0)
                sl_ui_write_markup(w, " <span class=\"tag good\">Slot A</span>");
            else if (c.inserted_slot == 1)
                sl_ui_write_markup(w, " <span class=\"tag accent\">Slot B</span>");
            std::snprintf(nums, sizeof nums,
                          "</td><td class=\"n\">%u</td><td class=\"n\">%u/%u</td><td><span class=\"btns\">",
                          c.file_count, c.free_blocks, c.total_blocks);
            sl_ui_write_markup(w, nums);
            std::snprintf(id, sizeof id, "mc-sa-%u", i);
            std::snprintf(val, sizeof val, "0:%u", i);
            sl_ui_write_inline_button(w, id, "Slot A", val, c.inserted_slot == 0 ? "active" : nullptr);
            std::snprintf(id, sizeof id, "mc-sb-%u", i);
            std::snprintf(val, sizeof val, "1:%u", i);
            sl_ui_write_inline_button(w, id, "Slot B", val, c.inserted_slot == 1 ? "active" : nullptr);
            std::snprintf(id, sizeof id, "mc-expc-%u", i);
            std::snprintf(val, sizeof val, "%u", i);
            sl_ui_write_inline_button(w, id, "Export .raw", val, nullptr);
            std::snprintf(id, sizeof id, "mc-expf-%u", i);
            std::snprintf(val, sizeof val, "%u", i);
            sl_ui_write_inline_button(w, id, "Export GCI", val, nullptr);
            sl_ui_write_markup(w, "</span></td>");
        }
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }

    if (sl_window_has_file_dialog()) {
        sl_ui_write_open(w, "div", "mc-actions", "btns");
        sl_ui_write_stop(w, "div", "mc-browse-file", "btn primary", "");
        sl_ui_write_text(w, "Import File (.raw / .gci)\xE2\x80\xA6");
        sl_ui_write_stop(w, "div", "mc-browse-folder", "btn", "");
        sl_ui_write_text(w, "Import Dolphin GCI Folder\xE2\x80\xA6");
        sl_ui_write_stop(w, "div", "mc-create-btn", "btn", "");
        sl_ui_write_text(w, "New Empty Card");
        sl_ui_write_close(w);
    } else {
        sl_ui_write_open(w, "div", "mc-fallback-rows", "rows");
        sl_ui_write_field(w, "mc-imp-path", "Import (.raw / .gci / folder)", g_ui.fallback_import_path);
        sl_ui_write_field(w, "mc-exp-path", "Export path (.raw)", g_ui.fallback_export_path);
        sl_ui_write_close(w);
        sl_ui_write_open(w, "div", "mc-actions", "btns");
        sl_ui_write_stop(w, "div", "mc-imp-btn", "btn primary", "");
        sl_ui_write_text(w, "Import as New Card");
        sl_ui_write_stop(w, "div", "mc-create-btn", "btn", "");
        sl_ui_write_text(w, "New Empty Card");
        sl_ui_write_close(w);
    }
    sl_ui_write_close(w);
}

// Bottom section (after port-specific sections such as PSO Characters):
// Grouped Recent Backups (snapshot restore) + Files on selected card (Export .gci / confirmed Delete).
void write_bottom_section(void*, sl_ui_writer* w, int opened) {
    sync_state(opened);
    if (g_ui.selected_card < 0 || static_cast<uint32_t>(g_ui.selected_card) >= g_ui.card_count)
        return;
    const CardEntry& sel = g_ui.cards[g_ui.selected_card];

    // Recent backup snapshots.
    sl_ui_write_open(w, "div", "mc-backups", "section");
    sl_ui_write_leaf(w, "h2", nullptr, nullptr);
    sl_ui_write_text(w, "Recent backups on ");
    sl_ui_write_text(w, sel.name);
    if (g_ui.pending_restore >= 0 && static_cast<uint32_t>(g_ui.pending_restore) < g_ui.snapshot_count) {
        const CardSnapshot& snap = g_ui.snapshots[g_ui.pending_restore];
        char when[64], ask[320];
        format_time(when, sizeof when, snap.saved_at_unix_ms);
        std::snprintf(ask, sizeof ask,
                      "Restore backup from %.32s (%u file%s: %.80s) onto \"%.48s\"? Current files stay as backup #1.",
                      when, static_cast<unsigned>(snap.file_count), snap.file_count == 1 ? "" : "s", snap.summary,
                      sel.name);
        sl_ui_write_open(w, "div", "mc-rst-confirm", "confirm");
        sl_ui_write_leaf(w, "p", "mc-rst-ask", nullptr);
        sl_ui_write_text(w, ask);
        sl_ui_write_open(w, "div", "mc-rst-btns", "btns");
        sl_ui_write_stop(w, "div", "mc-rst-yes", "btn primary", "");
        sl_ui_write_text(w, "Restore & Reload");
        sl_ui_write_stop(w, "div", "mc-rst-no", "btn", "");
        sl_ui_write_text(w, "Cancel");
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }
    if (g_ui.snapshot_count == 0) {
        sl_ui_write_leaf(w, "div", "mc-bk-empty", "lines");
        sl_ui_write_markup(
            w,
            "<div class=\"line\">No earlier backups yet. Automatic snapshots are kept whenever the game saves.</div>");
    } else {
        sl_ui_write_open(w, "div", "mc-bk-box", "box");
        sl_ui_write_open(w, "table", "mc-bk-t", "t");
        sl_ui_write_leaf(w, "tr", "mc-bk-h", nullptr);
        sl_ui_write_markup(w, "<th>Saved</th><th>Files</th><th>Action</th>");
        char id[32], val[16], when[64];
        for (uint32_t i = 0; i < g_ui.snapshot_count; ++i) {
            const CardSnapshot& snap = g_ui.snapshots[i];
            format_time(when, sizeof when, snap.saved_at_unix_ms);
            std::snprintf(id, sizeof id, "mc-bk-r%u", i);
            sl_ui_write_leaf(w, "tr", id, nullptr);
            sl_ui_write_markup(w, "<td class=\"m\">");
            sl_ui_write_text(w, when);
            sl_ui_write_markup(w, "</td><td>");
            sl_ui_write_text(w, snap.summary);
            sl_ui_write_markup(w, "</td><td><span class=\"btns\">");
            std::snprintf(id, sizeof id, "mc-rst-%u", i);
            std::snprintf(val, sizeof val, "%u", i);
            sl_ui_write_inline_button(w, id, "Restore & Reload", val, nullptr);
            sl_ui_write_markup(w, "</span></td>");
        }
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }
    sl_ui_write_close(w);

    // Files on selected card.
    sl_ui_write_open(w, "div", "mc-files", "section");
    sl_ui_write_leaf(w, "h2", nullptr, nullptr);
    sl_ui_write_text(w, "Files on ");
    sl_ui_write_text(w, sel.name);
    if (g_ui.pending_delete_file >= 0 && static_cast<uint32_t>(g_ui.pending_delete_file) < g_ui.file_count) {
        const CardFile& f = g_ui.files[g_ui.pending_delete_file];
        char ask[256];
        std::snprintf(ask, sizeof ask,
                      "Delete \"%s\" from \"%s\"? This removes the file and its automatic backups permanently.",
                      f.file_name[0] ? f.file_name : f.title, sel.name);
        sl_ui_write_open(w, "div", "mc-del-confirm", "confirm");
        sl_ui_write_leaf(w, "p", "mc-del-ask", nullptr);
        sl_ui_write_text(w, ask);
        sl_ui_write_open(w, "div", "mc-del-btns", "btns");
        sl_ui_write_stop(w, "div", "mc-del-yes", "btn danger", "");
        sl_ui_write_text(w, "Delete");
        sl_ui_write_stop(w, "div", "mc-del-no", "btn", "");
        sl_ui_write_text(w, "Cancel");
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }
    if (g_ui.file_count == 0) {
        sl_ui_write_leaf(w, "div", "mc-files-empty", "lines");
        sl_ui_write_markup(w, "<div class=\"line\">This card is empty.</div>");
    } else {
        sl_ui_write_open(w, "div", "mc-files-box", "box");
        sl_ui_write_open(w, "table", "mc-files-t", "t");
        sl_ui_write_leaf(w, "tr", "mc-files-h", nullptr);
        sl_ui_write_markup(w, "<th>Game</th><th>Save File</th><th class=\"n\">Blocks</th><th>Actions</th>");
        char id[32], val[32], cells[64];
        for (uint32_t i = 0; i < g_ui.file_count; ++i) {
            const CardFile& f = g_ui.files[i];
            std::snprintf(id, sizeof id, "mc-f%u", i);
            sl_ui_write_leaf(w, "tr", id, nullptr);
            sl_ui_write_markup(w, "<td class=\"m\">");
            sl_ui_write_text(w, f.game_code);
            sl_ui_write_markup(w, "</td><td>");
            sl_ui_write_text(w, f.title[0] ? f.title : f.file_name);
            std::snprintf(cells, sizeof cells, "</td><td class=\"n\">%u</td><td><span class=\"btns\">", f.blocks);
            sl_ui_write_markup(w, cells);
            std::snprintf(id, sizeof id, "mc-expgci-%u", i);
            std::snprintf(val, sizeof val, "%u", f.file_no);
            sl_ui_write_inline_button(w, id, "Export .gci", val, nullptr);
            std::snprintf(id, sizeof id, "mc-del-%u", i);
            std::snprintf(val, sizeof val, "%u", i);
            sl_ui_write_inline_button(w, id, "Delete", val, "danger");
            sl_ui_write_markup(w, "</span></td>");
        }
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }
    sl_ui_write_close(w);
}

void finish_import_from_path(const char* path) {
    char card_name[64] = {};
    uint32_t count = 0;
    const sl_result r = import_source_as_new_card(path, card_name, &count);
    char msg[160];
    if (r == SL_OK) {
        std::snprintf(msg, sizeof msg, "Imported %u file%s as new card \"%s\" (existing cards untouched)",
                      static_cast<unsigned>(count), count == 1 ? "" : "s", card_name);
        refresh_cards();
        select_card_by_name(card_name);
    } else {
        std::snprintf(msg, sizeof msg, "Import failed: %s", sl_result_string(r));
    }
    (void)sl_ui_notify(msg, r != SL_OK);
}

void on_browse_import_done(void* user, sl_file_dialog_status status, const char* path) {
    const auto gen = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (gen != g_ui_generation || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        (void)sl_ui_notify("Could not pick memory card or save folder", 1);
        return;
    }
    finish_import_from_path(path);
}

void on_export_dialog_done(void* user, sl_file_dialog_status status, const char* path) {
    const auto gen = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (gen != g_ui_generation || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        (void)sl_ui_notify("Could not pick export destination", 1);
        return;
    }
    char msg[160];
    if (g_ui.pending_export_kind == ExportKind::gci_folder) {
        uint32_t count = 0;
        const sl_result wr = export_card_to_gci_folder(g_ui.pending_export_card, path, &count);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported %u .gci file%s from %s", static_cast<unsigned>(count),
                          count == 1 ? "" : "s", g_ui.pending_export_card);
        else
            std::snprintf(msg, sizeof msg, "Export GCI folder failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
        return;
    }

    char out_path[SL_FS_PATH_SIZE];
    std::string_view sv(path);
    const size_t sep = sv.find_last_of("/\\:");
    const std::string_view base = sep == std::string_view::npos ? sv : sv.substr(sep + 1);
    const char* ext = g_ui.pending_export_kind == ExportKind::gci_file ? ".gci" : ".raw";
    if (base.find('.') == std::string_view::npos)
        std::snprintf(out_path, sizeof out_path, "%s%s", path, ext);
    else
        copy_text(out_path, path);

    if (g_ui.pending_export_kind == ExportKind::gci_file) {
        const sl_result wr = export_gci_to_path(g_ui.pending_export_card, g_ui.pending_export_file_no, out_path);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported .gci from %s", g_ui.pending_export_card);
        else
            std::snprintf(msg, sizeof msg, "Export .gci failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
    } else {
        const sl_result wr = export_card_to_path(g_ui.pending_export_card, out_path);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported %s (.raw)", g_ui.pending_export_card);
        else
            std::snprintf(msg, sizeof msg, "Export card failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
    }
}

void on_drop_inspect(void*, const char* path, int is_directory, sl_ui_drop_offer* offer) {
    if (!g_ui.store.id || !path || !path[0] || !offer)
        return;
    if (is_directory) {
        std::vector<CollectedGci> items;
        collect_gci_folder(std::filesystem::path(path), nullptr, items);
        if (items.empty())
            return;
        std::snprintf(g_ui.drop_summary, sizeof g_ui.drop_summary,
                      "Dolphin / GameCube GCI folder (%u save file%s). Your existing PC cards will not be overwritten.",
                      static_cast<unsigned>(items.size()), items.size() == 1 ? "" : "s");
        offer->summary = g_ui.drop_summary;
        offer->options[0] = {"import-new-card", "Import Folder as New Memory Card", 1};
        offer->option_count = 1;
        return;
    }

    const std::string_view sv(path);
    const bool is_image = is_image_ext(sv);
    const bool is_save = is_savefile_ext(sv);
    if (!is_image && !is_save)
        return;
    sonar::ByteBuffer bytes;
    if (read_bytes(path, bytes) != SL_OK || bytes.empty())
        return;
    if (is_save) {
        sl_card_dir_entry dir{};
        size_t off = 0;
        if (sl_card_savefile_read(bytes.data(), bytes.size(), &dir, &off) != SL_CARD_OK)
            return;
        uint8_t game_filter[6];
        std::memcpy(game_filter, dir.game_code, 4);
        std::memcpy(game_filter + 4, dir.maker_code, 2);
        std::vector<CollectedGci> siblings;
        collect_gci_folder(std::filesystem::path(path).parent_path(), game_filter, siblings);
        if (siblings.size() > 1) {
            std::snprintf(g_ui.drop_summary, sizeof g_ui.drop_summary,
                          "Found %u GameCube save files for %.4s in this folder. Importing brings them in together as "
                          "a new card without touching existing PC cards.",
                          static_cast<unsigned>(siblings.size()), reinterpret_cast<const char*>(dir.game_code));
            offer->summary = g_ui.drop_summary;
            offer->options[0] = {"import-new-card", "Import Full Game Save Set as New Card", 1};
        } else {
            offer->summary =
                "GameCube standalone save file (.gci/.gcs/.sav). Your existing PC cards will not be modified.";
            offer->options[0] = {"import-new-card", "Import into New Memory Card", 1};
        }
        offer->option_count = 1;
        return;
    }

    sl_card_image* img = nullptr;
    if (sl_card_image_open(bytes.data(), bytes.size(), &img) != SL_CARD_OK || !img)
        return;
    sl_card_image_close(img);
    offer->summary = "GameCube memory card image (.raw/.gcp). Your existing PC cards will not be overwritten.";
    offer->options[0] = {"import-new-card", "Import as New Memory Card", 1};
    offer->option_count = 1;
}

void on_drop_invoke(void*, const char* path, const char* option_id) {
    if (!g_ui.store.id || !path || !path[0] || !option_id)
        return;
    const sl_ui_page saves = sl_ui_find_page("Saves");
    if (saves.id)
        (void)sl_ui_select_page(saves);
    if (std::strcmp(option_id, "import-new-card") == 0)
        finish_import_from_path(path);
}

void on_field(void*, const char* id, const char* text) {
    if (std::strcmp(id, "mc-imp-path") == 0)
        copy_text(g_ui.fallback_import_path, text);
    else if (std::strcmp(id, "mc-exp-path") == 0)
        copy_text(g_ui.fallback_export_path, text);
}

void start_export_card(const char* card_name, ExportKind kind) {
    if (!card_name || !card_name[0])
        return;
    char msg[160];
    if (!sl_window_has_file_dialog()) {
        if (kind == ExportKind::gci_folder) {
            char dir[SL_FS_PATH_SIZE];
            std::snprintf(dir, sizeof dir, "user:saves/%s-gci", card_name);
            uint32_t count = 0;
            const sl_result wr = export_card_to_gci_folder(card_name, dir, &count);
            if (wr == SL_OK)
                std::snprintf(msg, sizeof msg, "Exported %u .gci file%s to %.90s", static_cast<unsigned>(count),
                              count == 1 ? "" : "s", dir);
            else
                std::snprintf(msg, sizeof msg, "Export GCI folder failed: %s", sl_result_string(wr));
            (void)sl_ui_notify(msg, wr != SL_OK);
            return;
        }
        char path[SL_FS_PATH_SIZE];
        if (g_ui.fallback_export_path[0])
            copy_text(path, g_ui.fallback_export_path);
        else
            std::snprintf(path, sizeof path, "user:saves/%s.raw", card_name);
        const sl_result wr = export_card_to_path(card_name, path);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported %.48s to %.90s", card_name, path);
        else
            std::snprintf(msg, sizeof msg, "Export card failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
        return;
    }

    copy_text(g_ui.pending_export_card, card_name);
    g_ui.pending_export_kind = kind;
    sl_file_dialog_desc desc{};
    char def_loc[SL_FS_PATH_SIZE];
    if (kind == ExportKind::gci_folder) {
        desc.kind = SL_FILE_DIALOG_OPEN_FOLDER;
        desc.title = "Select Folder for GameCube .gci Export";
        desc.default_location = "user:saves/";
        desc.accept_label = "Export Here";
    } else {
        static constexpr sl_file_dialog_filter filters[] = {
            {"GameCube Memory Card (*.raw)", "raw"},
            {"All Files", "*"},
        };
        std::snprintf(def_loc, sizeof def_loc, "user:saves/%s.raw", g_ui.pending_export_card);
        desc.kind = SL_FILE_DIALOG_SAVE_FILE;
        desc.title = "Export GameCube Memory Card (.raw)";
        desc.default_location = def_loc;
        desc.accept_label = "Export";
        desc.filters = filters;
        desc.filter_count = 2;
    }
    const sl_result r = sl_window_open_file_dialog(sl_window{0}, &desc, on_export_dialog_done,
                                                   reinterpret_cast<void*>(static_cast<uintptr_t>(g_ui_generation)));
    if (r != SL_OK)
        (void)sl_ui_notify(r == SL_ERROR_BUSY ? "Close the open file dialog first" : "Native file picker unavailable",
                           1);
}

void on_act(void*, const char* id, const char* value) {
    char msg[160];
    if (std::strcmp(id, "mc-reset-btn") == 0 && g_reset_fn) {
        g_ui.reload_ready = false;
        g_reset_fn(g_reset_user);
        (void)sl_ui_hide();
        (void)sl_ui_notify("Reloading to Title Screen without saving", 0);
        return;
    }
    if (std::strncmp(id, "mc-expc-", 8) == 0 && value) {
        const unsigned long idx = std::strtoul(value, nullptr, 10);
        if (idx < g_ui.card_count)
            start_export_card(g_ui.cards[idx].name, ExportKind::raw_card);
        return;
    }
    if (std::strncmp(id, "mc-expf-", 8) == 0 && value) {
        const unsigned long idx = std::strtoul(value, nullptr, 10);
        if (idx < g_ui.card_count)
            start_export_card(g_ui.cards[idx].name, ExportKind::gci_folder);
        return;
    }
    if (std::strcmp(id, "mc-rst-no") == 0) {
        g_ui.pending_restore = -1;
        return;
    }
    if (std::strcmp(id, "mc-rst-yes") == 0 && g_ui.pending_restore >= 0 &&
        static_cast<uint32_t>(g_ui.pending_restore) < g_ui.snapshot_count && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const CardSnapshot snap = g_ui.snapshots[g_ui.pending_restore];
        const char* card_name = g_ui.cards[g_ui.selected_card].name;
        uint32_t restored = 0;
        sl_result last_err = SL_OK;
        for (uint32_t k = 0; k < snap.file_count; ++k) {
            const sl_result r = sl_save_restore_backup(g_ui.store, snap.files[k].save_name, snap.files[k].copy);
            if (r == SL_OK)
                ++restored;
            else
                last_err = r;
        }
        if (restored > 0) {
            (void)sl_memcard_reload_card(g_ui.store, card_name);
            sonar::card::bump_store_generation();
            if (slot_of_card(card_name) >= 0)
                g_ui.reload_ready = true;
            std::snprintf(msg, sizeof msg, "Restored %u file%s & reloaded %.48s — click Reload to Title",
                          static_cast<unsigned>(restored), restored == 1 ? "" : "s", card_name);
        } else {
            std::snprintf(msg, sizeof msg, "Restore failed: %s", sl_result_string(last_err));
        }
        g_ui.pending_restore = -1;
        (void)sl_ui_notify(msg, restored == 0);
        refresh_cards();
        return;
    }
    if (std::strncmp(id, "mc-rst-", 7) == 0 && value) {
        const unsigned long idx = std::strtoul(value, nullptr, 10);
        if (idx < g_ui.snapshot_count)
            g_ui.pending_restore = static_cast<int>(idx);
        return;
    }
    if (std::strcmp(id, "mc-del-no") == 0) {
        g_ui.pending_delete_file = -1;
        return;
    }
    if (std::strcmp(id, "mc-del-yes") == 0 && g_ui.pending_delete_file >= 0 &&
        static_cast<uint32_t>(g_ui.pending_delete_file) < g_ui.file_count && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const CardFile f = g_ui.files[g_ui.pending_delete_file];
        const char* card_name = g_ui.cards[g_ui.selected_card].name;
        const sl_result r = remove_file(card_name, f.file_no);
        if (r == SL_OK && slot_of_card(card_name) >= 0)
            g_ui.reload_ready = true;
        g_ui.pending_delete_file = -1;
        (void)sl_ui_notify(r == SL_OK ? "Removed file from card" : sl_result_string(r), r != SL_OK);
        refresh_cards();
        return;
    }
    if (std::strncmp(id, "mc-del-", 7) == 0 && value) {
        const unsigned long idx = std::strtoul(value, nullptr, 10);
        if (idx < g_ui.file_count)
            g_ui.pending_delete_file = static_cast<int>(idx);
        return;
    }
    if (std::strncmp(id, "mc-c", 4) == 0 && id[4] >= '0' && id[4] <= '9') {
        const long idx = std::strtol(value ? value : "-1", nullptr, 10);
        if (idx >= 0 && static_cast<uint32_t>(idx) < g_ui.card_count) {
            g_ui.selected_card = static_cast<int>(idx);
            refresh_files();
        }
        return;
    }
    if (std::strncmp(id, "mc-ej-", 6) == 0 || std::strncmp(id, "mc-sa-", 6) == 0 ||
        std::strncmp(id, "mc-sb-", 6) == 0) {
        const char* colon = value ? std::strchr(value, ':') : nullptr;
        if (!colon)
            return;
        const uint32_t slot = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        const char* card = nullptr;
        if (colon[1] != '\0') {
            const uint32_t idx = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 10));
            if (idx >= g_ui.card_count)
                return;
            card = g_ui.cards[idx].name;
        }
        const sl_result r = set_slot_card(slot, card);
        if (r == SL_OK) {
            g_ui.reload_ready = true;
            if (card)
                std::snprintf(msg, sizeof msg, "Slot %c: %s — click Reload to Title to load", slot == 0 ? 'A' : 'B',
                              card);
            else
                std::snprintf(msg, sizeof msg, "Ejected Slot %c", slot == 0 ? 'A' : 'B');
        } else {
            std::snprintf(msg, sizeof msg, "Slot change failed: %s", sl_result_string(r));
        }
        (void)sl_ui_notify(msg, r != SL_OK);
        refresh_cards();
        return;
    }
    if (std::strcmp(id, "mc-create-btn") == 0) {
        char name[64];
        suggest_empty_card_name(name);
        const sl_result r = create_card(name, 16);
        if (r == SL_OK) {
            std::snprintf(msg, sizeof msg, "Created empty card \"%s\"", name);
            refresh_cards();
            select_card_by_name(name);
        } else {
            std::snprintf(msg, sizeof msg, "Create failed: %s", sl_result_string(r));
        }
        (void)sl_ui_notify(msg, r != SL_OK);
        return;
    }
    if (std::strcmp(id, "mc-browse-file") == 0) {
        static constexpr sl_file_dialog_filter filters[] = {
            {"GameCube Cards & Saves (*.raw, *.gcp, *.gci, *.gcs, *.sav)", "raw;gcp;gci;gcs;sav"},
            {"Memory Card Images (*.raw, *.gcp)", "raw;gcp"},
            {"Standalone Saves (*.gci, *.gcs, *.sav)", "gci;gcs;sav"},
            {"All Files", "*"},
        };
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FILE;
        desc.title = "Import GameCube Card or Save File";
        desc.default_location = "user:saves/";
        desc.accept_label = "Import";
        desc.filters = filters;
        desc.filter_count = 4;
        const sl_result r =
            sl_window_open_file_dialog(sl_window{0}, &desc, on_browse_import_done,
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(g_ui_generation)));
        if (r != SL_OK)
            (void)sl_ui_notify(
                r == SL_ERROR_BUSY ? "Close the open file dialog first" : "Native file picker unavailable", 1);
        return;
    }
    if (std::strcmp(id, "mc-browse-folder") == 0) {
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FOLDER;
        desc.title = "Select Dolphin GCI Folder (e.g. GC/USA/Card A)";
        desc.default_location = "user:saves/";
        desc.accept_label = "Import Folder";
        const sl_result r =
            sl_window_open_file_dialog(sl_window{0}, &desc, on_browse_import_done,
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(g_ui_generation)));
        if (r != SL_OK)
            (void)sl_ui_notify(
                r == SL_ERROR_BUSY ? "Close the open file dialog first" : "Native file picker unavailable", 1);
        return;
    }
    if (std::strcmp(id, "mc-imp-btn") == 0) {
        if (!g_ui.fallback_import_path[0]) {
            (void)sl_ui_notify("Enter a .raw, .gcp, .gci, or GCI folder path first", 1);
            return;
        }
        finish_import_from_path(g_ui.fallback_import_path);
        return;
    }
    if (std::strncmp(id, "mc-expgci-", 10) == 0 && value && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const uint32_t file_no = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        const char* card_name = g_ui.cards[g_ui.selected_card].name;
        const char* stem = "save";
        for (uint32_t i = 0; i < g_ui.file_count; ++i)
            if (g_ui.files[i].file_no == file_no && g_ui.files[i].file_name[0]) {
                stem = g_ui.files[i].file_name;
                break;
            }
        char def_loc[SL_FS_PATH_SIZE];
        std::snprintf(def_loc, sizeof def_loc, "user:saves/%s.gci", stem);
        if (!sl_window_has_file_dialog()) {
            const sl_result wr = export_gci_to_path(card_name, file_no, def_loc);
            if (wr == SL_OK)
                std::snprintf(msg, sizeof msg, "Exported %.48s to %.90s", stem, def_loc);
            else
                std::snprintf(msg, sizeof msg, "Export .gci failed: %s", sl_result_string(wr));
            (void)sl_ui_notify(msg, wr != SL_OK);
            return;
        }
        static constexpr sl_file_dialog_filter filters[] = {
            {"GameCube Save File (*.gci)", "gci"},
            {"All Files", "*"},
        };
        copy_text(g_ui.pending_export_card, card_name);
        g_ui.pending_export_file_no = file_no;
        g_ui.pending_export_kind = ExportKind::gci_file;
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_SAVE_FILE;
        desc.title = "Export GameCube Save (.gci)";
        desc.default_location = def_loc;
        desc.accept_label = "Export";
        desc.filters = filters;
        desc.filter_count = 2;
        const sl_result r =
            sl_window_open_file_dialog(sl_window{0}, &desc, on_export_dialog_done,
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(g_ui_generation)));
        if (r != SL_OK)
            (void)sl_ui_notify(
                r == SL_ERROR_BUSY ? "Close the open file dialog first" : "Native file picker unavailable", 1);
    }
}

#endif

} // namespace

extern "C" {

void sl_memcard_ui_set_reset_callback(sl_memcard_ui_reset_fn fn, void* user) {
#if defined(SONAR_WITH_UI)
    g_reset_fn = fn;
    g_reset_user = user;
#else
    (void)fn;
    (void)user;
#endif
}

void sl_memcard_ui_set_gci_serial_callback(sl_memcard_ui_gci_serial_fn fn, void* user) {
#if defined(SONAR_WITH_UI)
    g_gci_serial_fn = fn;
    g_gci_serial_user = user;
#else
    (void)fn;
    (void)user;
#endif
}

sl_result sl_memcard_ui_register(sl_save_store store) {
#if defined(SONAR_WITH_UI)
    if (!store.id)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!sl_ui_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    const sl_ui_page saves = sl_ui_find_page("Saves");
    if (!saves.id)
        return SL_ERROR_NOT_INITIALIZED;
    if (g_ui.top_section.id) {
        (void)sl_ui_remove_page_section(g_ui.top_section);
        g_ui.top_section = sl_ui_section{0};
    }
    if (g_ui.bottom_section.id) {
        (void)sl_ui_remove_page_section(g_ui.bottom_section);
        g_ui.bottom_section = sl_ui_section{0};
    }
    if (g_ui.drop_handler.id) {
        (void)sl_ui_remove_drop_handler(g_ui.drop_handler);
        g_ui.drop_handler = sl_ui_drop_handler{0};
    }
    ++g_ui_generation;
    g_ui = CardUiState{};
    g_ui.store = store;
    refresh_cards();

    sl_ui_section_desc top{};
    top.flags = SL_UI_SECTION_BEFORE | SL_UI_SECTION_REPLACE;
    top.order = 0;
    top.write = write_top_section;
    top.act = on_act;
    top.field = on_field;
    const sl_result r = sl_ui_add_page_section(saves, &top, &g_ui.top_section);
    if (r != SL_OK) {
        g_ui = CardUiState{};
        return r;
    }

    sl_ui_section_desc bottom{};
    bottom.flags = 0;
    bottom.order = 100;
    bottom.write = write_bottom_section;
    bottom.act = on_act;
    bottom.field = on_field;
    if (const sl_result rb = sl_ui_add_page_section(saves, &bottom, &g_ui.bottom_section); rb != SL_OK) {
        (void)sl_ui_remove_page_section(g_ui.top_section);
        g_ui = CardUiState{};
        return rb;
    }

    sl_ui_drop_handler_desc ddesc{};
    ddesc.order = 10;
    ddesc.inspect = on_drop_inspect;
    ddesc.invoke = on_drop_invoke;
    (void)sl_ui_add_drop_handler(&ddesc, &g_ui.drop_handler);
    (void)sl_ui_set_save_change_callback(on_save_store_changed, nullptr);
    return SL_OK;
#else
    (void)store;
    return SL_ERROR_UNSUPPORTED;
#endif
}

void sl_memcard_ui_unregister(void) {
#if defined(SONAR_WITH_UI)
    ++g_ui_generation;
    if (sl_ui_is_initialized()) {
        (void)sl_ui_set_save_change_callback(nullptr, nullptr);
        if (g_ui.drop_handler.id)
            (void)sl_ui_remove_drop_handler(g_ui.drop_handler);
        if (g_ui.bottom_section.id)
            (void)sl_ui_remove_page_section(g_ui.bottom_section);
        if (g_ui.top_section.id)
            (void)sl_ui_remove_page_section(g_ui.top_section);
    }
    g_ui = CardUiState{};
#endif
}

} // extern "C"
