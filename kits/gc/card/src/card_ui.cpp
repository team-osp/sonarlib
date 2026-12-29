// SPDX-License-Identifier: GPL-3.0-or-later
// GameCube Memory Card Manager overlay section (kits/card), attached to the overlay's Saves page via
// sl_ui_add_page_section.
#include "card_store.hpp"

#include <sonar/kit/card/store.h>

#include <sonar/base/byte_buffer.hpp>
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
#include <string_view>

namespace {

#if defined(SONAR_WITH_UI)

constexpr uint32_t max_cards = 32;
constexpr uint32_t max_card_files = 64;
constexpr uint32_t max_card_backups = 32;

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

struct CardBackup {
    uint32_t file_no;
    uint32_t copy;
    int64_t saved_at_unix_ms;
    uint64_t sequence;
    char save_name[SL_SAVE_NAME_MAX_LEN + 1];
    char label[96];
};

struct CardUiState {
    sl_save_store store{0};
    sl_ui_section section{0};
    sl_ui_drop_handler drop_handler{0};
    uint64_t seen_generation = 0;
    char seen_slot_a[64] = {};
    char seen_slot_b[64] = {};
    CardEntry cards[max_cards]{};
    uint32_t card_count = 0;
    int selected_card = -1;
    CardFile files[max_card_files]{};
    uint32_t file_count = 0;
    CardBackup backups[max_card_backups]{};
    uint32_t backup_count = 0;
    int pending_restore = -1;
    bool reload_ready = false;
    char new_card_name[64] = {};
    char import_name[64] = {};
    char import_path[SL_FS_PATH_SIZE] = {};
    char export_path[SL_FS_PATH_SIZE] = {};
    char pending_export_card[64] = {};
    uint32_t pending_export_file_no = 0;
    bool pending_export_is_gci = false;
};

CardUiState g_ui;
uint32_t g_ui_generation = 0;
sl_memcard_ui_reset_fn g_reset_fn = nullptr;
void* g_reset_user = nullptr;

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

sl_result import_file(const char* card_name, const char* path) {
    if (!g_ui.store.id || !card_name || !sl_memcard_store_valid_name(card_name) || !path || !path[0])
        return SL_ERROR_INVALID_ARGUMENT;
    sonar::ByteBuffer bytes;
    if (const sl_result r = read_bytes(path, bytes); r != SL_OK)
        return r;
    if (bytes.empty())
        return SL_ERROR_INVALID_ARGUMENT;

    // Try standalone save file (.gci / .gcs / .sav) first.
    sl_card_dir_entry dir{};
    size_t blocks_offset = 0;
    if (sl_card_savefile_read(bytes.data(), bytes.size(), &dir, &blocks_offset) == SL_CARD_OK) {
        const size_t body_size = static_cast<size_t>(dir.block_count) * SL_CARD_BLOCK_SIZE;
        sonar::ByteBuffer gci;
        if (!gci.resize(SL_CARD_GCI_HEADER_SIZE + body_size))
            return SL_ERROR_OUT_OF_MEMORY;
        sl_card_dir_entry_encode(&dir, gci.data());
        std::memcpy(gci.data() + SL_CARD_GCI_HEADER_SIZE, bytes.data() + blocks_offset, body_size);

        sl_card_image_info existing{};
        if (sl_memcard_store_info(g_ui.store, card_name, &existing) == SL_MEMCARD_NO_CARD) {
            sl_card_format_desc fmt{};
            fmt.size_mbits = 16;
            sl_memcard_store_new_serial(card_name, 0, fmt.serial);
            const sl_memcard_result created = sl_memcard_store_create(g_ui.store, card_name, &fmt, 0);
            if (created != SL_MEMCARD_READY)
                return to_sl_result(created);
        }
        return to_sl_result(sl_memcard_store_add_gci(g_ui.store, card_name, gci.data(), gci.size(),
                                                     SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD, nullptr));
    }

    // Otherwise import as a full memory card image (.raw / .gcp).
    return to_sl_result(sl_memcard_store_import_image(g_ui.store, card_name, bytes.data(), bytes.size(),
                                                      SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD));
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

sl_result copy_file(const char* src_card, uint32_t file_no, const char* dst_card) {
    if (!g_ui.store.id || !src_card || !dst_card || std::strcmp(src_card, dst_card) == 0)
        return SL_ERROR_INVALID_ARGUMENT;
    size_t sz = 0;
    sl_memcard_result r = sl_memcard_store_get_gci(g_ui.store, src_card, file_no, nullptr, 0, &sz);
    if (r != SL_MEMCARD_READY && !(r == SL_MEMCARD_FATAL_ERROR && sz > 0))
        return to_sl_result(r);
    sonar::ByteBuffer gci;
    if (!gci.resize(sz))
        return SL_ERROR_OUT_OF_MEMORY;
    r = sl_memcard_store_get_gci(g_ui.store, src_card, file_no, gci.data(), gci.size(), &sz);
    if (r != SL_MEMCARD_READY)
        return to_sl_result(r);
    return to_sl_result(sl_memcard_store_add_gci(g_ui.store, dst_card, gci.data(), sz,
                                                 SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD, nullptr));
}

sl_result remove_file(const char* card_name, uint32_t file_no) {
    if (!g_ui.store.id || !card_name)
        return SL_ERROR_INVALID_ARGUMENT;
    return to_sl_result(sonar::card::remove_file_with_reload(g_ui.store, card_name, file_no));
}

void refresh_backups() {
    g_ui.backup_count = 0;
    g_ui.pending_restore = -1;
    if (!g_ui.store.id || g_ui.selected_card < 0 || static_cast<uint32_t>(g_ui.selected_card) >= g_ui.card_count)
        return;
    const char* card_name = g_ui.cards[g_ui.selected_card].name;
    for (uint32_t i = 0; i < g_ui.file_count && g_ui.backup_count < max_card_backups; ++i) {
        const CardFile& f = g_ui.files[i];
        char save_name[SL_SAVE_NAME_MAX_LEN + 1];
        sonar::card::file_save_name(card_name, f.file_no, save_name);
        struct Collect {
            const CardFile* file;
            const char* save_name;
        } ctx{&f, save_name};
        (void)sl_save_list_backups(
            g_ui.store, save_name,
            [](void* user, const sl_save_backup_info* info) -> int {
                const auto* c = static_cast<const Collect*>(user);
                if (!info || !info->valid || g_ui.backup_count >= max_card_backups)
                    return g_ui.backup_count >= max_card_backups ? 1 : 0;
                CardBackup bk{};
                bk.file_no = c->file->file_no;
                bk.copy = info->copy;
                bk.saved_at_unix_ms = info->saved_at_unix_ms;
                bk.sequence = info->sequence;
                copy_text(bk.save_name, c->save_name);
                copy_text(bk.label, c->file->title[0] ? c->file->title : c->file->file_name);
                g_ui.backups[g_ui.backup_count++] = bk;
                return 0;
            },
            &ctx);
    }
    std::sort(g_ui.backups, g_ui.backups + g_ui.backup_count, [](const CardBackup& a, const CardBackup& b) {
        if (a.saved_at_unix_ms != b.saved_at_unix_ms)
            return a.saved_at_unix_ms > b.saved_at_unix_ms;
        if (a.copy != b.copy)
            return a.copy < b.copy;
        return a.file_no < b.file_no;
    });
}

void refresh_files() {
    g_ui.file_count = 0;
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
        std::snprintf(g_ui.export_path, sizeof g_ui.export_path, "user:saves/%s.raw",
                      g_ui.cards[g_ui.selected_card].name);
    refresh_backups();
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

void write_section(void*, sl_ui_writer* w, int opened) {
    char slot_a[64] = {}, slot_b[64] = {};
    const bool has_a = get_slot_name(0, slot_a);
    const bool has_b = get_slot_name(1, slot_b);
    const uint64_t gen = sonar::card::store_generation();
    if (opened || gen != g_ui.seen_generation || std::strcmp(slot_a, g_ui.seen_slot_a) != 0 ||
        std::strcmp(slot_b, g_ui.seen_slot_b) != 0)
        refresh_cards();

    // Slot A / Slot B overview.
    sl_ui_write_section(w, "Memory card slots");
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
        sl_ui_write_markup(w, "<div class=\"lbl\"><span class=\"name\">Game session</span><span class=\"note\">");
        sl_ui_write_text(w, g_ui.reload_ready ? "Card updated — reload to Title without saving to load it"
                                              : "Return to Title Screen without overwriting the card");
        sl_ui_write_markup(w, "</span></div><div class=\"ctl\">");
        sl_ui_write_inline_button(w, "mc-reset-btn", "Reload to Title", "", g_ui.reload_ready ? "primary" : nullptr);
        sl_ui_write_markup(w, "</div>");
    }
    sl_ui_write_section_close(w);

    // Memory cards list.
    sl_ui_write_open(w, "div", "mc-list", "section");
    sl_ui_write_leaf(w, "h2", nullptr, nullptr);
    sl_ui_write_text(w, "Memory cards");
    if (g_ui.card_count == 0) {
        sl_ui_write_leaf(w, "div", "mc-empty", "lines");
        sl_ui_write_markup(
            w, "<div class=\"line\">No memory cards yet. Create one or import a .raw / .gcp / .gci below.</div>");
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
            sl_ui_write_markup(w, "</span></td>");
        }
        sl_ui_write_close(w);
        sl_ui_write_close(w);
    }
    sl_ui_write_close(w);

    // Files on selected card, with single-file copy to Slot A / Slot B and .gci / .raw export.
    if (g_ui.selected_card >= 0 && static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const CardEntry& sel = g_ui.cards[g_ui.selected_card];
        sl_ui_write_open(w, "div", "mc-files", "section");
        sl_ui_write_leaf(w, "h2", nullptr, nullptr);
        sl_ui_write_text(w, "Files on ");
        sl_ui_write_text(w, sel.name);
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
                if (has_a && std::strcmp(slot_a, sel.name) != 0) {
                    std::snprintf(id, sizeof id, "mc-cpa-%u", i);
                    std::snprintf(val, sizeof val, "%u:0", f.file_no);
                    sl_ui_write_inline_button(w, id, "Copy \xE2\x86\x92 A", val, nullptr);
                }
                if (has_b && std::strcmp(slot_b, sel.name) != 0) {
                    std::snprintf(id, sizeof id, "mc-cpb-%u", i);
                    std::snprintf(val, sizeof val, "%u:1", f.file_no);
                    sl_ui_write_inline_button(w, id, "Copy \xE2\x86\x92 B", val, nullptr);
                }
                std::snprintf(id, sizeof id, "mc-expgci-%u", i);
                std::snprintf(val, sizeof val, "%u", f.file_no);
                sl_ui_write_inline_button(w, id, "Export .gci", val, nullptr);
                std::snprintf(id, sizeof id, "mc-del-%u", i);
                std::snprintf(val, sizeof val, "%u", f.file_no);
                sl_ui_write_inline_button(w, id, "Del", val, "danger");
                sl_ui_write_markup(w, "</span></td>");
            }
            sl_ui_write_close(w);
            sl_ui_write_close(w);
        }
        if (!sl_window_has_file_dialog()) {
            sl_ui_write_open(w, "div", "mc-exp-rows", "rows");
            sl_ui_write_field(w, "mc-exp-path", "Export path (.raw)", g_ui.export_path);
            sl_ui_write_close(w);
        }
        sl_ui_write_open(w, "div", "mc-card-exp-btns", "btns");
        sl_ui_write_stop(w, "div", "mc-exp-card-btn", "btn small", "");
        sl_ui_write_text(w, sl_window_has_file_dialog() ? "Export GameCube Card (.raw)\xE2\x80\xA6"
                                                        : "Export GameCube Card (.raw)");
        sl_ui_write_close(w);
        sl_ui_write_close(w);

        // Recent automatic backups for the selected card, with one-click Restore & Reload.
        sl_ui_write_open(w, "div", "mc-backups", "section");
        sl_ui_write_leaf(w, "h2", nullptr, nullptr);
        sl_ui_write_text(w, "Recent backups on ");
        sl_ui_write_text(w, sel.name);
        if (g_ui.pending_restore >= 0 && static_cast<uint32_t>(g_ui.pending_restore) < g_ui.backup_count) {
            const CardBackup& bk = g_ui.backups[g_ui.pending_restore];
            char ask[256];
            std::snprintf(ask, sizeof ask,
                          "Restore backup #%u of \"%s\" on \"%s\"? Your current save is kept as backup #1.",
                          static_cast<unsigned>(bk.copy), bk.label, sel.name);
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
        if (g_ui.backup_count == 0) {
            sl_ui_write_leaf(w, "div", "mc-bk-empty", "lines");
            sl_ui_write_markup(w, "<div class=\"line\">No earlier backups yet. Automatic backups are kept each time "
                                  "the game saves.</div>");
        } else {
            sl_ui_write_open(w, "div", "mc-bk-box", "box");
            sl_ui_write_open(w, "table", "mc-bk-t", "t");
            sl_ui_write_leaf(w, "tr", "mc-bk-h", nullptr);
            sl_ui_write_markup(w, "<th>Save File</th><th>Backup</th><th>Saved</th><th>Action</th>");
            char id[32], val[16], when[128], bknum[32];
            for (uint32_t i = 0; i < g_ui.backup_count; ++i) {
                const CardBackup& bk = g_ui.backups[i];
                format_time(when, sizeof when, bk.saved_at_unix_ms);
                std::snprintf(bknum, sizeof bknum, "#%u%s", static_cast<unsigned>(bk.copy),
                              bk.copy == 1 ? " (previous)" : "");
                std::snprintf(id, sizeof id, "mc-bk-r%u", i);
                sl_ui_write_leaf(w, "tr", id, nullptr);
                sl_ui_write_markup(w, "<td>");
                sl_ui_write_text(w, bk.label);
                sl_ui_write_markup(w, "</td><td>");
                sl_ui_write_text(w, bknum);
                sl_ui_write_markup(w, "</td><td class=\"dim\">");
                sl_ui_write_text(w, when);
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
    }

    // Create / Import .raw, .gcp, or .gci right in the GUI.
    sl_ui_write_open(w, "div", "mc-tools", "section");
    sl_ui_write_leaf(w, "h2", nullptr, nullptr);
    sl_ui_write_text(w, "Import card / .gci or create card");
    sl_ui_write_open(w, "div", "mc-tools-box", "rows");
    sl_ui_write_field(w, "mc-imp-path", "File (.raw/.gci)", g_ui.import_path);
    sl_ui_write_field(w, "mc-imp-name", "Target card", g_ui.import_name);
    sl_ui_write_field(w, "mc-new-name", "New card name", g_ui.new_card_name);
    sl_ui_write_leaf(w, "div", "mc-tools-hint", "hint-line");
    sl_ui_write_markup(
        w, "<b>Formats:</b> Full card images (<span class=\"mono\">.raw</span>, <span class=\"mono\">.gcp</span>) or "
           "standalone saves (<span class=\"mono\">.gci</span>, <span class=\"mono\">.gcs</span>, "
           "<span class=\"mono\">.sav</span>). <b>Path:</b> Browse, drag &amp; drop onto the window, or enter an OS / "
           "<span class=\"mono\">user:</span> path. Enter a new Target card name to keep existing PC cards intact.");
    sl_ui_write_close(w);
    sl_ui_write_open(w, "div", "mc-tools-btns", "btns");
    if (sl_window_has_file_dialog()) {
        sl_ui_write_stop(w, "div", "mc-browse-btn", "btn primary", "");
        sl_ui_write_text(w, "Browse File\xE2\x80\xA6");
    }
    sl_ui_write_stop(w, "div", "mc-imp-btn", sl_window_has_file_dialog() ? "btn" : "btn primary", "");
    sl_ui_write_text(w, "Import Card / GCI");
    sl_ui_write_stop(w, "div", "mc-create-btn", "btn", "");
    sl_ui_write_text(w, "Create Empty Card");
    sl_ui_write_close(w);
    sl_ui_write_close(w);
}

void suggest_new_card_name(const char* path, char (&out)[64]) {
    std::string_view sv = path ? std::string_view(path) : std::string_view{};
    const size_t sep = sv.find_last_of("/\\:");
    if (sep != std::string_view::npos)
        sv = sv.substr(sep + 1);
    const size_t dot = sv.rfind('.');
    if (dot != std::string_view::npos && dot > 0)
        sv = sv.substr(0, dot);
    char stem[48] = {};
    size_t n = 0;
    for (char c : sv) {
        if (n + 1 >= sizeof stem)
            break;
        const auto lower = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if ((lower >= 'a' && lower <= 'z') || (lower >= '0' && lower <= '9') || lower == '_' || lower == '-')
            stem[n++] = lower;
        else if (lower == ' ' || lower == '.')
            stem[n++] = '_';
    }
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

void on_browse_import_done(void* user, sl_file_dialog_status status, const char* path) {
    const auto gen = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (gen != g_ui_generation || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        (void)sl_ui_notify("Could not pick memory card or save file", 1);
        return;
    }
    copy_text(g_ui.import_path, path);
    if (!g_ui.import_name[0] && (ends_with_ci(path, ".raw") || ends_with_ci(path, ".gcp")))
        suggest_new_card_name(path, g_ui.import_name);
    (void)sl_ui_notify("Selected file — review Target card and click Import Card / GCI", 0);
}

void on_export_dialog_done(void* user, sl_file_dialog_status status, const char* path) {
    const auto gen = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (gen != g_ui_generation || status == SL_FILE_DIALOG_CANCELLED)
        return;
    if (status != SL_FILE_DIALOG_OK || !path || !path[0]) {
        (void)sl_ui_notify("Could not pick export destination", 1);
        return;
    }
    char out_path[SL_FS_PATH_SIZE];
    std::string_view sv(path);
    const size_t sep = sv.find_last_of("/\\:");
    const std::string_view base = sep == std::string_view::npos ? sv : sv.substr(sep + 1);
    const char* ext = g_ui.pending_export_is_gci ? ".gci" : ".raw";
    if (base.find('.') == std::string_view::npos)
        std::snprintf(out_path, sizeof out_path, "%s%s", path, ext);
    else
        copy_text(out_path, path);

    char msg[160];
    if (g_ui.pending_export_is_gci) {
        size_t sz = 0;
        sl_memcard_result r = sl_memcard_store_get_gci(g_ui.store, g_ui.pending_export_card,
                                                       g_ui.pending_export_file_no, nullptr, 0, &sz);
        if (r != SL_MEMCARD_READY && !(r == SL_MEMCARD_FATAL_ERROR && sz > 0)) {
            std::snprintf(msg, sizeof msg, "Export .gci failed: %s", sl_result_string(to_sl_result(r)));
            (void)sl_ui_notify(msg, 1);
            return;
        }
        sonar::ByteBuffer gci;
        if (!gci.resize(sz)) {
            (void)sl_ui_notify("Export .gci failed: out of memory", 1);
            return;
        }
        r = sl_memcard_store_get_gci(g_ui.store, g_ui.pending_export_card, g_ui.pending_export_file_no, gci.data(),
                                     gci.size(), &sz);
        const sl_result wr = r == SL_MEMCARD_READY ? write_host_bytes(out_path, gci.data(), sz) : to_sl_result(r);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported .gci from %s", g_ui.pending_export_card);
        else
            std::snprintf(msg, sizeof msg, "Export .gci failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
    } else {
        size_t sz = 0;
        sl_memcard_result r = sl_memcard_store_export_image(g_ui.store, g_ui.pending_export_card, nullptr, 0, &sz);
        if (r != SL_MEMCARD_READY && !(r == SL_MEMCARD_FATAL_ERROR && sz > 0)) {
            std::snprintf(msg, sizeof msg, "Export card failed: %s", sl_result_string(to_sl_result(r)));
            (void)sl_ui_notify(msg, 1);
            return;
        }
        sonar::ByteBuffer raw;
        if (!raw.resize(sz)) {
            (void)sl_ui_notify("Export card failed: out of memory", 1);
            return;
        }
        r = sl_memcard_store_export_image(g_ui.store, g_ui.pending_export_card, raw.data(), raw.size(), &sz);
        const sl_result wr = r == SL_MEMCARD_READY ? write_host_bytes(out_path, raw.data(), sz) : to_sl_result(r);
        if (wr == SL_OK)
            std::snprintf(msg, sizeof msg, "Exported %s (.raw)", g_ui.pending_export_card);
        else
            std::snprintf(msg, sizeof msg, "Export card failed: %s", sl_result_string(wr));
        (void)sl_ui_notify(msg, wr != SL_OK);
    }
}

void on_drop_inspect(void*, const char* path, int is_directory, sl_ui_drop_offer* offer) {
    if (!g_ui.store.id || !path || !path[0] || is_directory || !offer)
        return;
    const std::string_view sv(path);
    const bool is_image = ends_with_ci(sv, ".raw") || ends_with_ci(sv, ".gcp");
    const bool is_save = ends_with_ci(sv, ".gci") || ends_with_ci(sv, ".gcs") || ends_with_ci(sv, ".sav");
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
        offer->summary = "GameCube standalone save file (.gci/.gcs/.sav). Your existing PC cards will not be modified.";
        offer->options[0] = {"import-new-card", "Import into New Memory Card", 1};
        offer->options[1] = {"fill-importer", "Choose Target Card in Saves", 0};
        offer->option_count = 2;
        return;
    }
    sl_card_image* img = nullptr;
    if (sl_card_image_open(bytes.data(), bytes.size(), &img) != SL_CARD_OK || !img)
        return;
    sl_card_image_close(img);
    offer->summary = "GameCube memory card image (.raw/.gcp). Your existing PC cards will not be overwritten.";
    offer->options[0] = {"import-new-card", "Import as New Memory Card", 1};
    offer->options[1] = {"fill-importer", "Choose Target Card in Saves", 0};
    offer->option_count = 2;
}

void on_drop_invoke(void*, const char* path, const char* option_id) {
    if (!g_ui.store.id || !path || !path[0] || !option_id)
        return;
    const sl_ui_page saves = sl_ui_find_page("Saves");
    if (saves.id)
        (void)sl_ui_select_page(saves);
    if (std::strcmp(option_id, "fill-importer") == 0) {
        copy_text(g_ui.import_path, path);
        suggest_new_card_name(path, g_ui.import_name);
        (void)sl_ui_notify("Loaded into Memory Card Importer — choose Target card and click Import", 0);
        return;
    }
    if (std::strcmp(option_id, "import-new-card") == 0) {
        char card_name[64] = {};
        suggest_new_card_name(path, card_name);
        const sl_result r = import_file(card_name, path);
        char msg[160];
        if (r == SL_OK) {
            std::snprintf(msg, sizeof msg, "Imported as new memory card \"%s\" (existing cards untouched)", card_name);
            refresh_cards();
            for (uint32_t i = 0; i < g_ui.card_count; ++i)
                if (std::strcmp(g_ui.cards[i].name, card_name) == 0) {
                    g_ui.selected_card = static_cast<int>(i);
                    refresh_files();
                    break;
                }
        } else {
            std::snprintf(msg, sizeof msg, "Import failed: %s", sl_result_string(r));
        }
        (void)sl_ui_notify(msg, r != SL_OK);
    }
}

void on_field(void*, const char* id, const char* text) {
    if (std::strcmp(id, "mc-new-name") == 0)
        copy_text(g_ui.new_card_name, text);
    else if (std::strcmp(id, "mc-imp-name") == 0)
        copy_text(g_ui.import_name, text);
    else if (std::strcmp(id, "mc-imp-path") == 0)
        copy_text(g_ui.import_path, text);
    else if (std::strcmp(id, "mc-exp-path") == 0)
        copy_text(g_ui.export_path, text);
}

void start_export_card(const char* card_name) {
    if (!card_name || !card_name[0])
        return;
    char msg[160];
    if (!sl_window_has_file_dialog()) {
        char path[SL_FS_PATH_SIZE];
        if (g_ui.export_path[0])
            copy_text(path, g_ui.export_path);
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
    static constexpr sl_file_dialog_filter filters[] = {
        {"GameCube Memory Card (*.raw)", "raw"},
        {"All Files", "*"},
    };
    copy_text(g_ui.pending_export_card, card_name);
    g_ui.pending_export_is_gci = false;
    char def_loc[SL_FS_PATH_SIZE];
    std::snprintf(def_loc, sizeof def_loc, "user:saves/%s.raw", g_ui.pending_export_card);
    sl_file_dialog_desc desc{};
    desc.kind = SL_FILE_DIALOG_SAVE_FILE;
    desc.title = "Export GameCube Memory Card (.raw)";
    desc.default_location = def_loc;
    desc.accept_label = "Export";
    desc.filters = filters;
    desc.filter_count = 2;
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
            start_export_card(g_ui.cards[idx].name);
        return;
    }
    if (std::strcmp(id, "mc-rst-no") == 0) {
        g_ui.pending_restore = -1;
        return;
    }
    if (std::strcmp(id, "mc-rst-yes") == 0 && g_ui.pending_restore >= 0 &&
        static_cast<uint32_t>(g_ui.pending_restore) < g_ui.backup_count && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const CardBackup bk = g_ui.backups[g_ui.pending_restore];
        const char* card_name = g_ui.cards[g_ui.selected_card].name;
        const sl_result r = sl_save_restore_backup(g_ui.store, bk.save_name, bk.copy);
        if (r == SL_OK) {
            (void)sl_memcard_reload_card(g_ui.store, card_name);
            sonar::card::bump_store_generation();
            if (slot_of_card(card_name) >= 0)
                g_ui.reload_ready = true;
            std::snprintf(msg, sizeof msg, "Restored backup #%u of %.48s & reloaded %.48s",
                          static_cast<unsigned>(bk.copy), bk.label, card_name);
        } else {
            std::snprintf(msg, sizeof msg, "Restore failed: %s", sl_result_string(r));
        }
        g_ui.pending_restore = -1;
        (void)sl_ui_notify(msg, r != SL_OK);
        refresh_cards();
        return;
    }
    if (std::strncmp(id, "mc-rst-", 7) == 0 && value) {
        const unsigned long idx = std::strtoul(value, nullptr, 10);
        if (idx < g_ui.backup_count)
            g_ui.pending_restore = static_cast<int>(idx);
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
                std::snprintf(msg, sizeof msg, "Slot %c: %s", slot == 0 ? 'A' : 'B', card);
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
        if (!g_ui.new_card_name[0]) {
            (void)sl_ui_notify("Enter a new memory card name first", 1);
            return;
        }
        const sl_result r = create_card(g_ui.new_card_name, 16);
        if (r == SL_OK) {
            std::snprintf(msg, sizeof msg, "Created card %s", g_ui.new_card_name);
            g_ui.new_card_name[0] = '\0';
        } else {
            std::snprintf(msg, sizeof msg, "Create failed: %s", sl_result_string(r));
        }
        (void)sl_ui_notify(msg, r != SL_OK);
        refresh_cards();
        return;
    }
    if (std::strcmp(id, "mc-browse-btn") == 0) {
        static constexpr sl_file_dialog_filter filters[] = {
            {"GameCube Cards & Saves (*.raw, *.gcp, *.gci, *.gcs, *.sav)", "raw;gcp;gci;gcs;sav"},
            {"Memory Card Images (*.raw, *.gcp)", "raw;gcp"},
            {"Standalone Saves (*.gci, *.gcs, *.sav)", "gci;gcs;sav"},
            {"All Files", "*"},
        };
        sl_file_dialog_desc desc{};
        desc.kind = SL_FILE_DIALOG_OPEN_FILE;
        desc.title = "Select GameCube Memory Card or Save File";
        desc.default_location = "user:saves/";
        desc.accept_label = "Select";
        desc.filters = filters;
        desc.filter_count = 4;
        const sl_result r =
            sl_window_open_file_dialog(sl_window{0}, &desc, on_browse_import_done,
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(g_ui_generation)));
        if (r != SL_OK)
            (void)sl_ui_notify(r == SL_ERROR_BUSY ? "Close the open file dialog first"
                                                  : "Native file picker unavailable; enter a path",
                               1);
        return;
    }
    if (std::strcmp(id, "mc-exp-card-btn") == 0 && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        start_export_card(g_ui.cards[g_ui.selected_card].name);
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
        g_ui.pending_export_is_gci = true;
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
        return;
    }
    if (std::strcmp(id, "mc-imp-btn") == 0) {
        const char* target = g_ui.import_name[0]
                                 ? g_ui.import_name
                                 : (g_ui.selected_card >= 0 ? g_ui.cards[g_ui.selected_card].name : "card-a");
        if (!g_ui.import_path[0]) {
            (void)sl_ui_notify("Enter a .raw, .gcp, or .gci file path first", 1);
            return;
        }
        const sl_result r = import_file(target, g_ui.import_path);
        if (r == SL_OK) {
            if (slot_of_card(target) >= 0)
                g_ui.reload_ready = true;
            std::snprintf(msg, sizeof msg, "Imported into %s", target);
        } else {
            std::snprintf(msg, sizeof msg, "Import failed: %s", sl_result_string(r));
        }
        (void)sl_ui_notify(msg, r != SL_OK);
        refresh_cards();
        return;
    }
    if ((std::strncmp(id, "mc-cpa-", 7) == 0 || std::strncmp(id, "mc-cpb-", 7) == 0) && value &&
        g_ui.selected_card >= 0 && static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const char* colon = std::strchr(value, ':');
        if (!colon)
            return;
        const uint32_t file_no = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        const uint32_t dst_slot = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 10));
        char dst_card[64] = {};
        if (!get_slot_name(dst_slot, dst_card)) {
            (void)sl_ui_notify(dst_slot == 0 ? "No card in Slot A" : "No card in Slot B", 1);
            return;
        }
        const sl_result r = copy_file(g_ui.cards[g_ui.selected_card].name, file_no, dst_card);
        if (r == SL_OK)
            std::snprintf(msg, sizeof msg, "Copied save to %s", dst_card);
        else
            std::snprintf(msg, sizeof msg, "Copy failed: %s", sl_result_string(r));
        (void)sl_ui_notify(msg, r != SL_OK);
        refresh_cards();
        return;
    }
    if (std::strncmp(id, "mc-del-", 7) == 0 && value && g_ui.selected_card >= 0 &&
        static_cast<uint32_t>(g_ui.selected_card) < g_ui.card_count) {
        const uint32_t file_no = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        const sl_result r = remove_file(g_ui.cards[g_ui.selected_card].name, file_no);
        (void)sl_ui_notify(r == SL_OK ? "Removed file from card" : sl_result_string(r), r != SL_OK);
        refresh_cards();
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

sl_result sl_memcard_ui_register(sl_save_store store) {
#if defined(SONAR_WITH_UI)
    if (!store.id)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!sl_ui_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    const sl_ui_page saves = sl_ui_find_page("Saves");
    if (!saves.id)
        return SL_ERROR_NOT_INITIALIZED;
    if (g_ui.section.id) {
        (void)sl_ui_remove_page_section(g_ui.section);
        g_ui.section = sl_ui_section{0};
    }
    if (g_ui.drop_handler.id) {
        (void)sl_ui_remove_drop_handler(g_ui.drop_handler);
        g_ui.drop_handler = sl_ui_drop_handler{0};
    }
    ++g_ui_generation;
    g_ui = CardUiState{};
    g_ui.store = store;
    refresh_cards();
    sl_ui_section_desc desc{};
    desc.flags = SL_UI_SECTION_BEFORE;
    desc.order = 0;
    desc.write = write_section;
    desc.act = on_act;
    desc.field = on_field;
    const sl_result r = sl_ui_add_page_section(saves, &desc, &g_ui.section);
    if (r != SL_OK) {
        g_ui = CardUiState{};
        return r;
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
        if (g_ui.section.id)
            (void)sl_ui_remove_page_section(g_ui.section);
    }
    g_ui = CardUiState{};
#endif
}

} // extern "C"
