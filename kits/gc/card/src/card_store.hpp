// SPDX-License-Identifier: GPL-3.0-or-later
// The save store code the kit (memcard.cpp) and the store API (store.cpp) share: a card's saves, named as card.h
// gives them, read with the checks an insert makes. It holds no slots and no views, and takes no lock: each caller
// holds its own.
#pragma once

#include <sonar/log.h>
#include <sonar/base/vector.hpp>
#include <sonar/fmt/card/card.h>
#include <sonar/kit/card/card.h>
#include <sonar/save.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>

struct sl_memcard_storage_codec;

namespace sonar::card {

constexpr const char* log_module = "card";
constexpr const char* gci_section = "card.gci";
constexpr const char* header_section = "card.header";
constexpr uint32_t gci_raw_section_version = 1;
constexpr uint32_t gci_codec_section_version = 2;

void set_storage_codec(const sl_memcard_storage_codec* codec);
uint64_t store_generation();
void bump_store_generation();

// A card's header save: what formatting gave it.
struct Header {
    uint8_t serial[32] = {};
    uint16_t device_id = 0;
    uint16_t size_mbits = 0;
    uint16_t encoding = 0;
};

// A card file as its save holds it.
struct StoredFile {
    bool used = false;
    sl_card_dir_entry entry{};
    sonar::Vector<uint8_t> gci; // the entry's 64 bytes, kept encoded from `entry` when written, then the blocks
};

// A card's name: 1 to SL_MEMCARD_CARD_NAME_MAX_LEN characters of a-z, 0-9, '_' and '-', not ending in "-f" and three
// digits, which reads as a file save of the card its start names (file_save_name).
bool valid_card_name(std::string_view name);
bool valid_mbits(uint32_t mbits);
// The blocks a card of `size_mbits` holds files in.
uint32_t data_blocks(uint16_t size_mbits);
void file_save_name(const char* card, uint32_t file_no, char (&out)[SL_SAVE_NAME_MAX_LEN + 1]);
// The serial of a card named `card` formatted at `format_time`, in console ticks.
void new_serial(const char* card, uint64_t format_time, uint8_t serial[32]);

bool write_header(sl_save_store store, const char* card, const Header& header);

enum class HeaderRead {
    ok,
    missing, // no such card
    damaged, // logged
    failed,  // the store failed
};
HeaderRead read_header(sl_save_store store, const char* card, Header* out);

// Writes a file's save from its GCI bytes, `size` of them, whose entry `entry` is, dated as the entry is. It keeps the
// copy it replaces as a backup unless keep_backups (SL_SAVE_WRITE_KEEP_BACKUPS).
bool write_file(sl_save_store store, const char* card, uint32_t file_no, const sl_card_dir_entry& entry,
                const void* gci, size_t size, bool keep_backups = false);
// Removes a file's save; true also when there is none.
bool remove_file_save(sl_save_store store, const char* card, uint32_t file_no);
// The directory slots the store holds file saves of `card` for, in order, those past slot 126 included.
bool list_file_saves(sl_save_store store, const char* card, sonar::Vector<uint32_t>& out);

// A file save read for load_file: false, logged, when it is damaged or not a card file. `save` is released by the
// caller once `section` is no longer read.
bool read_file_save(sl_save_store store, const char* name, sl_save* save, sl_save_section* section,
                    sl_card_dir_entry* entry);
// Reads a file save (handling both raw v1 and codec-transformed v2 sections) into `gci_out` and `*entry`.
bool read_file_gci(sl_save_store store, const char* name, sl_card_dir_entry* entry, sonar::Vector<uint8_t>& gci_out);

// Reads file save `file_no` of `card` into files[file_no], with the checks an insert makes: a save past slot 126,
// damaged or not a card file, a second file of a name already loaded, or past the card's `data_blocks` is left out,
// logged. True when the file is loaded. `File` is StoredFile or a kit's file made from it.
template <class File>
bool load_file(sl_save_store store, const char* card, uint32_t file_no, uint32_t data_blocks,
               File (&files)[SL_CARD_MAX_FILES], uint32_t& used_blocks) {
    char name[SL_SAVE_NAME_MAX_LEN + 1];
    file_save_name(card, file_no, name);
    if (file_no >= SL_CARD_MAX_FILES) {
        SL_WARN(log_module, "%s: directory slot %u is past the card's last", name, static_cast<unsigned>(file_no));
        return false;
    }
    sl_card_dir_entry entry;
    sonar::Vector<uint8_t> gci;
    if (!read_file_gci(store, name, &entry, gci))
        return false;
    bool taken = false;
    for (const File& other : files)
        taken = taken || (other.used && sl_card_dir_entry_same_file(&other.entry, &entry));
    File& f = files[file_no];
    if (taken) {
        SL_WARN(log_module, "%s: the card has another file of its name", name);
        return false;
    }
    if (used_blocks + entry.block_count > data_blocks) {
        SL_WARN(log_module, "%s: %u blocks do not fit the card", name, static_cast<unsigned>(entry.block_count));
        return false;
    }
    f.gci.swap(gci);
    f.entry = entry;
    f.used = true;
    used_blocks += entry.block_count;
    return true;
}

// The kit's lock (memcard.cpp), which the store API holds while it changes a card.
std::unique_lock<std::mutex> memcard_lock();
// Whether a slot of the kit holds `card` from `store`, inserted or put in by its setting. Called with the kit's lock.
bool memcard_holds(sl_save_store store, const char* card);
// Reloads any slot holding `card` from `store` while the kit's lock is held; sets `*raise` when the completion
// interrupt should be raised after unlocking. Returns false on store I/O failure.
bool memcard_reload_card_locked(sl_save_store store, const char* card, uint64_t now, bool* raise);
// Raises the card kit's completion interrupt when `raise` is true, outside the kit's lock.
void memcard_raise_irq(bool raise);
// Removes `file_no` from `card`, reloading the slot safely when a slot currently holds `card`.
sl_memcard_result remove_file_with_reload(sl_save_store store, const char* card, uint32_t file_no);

} // namespace sonar::card
