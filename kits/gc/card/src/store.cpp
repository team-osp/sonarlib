// SPDX-License-Identifier: GPL-3.0-or-later
// The store API (store.h): a store's cards read and changed outside a running game, with the checks an insert makes
// (card_store.hpp). Reading calls take no lock but the store's. A changing call checks its arguments, then holds the
// kit's lock from its check of the slots through its last write.
#include "card_store.hpp"

#include <sonar/base/memory.hpp>
#include <sonar/kit/card/store.h>
#include <sonar/os.h>

#include <cstring>
#include <memory>

namespace {

using sonar::card::HeaderRead;
using sonar::card::log_module;

// A card as an insert shows it.
struct Card {
    sonar::card::Header header;
    sonar::card::StoredFile files[SL_CARD_MAX_FILES];
    uint32_t used_blocks = 0;
};

// A Card on the heap, as large as it is; null when out of memory.
struct HeldCard {
    HeldCard() : card(sonar::mem_new<Card>()) {}
    ~HeldCard() { sonar::mem_delete(card); }
    HeldCard(const HeldCard&) = delete;
    HeldCard& operator=(const HeldCard&) = delete;

    Card* card;
};

bool valid_card(sl_save_store store, const char* card) {
    return store.id != 0 && card && sonar::card::valid_card_name(card);
}

bool valid_flags(uint32_t flags) { return (flags & ~(SL_MEMCARD_STORE_REPLACE | SL_MEMCARD_STORE_RELOAD)) == 0; }

// The header a card made from `format` has: false for a size or encoding the kit does not make.
bool header_from_format(const sl_card_format_desc& format, sonar::card::Header& header) {
    const uint16_t mbits = format.size_mbits == 0 ? 16 : format.size_mbits;
    if (!sonar::card::valid_mbits(mbits) || format.encoding > 1)
        return false;
    std::memcpy(header.serial, format.serial, sizeof header.serial);
    header.device_id = format.device_id;
    header.size_mbits = mbits;
    header.encoding = format.encoding;
    return true;
}

// Reads the card from the store as an insert shows it.
sl_memcard_result load_card(sl_save_store store, const char* name, Card& card) {
    switch (sonar::card::read_header(store, name, &card.header)) {
    case HeaderRead::ok: break;
    case HeaderRead::missing: return SL_MEMCARD_NO_CARD;
    case HeaderRead::damaged: return SL_MEMCARD_BROKEN;
    case HeaderRead::failed: return SL_MEMCARD_IO_ERROR;
    }
    sonar::Vector<uint32_t> file_slots;
    if (!sonar::card::list_file_saves(store, name, file_slots))
        return SL_MEMCARD_IO_ERROR;
    const uint32_t blocks = sonar::card::data_blocks(card.header.size_mbits);
    for (uint32_t file_no : file_slots)
        (void)sonar::card::load_file(store, name, file_no, blocks, card.files, card.used_blocks);
    return SL_MEMCARD_READY;
}

// The check before a card is written whole, under the kit's lock: whether a slot holds it (allowed with
// SL_MEMCARD_STORE_RELOAD), and whether it exists, which only SL_MEMCARD_STORE_REPLACE allows. *exists is set when it
// does.
sl_memcard_result check_whole(sl_save_store store, const char* card, uint32_t flags, bool* exists) {
    if ((flags & SL_MEMCARD_STORE_RELOAD) == 0 && sonar::card::memcard_holds(store, card))
        return SL_MEMCARD_BUSY;
    sonar::card::Header header;
    const HeaderRead r = sonar::card::read_header(store, card, &header);
    if (r == HeaderRead::failed)
        return SL_MEMCARD_IO_ERROR;
    *exists = r != HeaderRead::missing;
    if (*exists && (flags & SL_MEMCARD_STORE_REPLACE) == 0)
        return SL_MEMCARD_EXIST;
    return SL_MEMCARD_READY;
}

// Writes a card whole, its header and the files `with` has: for a new card, after removing the file saves a
// cut-short remove left under its name, and over an existing card, before removing every file save of it the new
// card does not have.
sl_memcard_result write_whole(sl_save_store store, const char* card, const Card& with, bool exists) {
    sonar::Vector<uint32_t> old_slots;
    if (!sonar::card::list_file_saves(store, card, old_slots))
        return SL_MEMCARD_IO_ERROR;
    if (!exists) {
        for (uint32_t file_no : old_slots)
            if (!sonar::card::remove_file_save(store, card, file_no))
                return SL_MEMCARD_IO_ERROR;
    }
    if (!sonar::card::write_header(store, card, with.header))
        return SL_MEMCARD_IO_ERROR;
    for (uint32_t file_no = 0; file_no < SL_CARD_MAX_FILES; ++file_no) {
        const sonar::card::StoredFile& f = with.files[file_no];
        if (f.used && !sonar::card::write_file(store, card, file_no, f.entry, f.gci.data(), f.gci.size()))
            return SL_MEMCARD_IO_ERROR;
    }
    if (exists) {
        for (uint32_t file_no : old_slots)
            if ((file_no >= SL_CARD_MAX_FILES || !with.files[file_no].used) &&
                !sonar::card::remove_file_save(store, card, file_no))
                return SL_MEMCARD_IO_ERROR;
    }
    return SL_MEMCARD_READY;
}

// Reads every file of an opened image into `card`: SL_MEMCARD_BROKEN, logged, for a file that cannot be read or a
// second file of one name.
sl_memcard_result read_image_files(const char* name, const sl_card_image* image, Card& card) {
    for (uint32_t slot = 0; slot < SL_CARD_MAX_FILES; ++slot) {
        sl_card_dir_entry entry;
        if (sl_card_image_entry(image, slot, &entry) != SL_CARD_OK)
            continue;
        sl_card_result r = SL_CARD_OK;
        for (uint32_t other = 0; other < slot; ++other)
            if (card.files[other].used && sl_card_dir_entry_same_file(&card.files[other].entry, &entry))
                r = SL_CARD_EXISTS;
        sonar::card::StoredFile& f = card.files[slot];
        const size_t length = size_t{entry.block_count} * SL_CARD_BLOCK_SIZE;
        if (r == SL_CARD_OK && !f.gci.resize(SL_CARD_GCI_HEADER_SIZE + length))
            return SL_MEMCARD_FATAL_ERROR;
        if (r == SL_CARD_OK)
            r = sl_card_image_read_file(image, slot, f.gci.data() + SL_CARD_GCI_HEADER_SIZE, length);
        if (r != SL_CARD_OK) {
            SL_WARN(log_module, "%s: the image is damaged: %s", name, sl_card_result_string(r));
            return SL_MEMCARD_BROKEN;
        }
        sl_card_dir_entry_encode(&entry, f.gci.data());
        f.entry = entry;
        f.used = true;
        card.used_blocks += entry.block_count;
    }
    return SL_MEMCARD_READY;
}

// The slot a GCI's file goes to on the card, with the checks the kit makes at create: a file of its name
// (SL_MEMCARD_EXIST unless replaced), the directory, then the space.
sl_memcard_result place_file(const Card& card, const sl_card_dir_entry& entry, uint32_t flags, uint32_t* slot) {
    uint32_t used = card.used_blocks;
    uint32_t at = SL_CARD_MAX_FILES;
    for (uint32_t i = 0; i < SL_CARD_MAX_FILES && at == SL_CARD_MAX_FILES; ++i)
        if (card.files[i].used && sl_card_dir_entry_same_file(&card.files[i].entry, &entry))
            at = i;
    if (at != SL_CARD_MAX_FILES) {
        if ((flags & SL_MEMCARD_STORE_REPLACE) == 0)
            return SL_MEMCARD_EXIST;
        used -= card.files[at].entry.block_count;
    } else {
        at = 0;
        while (at < SL_CARD_MAX_FILES && card.files[at].used)
            ++at;
        if (at == SL_CARD_MAX_FILES)
            return SL_MEMCARD_NO_ENTRY;
    }
    if (entry.block_count > sonar::card::data_blocks(card.header.size_mbits) - used)
        return SL_MEMCARD_INSUFFICIENT_SPACE;
    *slot = at;
    return SL_MEMCARD_READY;
}

// Reads `count` GCIs into `card`, whose header is set, at slots 0 up in order, with the checks an add of each makes
// in turn: SL_MEMCARD_BROKEN, logged, for a damaged one, then a file of its name (SL_MEMCARD_EXIST), the directory,
// and the space.
sl_memcard_result read_gcis(const char* name, const void* const* gcis, const size_t* sizes, uint32_t count,
                            Card& card) {
    for (uint32_t i = 0; i < count; ++i) {
        if (!gcis[i])
            return SL_MEMCARD_FATAL_ERROR;
        sl_card_dir_entry entry;
        if (const sl_card_result r = sl_card_gci_read(gcis[i], sizes[i], &entry); r != SL_CARD_OK) {
            SL_WARN(log_module, "%s: GCI %u is damaged: %s", name, static_cast<unsigned>(i), sl_card_result_string(r));
            return SL_MEMCARD_BROKEN;
        }
        uint32_t slot = 0;
        if (const sl_memcard_result r = place_file(card, entry, 0, &slot); r != SL_MEMCARD_READY)
            return r;
        sonar::card::StoredFile& f = card.files[slot];
        if (!f.gci.resize(sizes[i]))
            return SL_MEMCARD_FATAL_ERROR;
        std::memcpy(f.gci.data(), gcis[i], sizes[i]);
        f.entry = entry;
        f.used = true;
        card.used_blocks += entry.block_count;
    }
    return SL_MEMCARD_READY;
}

} // namespace

extern "C" {

int sl_memcard_store_valid_name(const char* card) { return card && sonar::card::valid_card_name(card) ? 1 : 0; }

void sl_memcard_store_new_serial(const char* card, uint64_t format_time, uint8_t serial[32]) {
    if (card && serial)
        sonar::card::new_serial(card, format_time, serial);
}

sl_memcard_result sl_memcard_store_cards(sl_save_store store, sl_memcard_store_cards_fn fn, void* user) {
    if (store.id == 0 || !fn)
        return SL_MEMCARD_FATAL_ERROR;
    // The names first, since the listing's callback may not read the store.
    struct Names {
        sonar::Vector<char> text; // each name and its NUL
        bool failed = false;
    } names;
    const auto collect = [](void* u, const char* name) -> int {
        auto* n = static_cast<Names*>(u);
        if (!sonar::card::valid_card_name(name))
            return 0;
        for (const char* c = name;; ++c) {
            if (!n->text.push_back(*c)) {
                n->failed = true;
                return 1;
            }
            if (*c == '\0')
                return 0;
        }
    };
    if (sl_save_list(store, collect, &names) != SL_OK || names.failed)
        return SL_MEMCARD_IO_ERROR;
    for (size_t at = 0; at < names.text.size(); at += std::strlen(names.text.data() + at) + 1) {
        const char* name = names.text.data() + at;
        sl_save save;
        const sl_result r = sl_save_load(store, name, &save, nullptr);
        if (r == SL_ERROR_NOT_FOUND || r == SL_ERROR_IO) // removed meanwhile, or every copy damaged
            continue;
        if (r != SL_OK)
            return SL_MEMCARD_IO_ERROR;
        sl_save_section section;
        const bool is_card = sl_save_find_section(save, sonar::card::header_section, &section) == SL_OK;
        sl_save_release(save);
        if (is_card && fn(user, name) != 0)
            break;
    }
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_store_info(sl_save_store store, const char* card, sl_card_image_info* out) {
    if (!valid_card(store, card) || !out)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const Card& c = *held.card;
    if (const sl_memcard_result r = load_card(store, card, *held.card); r != SL_MEMCARD_READY)
        return r;
    sl_card_image_info info{};
    std::memcpy(info.serial, c.header.serial, sizeof info.serial);
    info.device_id = c.header.device_id;
    info.size_mbits = c.header.size_mbits;
    info.encoding = c.header.encoding;
    info.blocks = static_cast<uint16_t>(sonar::card::data_blocks(c.header.size_mbits));
    info.free_blocks = static_cast<uint16_t>(info.blocks - c.used_blocks);
    for (const sonar::card::StoredFile& f : c.files)
        info.file_count = static_cast<uint16_t>(info.file_count + f.used);
    *out = info;
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_store_files(sl_save_store store, const char* card, sl_memcard_store_files_fn fn,
                                         void* user) {
    if (!valid_card(store, card) || !fn)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    if (const sl_memcard_result r = load_card(store, card, *held.card); r != SL_MEMCARD_READY)
        return r;
    for (uint32_t file_no = 0; file_no < SL_CARD_MAX_FILES; ++file_no) {
        const sonar::card::StoredFile& f = held.card->files[file_no];
        if (f.used && fn(user, file_no, &f.entry, f.gci.data(), f.gci.size()) != 0)
            break;
    }
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_store_create(sl_save_store store, const char* card, const sl_card_format_desc* format,
                                          uint32_t flags) {
    if (!valid_card(store, card) || !format || !valid_flags(flags))
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card || !header_from_format(*format, held.card->header))
        return SL_MEMCARD_FATAL_ERROR;
    const uint64_t now = (flags & SL_MEMCARD_STORE_RELOAD) && sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    sl_memcard_result r = SL_MEMCARD_READY;
    {
        const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
        bool exists = false;
        r = check_whole(store, card, flags, &exists);
        if (r == SL_MEMCARD_READY)
            r = write_whole(store, card, *held.card, exists);
        if (r == SL_MEMCARD_READY && (flags & SL_MEMCARD_STORE_RELOAD) != 0 &&
            !sonar::card::memcard_reload_card_locked(store, card, now, &raise))
            r = SL_MEMCARD_IO_ERROR;
    }
    sonar::card::memcard_raise_irq(raise);
    return r;
}

sl_memcard_result sl_memcard_store_import_image(sl_save_store store, const char* card, const void* image, size_t size,
                                                uint32_t flags) {
    if (!valid_card(store, card) || !image || !valid_flags(flags))
        return SL_MEMCARD_FATAL_ERROR;
    sl_card_image* raw = nullptr;
    const sl_card_result opened_result = sl_card_image_open(image, size, &raw);
    const std::unique_ptr<sl_card_image, decltype(&sl_card_image_close)> opened(raw, &sl_card_image_close);
    if (opened_result == SL_CARD_OUT_OF_MEMORY)
        return SL_MEMCARD_FATAL_ERROR;
    if (opened_result != SL_CARD_OK) {
        SL_WARN(log_module, "%s: the image is damaged: %s", card, sl_card_result_string(opened_result));
        return SL_MEMCARD_BROKEN;
    }
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const sl_card_image_info& info = *sl_card_image_get_info(opened.get());
    sonar::card::Header& header = held.card->header;
    std::memcpy(header.serial, info.serial, sizeof header.serial);
    header.device_id = info.device_id;
    header.size_mbits = info.size_mbits;
    header.encoding = info.encoding;
    if (const sl_memcard_result r = read_image_files(card, opened.get(), *held.card); r != SL_MEMCARD_READY)
        return r;
    const uint64_t now = (flags & SL_MEMCARD_STORE_RELOAD) && sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    sl_memcard_result r = SL_MEMCARD_READY;
    {
        const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
        bool exists = false;
        r = check_whole(store, card, flags, &exists);
        if (r == SL_MEMCARD_READY)
            r = write_whole(store, card, *held.card, exists);
        if (r == SL_MEMCARD_READY && (flags & SL_MEMCARD_STORE_RELOAD) != 0 &&
            !sonar::card::memcard_reload_card_locked(store, card, now, &raise))
            r = SL_MEMCARD_IO_ERROR;
    }
    sonar::card::memcard_raise_irq(raise);
    return r;
}

sl_memcard_result sl_memcard_store_import_gcis(sl_save_store store, const char* card, const sl_card_format_desc* format,
                                               const void* const* gcis, const size_t* sizes, uint32_t count,
                                               uint32_t flags) {
    if (!valid_card(store, card) || !format || (count != 0 && (!gcis || !sizes)) || !valid_flags(flags))
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card || !header_from_format(*format, held.card->header))
        return SL_MEMCARD_FATAL_ERROR;
    if (const sl_memcard_result r = read_gcis(card, gcis, sizes, count, *held.card); r != SL_MEMCARD_READY)
        return r;
    const uint64_t now = (flags & SL_MEMCARD_STORE_RELOAD) && sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    sl_memcard_result r = SL_MEMCARD_READY;
    {
        const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
        bool exists = false;
        r = check_whole(store, card, flags, &exists);
        if (r == SL_MEMCARD_READY)
            r = write_whole(store, card, *held.card, exists);
        if (r == SL_MEMCARD_READY && (flags & SL_MEMCARD_STORE_RELOAD) != 0 &&
            !sonar::card::memcard_reload_card_locked(store, card, now, &raise))
            r = SL_MEMCARD_IO_ERROR;
    }
    sonar::card::memcard_raise_irq(raise);
    return r;
}

sl_memcard_result sl_memcard_store_export_image(sl_save_store store, const char* card, void* buffer, size_t capacity,
                                                size_t* size) {
    if (!valid_card(store, card) || !size)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const Card& c = *held.card;
    if (const sl_memcard_result r = load_card(store, card, *held.card); r != SL_MEMCARD_READY)
        return r;
    *size = size_t{c.header.size_mbits} * SL_CARD_MBIT_BYTES;
    if (!buffer)
        return SL_MEMCARD_READY;
    if (capacity < *size)
        return SL_MEMCARD_FATAL_ERROR;
    sl_card_format_desc format{};
    format.size_mbits = c.header.size_mbits;
    format.encoding = c.header.encoding;
    format.device_id = c.header.device_id;
    std::memcpy(format.serial, c.header.serial, sizeof format.serial);
    sl_card_result r = sl_card_image_format(buffer, *size, &format);
    for (uint32_t file_no = 0; file_no < SL_CARD_MAX_FILES && r == SL_CARD_OK; ++file_no) {
        const sonar::card::StoredFile& f = c.files[file_no];
        if (f.used)
            r = sl_card_image_add_file_at(buffer, *size, &f.entry, f.gci.data() + SL_CARD_GCI_HEADER_SIZE, file_no);
    }
    if (r != SL_CARD_OK) {
        SL_WARN(log_module, "%s: the image cannot be made: %s", card, sl_card_result_string(r));
        return SL_MEMCARD_BROKEN;
    }
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_store_add_gci(sl_save_store store, const char* card, const void* gci, size_t size,
                                           uint32_t flags, uint32_t* file_no) {
    if (!valid_card(store, card) || !gci || !valid_flags(flags))
        return SL_MEMCARD_FATAL_ERROR;
    sl_card_dir_entry entry;
    if (const sl_card_result r = sl_card_gci_read(gci, size, &entry); r != SL_CARD_OK) {
        SL_WARN(log_module, "%s: the GCI is damaged: %s", card, sl_card_result_string(r));
        return SL_MEMCARD_BROKEN;
    }
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const uint64_t now = (flags & SL_MEMCARD_STORE_RELOAD) && sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    sl_memcard_result r = SL_MEMCARD_READY;
    uint32_t slot = 0;
    {
        const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
        if ((flags & SL_MEMCARD_STORE_RELOAD) == 0 && sonar::card::memcard_holds(store, card))
            return SL_MEMCARD_BUSY;
        r = load_card(store, card, *held.card);
        if (r == SL_MEMCARD_READY)
            r = place_file(*held.card, entry, flags, &slot);
        if (r == SL_MEMCARD_READY && !sonar::card::write_file(store, card, slot, entry, gci, size))
            r = SL_MEMCARD_IO_ERROR;
        if (r == SL_MEMCARD_READY && (flags & SL_MEMCARD_STORE_RELOAD) != 0 &&
            !sonar::card::memcard_reload_card_locked(store, card, now, &raise))
            r = SL_MEMCARD_IO_ERROR;
    }
    sonar::card::memcard_raise_irq(raise);
    if (r == SL_MEMCARD_READY && file_no)
        *file_no = slot;
    return r;
}

sl_memcard_result sl_memcard_store_get_gci(sl_save_store store, const char* card, uint32_t file_no, void* buffer,
                                           size_t capacity, size_t* size) {
    if (!valid_card(store, card) || file_no >= SL_CARD_MAX_FILES || !size)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    if (const sl_memcard_result r = load_card(store, card, *held.card); r != SL_MEMCARD_READY)
        return r;
    const sonar::card::StoredFile& f = held.card->files[file_no];
    if (!f.used)
        return SL_MEMCARD_NO_FILE;
    *size = f.gci.size();
    if (!buffer)
        return SL_MEMCARD_READY;
    if (capacity < f.gci.size())
        return SL_MEMCARD_FATAL_ERROR;
    std::memcpy(buffer, f.gci.data(), f.gci.size());
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_store_remove_file(sl_save_store store, const char* card, uint32_t file_no) {
    if (!valid_card(store, card) || file_no >= SL_CARD_MAX_FILES)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
    if (sonar::card::memcard_holds(store, card))
        return SL_MEMCARD_BUSY;
    if (const sl_memcard_result r = load_card(store, card, *held.card); r != SL_MEMCARD_READY)
        return r;
    if (!held.card->files[file_no].used)
        return SL_MEMCARD_NO_FILE;
    return sonar::card::remove_file_save(store, card, file_no) ? SL_MEMCARD_READY : SL_MEMCARD_IO_ERROR;
}

sl_memcard_result sl_memcard_store_remove(sl_save_store store, const char* card) {
    if (!valid_card(store, card))
        return SL_MEMCARD_FATAL_ERROR;
    const std::unique_lock<std::mutex> lock = sonar::card::memcard_lock();
    if (sonar::card::memcard_holds(store, card))
        return SL_MEMCARD_BUSY;
    sonar::card::Header header;
    const HeaderRead r = sonar::card::read_header(store, card, &header);
    if (r == HeaderRead::missing)
        return SL_MEMCARD_NO_CARD;
    if (r == HeaderRead::failed)
        return SL_MEMCARD_IO_ERROR;
    sonar::Vector<uint32_t> file_slots;
    if (!sonar::card::list_file_saves(store, card, file_slots))
        return SL_MEMCARD_IO_ERROR;
    for (uint32_t file_no : file_slots)
        if (!sonar::card::remove_file_save(store, card, file_no))
            return SL_MEMCARD_IO_ERROR;
    const sl_result removed = sl_save_remove(store, card);
    if (removed == SL_OK)
        sonar::card::bump_store_generation();
    return removed == SL_OK || removed == SL_ERROR_NOT_FOUND ? SL_MEMCARD_READY : SL_MEMCARD_IO_ERROR;
}

} // extern "C"

namespace sonar::card {

sl_memcard_result remove_file_with_reload(sl_save_store store, const char* card, uint32_t file_no) {
    if (!valid_card(store, card) || file_no >= SL_CARD_MAX_FILES)
        return SL_MEMCARD_FATAL_ERROR;
    HeldCard held;
    if (!held.card)
        return SL_MEMCARD_FATAL_ERROR;
    const uint64_t now = sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    sl_memcard_result r = SL_MEMCARD_READY;
    {
        const std::unique_lock<std::mutex> lock = memcard_lock();
        r = load_card(store, card, *held.card);
        if (r == SL_MEMCARD_READY && !held.card->files[file_no].used)
            r = SL_MEMCARD_NO_FILE;
        if (r == SL_MEMCARD_READY && !remove_file_save(store, card, file_no))
            r = SL_MEMCARD_IO_ERROR;
        if (r == SL_MEMCARD_READY && !memcard_reload_card_locked(store, card, now, &raise))
            r = SL_MEMCARD_IO_ERROR;
    }
    memcard_raise_irq(raise);
    return r;
}

} // namespace sonar::card
