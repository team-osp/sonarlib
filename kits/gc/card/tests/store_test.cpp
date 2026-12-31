// SPDX-License-Identifier: GPL-3.0-or-later
// The store API: a store's cards read and changed outside a running game, as an insert shows them, with every check
// before the first write, and refused while a slot of the kit holds the card. Each case runs on a file store below
// the build directory.
#include <sonar/endian.h>
#include <sonar/kit/card/store.h>
#ifdef SONAR_WITH_UI
#include <sonar/dev/window.h>
#include <sonar/ui.h>
#endif
#include <sonar/os.h>
#include <sonar/runtime.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

extern "C" int sl_test_card_store_c(sl_save_store store);

namespace {

using sonar::test::TempDir;

constexpr uint8_t game[4] = {'G', 'A', 'F', 'E'};
constexpr uint8_t maker[2] = {'0', '1'};

// Opens a file store at "test:<dir>", the mount "test" being the case's directory.
sl_save_store open_store(const char* dir) {
    char path[64];
    std::snprintf(path, sizeof path, "test:%s", dir);
    sl_save_store_desc desc{};
    desc.path = path;
    sl_save_store store{0};
    REQUIRE_EQ(sl_save_store_open(&desc, &store), SL_OK);
    return store;
}

// The file system with the case's directory mounted as "test:", and a file store at "test:saves", for one case.
struct Store {
    explicit Store(const char* name) : tmp(name) {
        sl_fs_desc fs{};
        fs.io_threads = 1;
        fs.flags = SL_FS_INIT_NO_USER_MOUNT;
        REQUIRE_EQ(sl_fs_init(&fs), SL_OK);
        const std::string root = tmp.str();
        const sl_mount_desc mount{.name = "test",
                                  .host_path = root.c_str(),
                                  .flags = SL_MOUNT_WRITABLE,
                                  .importer = nullptr,
                                  .importer_version = 0};
        sl_mount mounted{};
        REQUIRE_EQ(sl_fs_mount(&mount, &mounted), SL_OK);
        store = open_store("saves");
    }
    ~Store() {
        if (store.id)
            sl_save_store_close(store);
        sl_fs_shutdown();
    }
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // The host path of a file in the store's directory.
    std::string host(const std::string& file) const { return (tmp.path() / "saves" / file).string(); }

    // The store directory's files and their bytes, so a check before any write sees every byte the same.
    std::map<std::string, std::string> host_files() const {
        std::map<std::string, std::string> out;
        for (const auto& e : std::filesystem::directory_iterator(tmp.path() / "saves"))
            out[e.path().filename().string()] = sonar::test::read_host_file(e.path().string());
        return out;
    }

    bool has_save(const char* name) {
        sl_save save;
        if (sl_save_load(store, name, &save, nullptr) != SL_OK)
            return false;
        sl_save_release(save);
        return true;
    }

    void put_section(const char* name, const char* section, const void* data, size_t size) {
        const sl_save_section s{section, 1, data, size};
        sl_save_write_desc write{};
        write.name = name;
        write.sections = &s;
        write.section_count = 1;
        REQUIRE_EQ(sl_save_write(store, &write), SL_OK);
    }

    // A save's "card.gci" section, or nothing when it has none or does not load.
    std::vector<uint8_t> gci(const char* name) {
        std::vector<uint8_t> out;
        sl_save save;
        if (sl_save_load(store, name, &save, nullptr) != SL_OK)
            return out;
        sl_save_section section;
        if (sl_save_find_section(save, "card.gci", &section) == SL_OK) {
            const auto* bytes = static_cast<const uint8_t*>(section.data);
            out.assign(bytes, bytes + section.size);
        }
        sl_save_release(save);
        return out;
    }

    TempDir tmp;
    sl_save_store store{0};
};

// The kit's warnings, in the order logged.
void capture_card(void* user, const sl_log_record* record) {
    if (record->module && std::strcmp(record->module, "card") == 0)
        static_cast<std::vector<std::string>*>(user)->push_back(record->message);
}

// The library with the slots' settings bound to slot A's default `slot_a`, core os and the runtime with the test's
// thread the tick thread under a virtual clock, and the file store of Store, for one case. The kit starts at
// start().
struct Game {
    explicit Game(const char* name, const char* slot_a = nullptr) {
        REQUIRE_EQ(sl_log_add_sink(capture_card, &warnings, &sink), SL_OK);
        sl_log_set_console(0);
        sl_init_desc init{};
        init.log_level = SL_LOG_OFF;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        sl_log_set_level("card", SL_LOG_WARN);
        REQUIRE_EQ(sl_memcard_settings_bind(slot_a, nullptr), SL_OK);
        sl_os_desc os{};
        os.deterministic = 1;
        REQUIRE_EQ(sl_os_start(&os), SL_OK);
        sl_os_thread_desc thread{};
        thread.name = "test-main";
        REQUIRE_EQ(sl_os_thread_attach(&thread, &self), SL_OK);
        sl_runtime_desc runtime{};
        runtime.deterministic = 1;
        REQUIRE_EQ(sl_runtime_start(&runtime), SL_OK);
        files = new Store(name);
    }
    ~Game() {
        sl_memcard_shutdown();
        delete files;
        sl_runtime_stop();
        sl_os_thread_exit(nullptr);
        sl_os_stop();
        sl_shutdown();
        sl_log_set_level("card", SL_LOG_DEFAULT);
        sl_log_remove_sink(sink);
        sl_log_set_console(1);
    }
    Game(const Game&) = delete;
    Game& operator=(const Game&) = delete;

    sl_result start() {
        sl_memcard_desc desc{};
        desc.store = files->store;
        std::memcpy(desc.game_code, game, 4);
        std::memcpy(desc.maker_code, maker, 2);
        return sl_memcard_init(&desc);
    }
    // Waits for the next tick, whose boundary applies the settings' changes, and delivers the interrupt they raised.
    void tick() {
        REQUIRE_EQ(sl_tick_wait(nullptr), SL_OK);
        sl_os_irq_dispatch();
    }

    std::vector<std::string> warnings;
    sl_log_sink sink{};
    sl_os_thread self{};
    Store* files = nullptr;
};

// An entry of another game's public file of `blocks` blocks.
sl_card_dir_entry make_entry(const char* name, uint16_t blocks) {
    sl_card_dir_entry entry{};
    std::memcpy(entry.game_code, "GMPE", 4);
    std::memcpy(entry.maker_code, "8P", 2);
    entry.reserved0 = 0xff;
    std::memcpy(entry.file_name, name, std::strlen(name));
    entry.time = 86400;
    entry.icon_address = SL_CARD_ADDRESS_NONE;
    entry.comment_address = SL_CARD_ADDRESS_NONE;
    entry.permissions = SL_CARD_PERM_PUBLIC;
    entry.block_count = blocks;
    entry.reserved1 = 0xffff;
    return entry;
}

// `blocks` blocks, each byte of block b being `fill` plus b.
std::vector<uint8_t> make_blocks(uint16_t blocks, uint8_t fill) {
    std::vector<uint8_t> out(size_t{blocks} * SL_CARD_BLOCK_SIZE);
    for (uint16_t b = 0; b < blocks; ++b)
        std::memset(out.data() + size_t{b} * SL_CARD_BLOCK_SIZE, static_cast<uint8_t>(fill + b), SL_CARD_BLOCK_SIZE);
    return out;
}

// A GCI: the entry's 64 bytes, then the blocks.
std::vector<uint8_t> make_gci(const sl_card_dir_entry& entry, const std::vector<uint8_t>& blocks) {
    std::vector<uint8_t> gci(SL_CARD_GCI_HEADER_SIZE + blocks.size());
    sl_card_dir_entry_encode(&entry, gci.data());
    std::copy(blocks.begin(), blocks.end(), gci.begin() + SL_CARD_GCI_HEADER_SIZE);
    return gci;
}

std::vector<uint8_t> make_gci(const char* name, uint16_t blocks, uint8_t fill) {
    return make_gci(make_entry(name, blocks), make_blocks(blocks, fill));
}

bool same_entry(const sl_card_dir_entry& a, const sl_card_dir_entry& b) {
    uint8_t ea[SL_CARD_DIR_ENTRY_SIZE], eb[SL_CARD_DIR_ENTRY_SIZE];
    sl_card_dir_entry_encode(&a, ea);
    sl_card_dir_entry_encode(&b, eb);
    return std::memcmp(ea, eb, sizeof ea) == 0;
}

// A 4 Mbit card image made by formats/card, of 64 blocks with the first 5 the system's: "a" of 30 blocks at slot 0
// takes blocks 5 to 34, "b" of 20 at slot 3 blocks 35 to 54, and "a" is removed. "c" of 15 at slot 7 then takes the
// 9 blocks from 55 and, wrapping, 6 from 5, and "d" of 5 at slot 0 blocks 11 to 15. The files are d, b and c at
// slots 0, 3 and 7, of 40 blocks.
struct Image {
    Image() : bytes(4 * SL_CARD_MBIT_BYTES) {
        sl_card_format_desc format{};
        format.size_mbits = 4;
        format.device_id = 7;
        for (uint8_t i = 0; i < 32; ++i)
            format.serial[i] = static_cast<uint8_t>(i + 1);
        REQUIRE_EQ(sl_card_image_format(bytes.data(), bytes.size(), &format), SL_CARD_OK);
        const std::vector<uint8_t> a = make_blocks(30, 0x10);
        const sl_card_dir_entry a_entry = make_entry("a", 30);
        REQUIRE_EQ(sl_card_image_add_file_at(bytes.data(), bytes.size(), &a_entry, a.data(), 0), SL_CARD_OK);
        add(1, "b", 20, 0x40, 3, 35);
        REQUIRE_EQ(sl_card_image_remove_file(bytes.data(), bytes.size(), 0), SL_CARD_OK);
        add(2, "c", 15, 0x80, 7, 55);
        add(0, "d", 5, 0xc0, 0, 11);
    }

    void add(int i, const char* name, uint16_t blocks, uint8_t fill, uint32_t slot, uint16_t first_block) {
        entries[i] = make_entry(name, blocks);
        data[i] = make_blocks(blocks, fill);
        slots[i] = slot;
        REQUIRE_EQ(sl_card_image_add_file_at(bytes.data(), bytes.size(), &entries[i], data[i].data(), slot),
                   SL_CARD_OK);
        entries[i].first_block = first_block;
    }
    // The file's GCI, its entry as this image has it.
    std::vector<uint8_t> gci(size_t i) const { return make_gci(entries[i], data[i]); }

    std::vector<uint8_t> bytes;
    sl_card_dir_entry entries[3] = {};
    std::vector<uint8_t> data[3];
    uint32_t slots[3] = {};
};

struct SeenFile {
    uint32_t file_no;
    sl_card_dir_entry entry;
    std::vector<uint8_t> gci;
};

std::vector<SeenFile> files_of(sl_save_store store, const char* card, int32_t expect = SL_MEMCARD_READY) {
    std::vector<SeenFile> out;
    const auto fn = [](void* user, uint32_t file_no, const sl_card_dir_entry* entry, const void* gci,
                       size_t size) -> int {
        const auto* bytes = static_cast<const uint8_t*>(gci);
        static_cast<std::vector<SeenFile>*>(user)->push_back({file_no, *entry, {bytes, bytes + size}});
        return 0;
    };
    CHECK_EQ(sl_memcard_store_files(store, card, fn, &out), expect);
    return out;
}

std::vector<std::string> cards_of(sl_save_store store) {
    std::vector<std::string> out;
    const auto fn = [](void* user, const char* card) -> int {
        static_cast<std::vector<std::string>*>(user)->push_back(card);
        return 0;
    };
    CHECK_EQ(sl_memcard_store_cards(store, fn, &out), SL_MEMCARD_READY);
    return out;
}

std::vector<uint8_t> export_of(sl_save_store store, const char* card) {
    size_t size = 0;
    REQUIRE_EQ(sl_memcard_store_export_image(store, card, nullptr, 0, &size), SL_MEMCARD_READY);
    std::vector<uint8_t> out(size);
    REQUIRE_EQ(sl_memcard_store_export_image(store, card, out.data(), out.size(), &size), SL_MEMCARD_READY);
    return out;
}

std::vector<uint8_t> get_gci(sl_save_store store, const char* card, uint32_t file_no) {
    size_t size = 0;
    REQUIRE_EQ(sl_memcard_store_get_gci(store, card, file_no, nullptr, 0, &size), SL_MEMCARD_READY);
    std::vector<uint8_t> out(size);
    REQUIRE_EQ(sl_memcard_store_get_gci(store, card, file_no, out.data(), out.size(), &size), SL_MEMCARD_READY);
    return out;
}

} // namespace

TEST_CASE("a card is created from a format, over a cut-short remove's file saves") {
    Store s("store_create");
    // A remove cut short after the header save went, before this file save did.
    const std::vector<uint8_t> left = make_gci("left", 1, 0);
    s.put_section("card-f005", "card.gci", left.data(), left.size());
    sl_card_format_desc format{};
    format.size_mbits = 4;
    format.encoding = 1;
    format.device_id = 0x1234;
    for (uint8_t i = 0; i < 32; ++i)
        format.serial[i] = static_cast<uint8_t>(0xa0 + i);
    CHECK_EQ(sl_memcard_store_info(s.store, "card", nullptr), SL_MEMCARD_FATAL_ERROR);
    sl_card_image_info info{};
    CHECK_EQ(sl_memcard_store_info(s.store, "card", &info), SL_MEMCARD_NO_CARD);
    REQUIRE_EQ(sl_memcard_store_create(s.store, "card", &format, 0), SL_MEMCARD_READY);
    CHECK(!s.has_save("card-f005"));

    REQUIRE_EQ(sl_memcard_store_info(s.store, "card", &info), SL_MEMCARD_READY);
    CHECK(std::memcmp(info.serial, format.serial, 32) == 0);
    CHECK_EQ(info.device_id, 0x1234);
    CHECK_EQ(info.size_mbits, 4);
    CHECK_EQ(info.encoding, 1);
    CHECK_EQ(info.blocks, 59); // 4 Mbit of 8 KiB blocks, less the system's 5
    CHECK_EQ(info.free_blocks, 59);
    CHECK_EQ(info.file_count, 0);
    CHECK(files_of(s.store, "card").empty());
    CHECK(cards_of(s.store) == std::vector<std::string>{"card"});

    // Again only when replaced: size 0 is 16 Mbit, of 251 blocks.
    format.size_mbits = 0;
    CHECK_EQ(sl_memcard_store_create(s.store, "card", &format, 0), SL_MEMCARD_EXIST);
    CHECK_EQ(sl_memcard_store_create(s.store, "card", &format, SL_MEMCARD_STORE_REPLACE), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_store_info(s.store, "card", &info), SL_MEMCARD_READY);
    CHECK_EQ(info.size_mbits, 16);
    CHECK_EQ(info.blocks, 251);

    // Names, encodings and sizes the kit refuses.
    const std::map<std::string, std::string> before = s.host_files();
    CHECK_EQ(sl_memcard_store_create(s.store, "card-f001", &format, 0), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_store_create(s.store, "Card", &format, 0), SL_MEMCARD_FATAL_ERROR);
    format.encoding = 2;
    CHECK_EQ(sl_memcard_store_create(s.store, "other", &format, 0), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_store_create(s.store, "card", &format, SL_MEMCARD_STORE_REPLACE), SL_MEMCARD_FATAL_ERROR);
    format.encoding = 0;
    format.size_mbits = 3;
    CHECK_EQ(sl_memcard_store_create(s.store, "other", &format, 0), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_store_create(sl_save_store{0}, "other", &format, 0), SL_MEMCARD_FATAL_ERROR);
    CHECK(s.host_files() == before);
}

TEST_CASE("a card's name is checked as the kit checks it") {
    CHECK_EQ(sl_memcard_store_valid_name("card-a"), 1);
    const std::string longest(SL_MEMCARD_CARD_NAME_MAX_LEN, 'a');
    CHECK_EQ(longest.size(), 59u);
    CHECK_EQ(sl_memcard_store_valid_name(longest.c_str()), 1);
    CHECK_EQ(sl_memcard_store_valid_name("Card A"), 0);
    CHECK_EQ(sl_memcard_store_valid_name("card-f001"), 0);
    CHECK_EQ(sl_memcard_store_valid_name(""), 0);
    CHECK_EQ(sl_memcard_store_valid_name((longest + "a").c_str()), 0);
    CHECK_EQ(sl_memcard_store_valid_name(nullptr), 0);
}

TEST_CASE("GCIs import at slots 0 up, are each checked before any write, and replace a card keeping its backups") {
    Store s("store_gcis");
    sl_card_format_desc format{};
    format.size_mbits = 4;
    format.encoding = 1;
    format.device_id = 3;
    for (uint8_t i = 0; i < 32; ++i)
        format.serial[i] = static_cast<uint8_t>(0x40 + i);
    // z, x and y, given in that order, of 3, 2 and 1 blocks.
    const sl_card_dir_entry entries[3] = {make_entry("z", 3), make_entry("x", 2), make_entry("y", 1)};
    const std::vector<uint8_t> gcis[3] = {make_gci(entries[0], make_blocks(3, 0x10)),
                                          make_gci(entries[1], make_blocks(2, 0x20)),
                                          make_gci(entries[2], make_blocks(1, 0x30))};
    const void* data[3] = {gcis[0].data(), gcis[1].data(), gcis[2].data()};
    const size_t sizes[3] = {gcis[0].size(), gcis[1].size(), gcis[2].size()};
    REQUIRE_EQ(sl_memcard_store_import_gcis(s.store, "card", &format, data, sizes, 3, 0), SL_MEMCARD_READY);
    sl_card_image_info info{};
    REQUIRE_EQ(sl_memcard_store_info(s.store, "card", &info), SL_MEMCARD_READY);
    CHECK(std::memcmp(info.serial, format.serial, 32) == 0);
    CHECK_EQ(info.device_id, 3);
    CHECK_EQ(info.size_mbits, 4);
    CHECK_EQ(info.encoding, 1);
    CHECK_EQ(info.file_count, 3);
    CHECK_EQ(info.free_blocks, 59 - 6);
    const std::vector<SeenFile> files = files_of(s.store, "card");
    REQUIRE_EQ(files.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK_EQ(files[i].file_no, i);
        CHECK(same_entry(files[i].entry, entries[i]));
        CHECK(files[i].gci == gcis[i]);
    }

    // Each refusal before any write, over the card with SL_MEMCARD_STORE_REPLACE and as a new card.
    const std::map<std::string, std::string> before = s.host_files();
    const auto refused = [&](const std::vector<std::vector<uint8_t>>& list, uint16_t mbits) {
        std::vector<const void*> d;
        std::vector<size_t> n;
        for (const std::vector<uint8_t>& g : list) {
            d.push_back(g.data());
            n.push_back(g.size());
        }
        sl_card_format_desc f = format;
        f.size_mbits = mbits;
        const auto count = static_cast<uint32_t>(list.size());
        const int32_t over =
            sl_memcard_store_import_gcis(s.store, "card", &f, d.data(), n.data(), count, SL_MEMCARD_STORE_REPLACE);
        CHECK_EQ(sl_memcard_store_import_gcis(s.store, "new", &f, d.data(), n.data(), count, 0), over);
        CHECK(s.host_files() == before);
        return over;
    };
    CHECK_EQ(refused({gcis[0], gcis[1], make_gci(make_entry("z", 1), make_blocks(1, 0x50))}, 4), SL_MEMCARD_EXIST);
    std::vector<uint8_t> damaged = gcis[1];
    damaged.pop_back();
    CHECK_EQ(refused({gcis[0], damaged}, 4), SL_MEMCARD_BROKEN);
    std::vector<std::vector<uint8_t>> many;
    for (int i = 0; i < 128; ++i) {
        char name[8];
        std::snprintf(name, sizeof name, "f%d", i);
        many.push_back(make_gci(name, 1, 5));
    }
    CHECK_EQ(refused(many, 16), SL_MEMCARD_NO_ENTRY); // 128 blocks of the 251
    CHECK_EQ(refused({make_gci("big", 30, 6), make_gci("bigger", 30, 7)}, 4), SL_MEMCARD_INSUFFICIENT_SPACE);
    CHECK_EQ(sl_memcard_store_import_gcis(s.store, "card", &format, data, sizes, 3, 0), SL_MEMCARD_EXIST);
    CHECK(s.host_files() == before);

    // Over a card of five files: the three written over slots 0 to 2, whose old saves become their backups, and the
    // old file saves at 3 and 4 removed.
    std::vector<std::vector<uint8_t>> five;
    for (const char* name : {"a", "b", "c", "d", "e"})
        five.push_back(make_gci(name, 1, static_cast<uint8_t>(name[0])));
    std::vector<const void*> five_data;
    std::vector<size_t> five_sizes;
    for (const std::vector<uint8_t>& g : five) {
        five_data.push_back(g.data());
        five_sizes.push_back(g.size());
    }
    REQUIRE_EQ(sl_memcard_store_import_gcis(s.store, "five", &format, five_data.data(), five_sizes.data(), 5, 0),
               SL_MEMCARD_READY);
    REQUIRE_EQ(files_of(s.store, "five").size(), 5u);
    const std::map<std::string, std::string> old = s.host_files();
    REQUIRE_EQ(sl_memcard_store_import_gcis(s.store, "five", &format, data, sizes, 3, SL_MEMCARD_STORE_REPLACE),
               SL_MEMCARD_READY);
    const std::vector<SeenFile> replaced = files_of(s.store, "five");
    REQUIRE_EQ(replaced.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK_EQ(replaced[i].file_no, i);
        CHECK(replaced[i].gci == gcis[i]);
    }
    const std::map<std::string, std::string> now = s.host_files();
    for (const char* file : {"five.slsave", "five-f000.slsave", "five-f001.slsave", "five-f002.slsave"}) {
        const std::string backup = std::string(file) + ".1";
        REQUIRE(now.count(backup) == 1);
        CHECK(now.at(backup) == old.at(file));
    }
    for (const char* file : {"five-f003.slsave", "five-f004.slsave"})
        CHECK(now.count(file) == 0);
    CHECK(!s.has_save("five-f003"));
    CHECK(!s.has_save("five-f004"));
}

TEST_CASE("an image imports with its slots and entries, and exports to the same bytes again") {
    Store s("store_image");
    const Image image;
    REQUIRE_EQ(sl_memcard_store_import_image(s.store, "card", image.bytes.data(), image.bytes.size(), 0),
               SL_MEMCARD_READY);
    sl_card_image_info info{};
    REQUIRE_EQ(sl_memcard_store_info(s.store, "card", &info), SL_MEMCARD_READY);
    CHECK_EQ(info.size_mbits, 4);
    CHECK_EQ(info.device_id, 7);
    CHECK_EQ(info.serial[0], 1);
    CHECK_EQ(info.serial[31], 32);
    CHECK_EQ(info.free_blocks, 59 - 40);
    CHECK_EQ(info.file_count, 3);
    const std::vector<SeenFile> files = files_of(s.store, "card");
    REQUIRE_EQ(files.size(), 3u);
    for (size_t i = 0; i < 3; ++i) {
        CHECK_EQ(files[i].file_no, image.slots[i]);
        CHECK(same_entry(files[i].entry, image.entries[i]));
        CHECK(files[i].gci == image.gci(i));
    }
    CHECK_EQ(sl_memcard_store_import_image(s.store, "card", image.bytes.data(), image.bytes.size(), 0),
             SL_MEMCARD_EXIST);

    // The export holds the files at their slots, added in slot order to a new card: d at 5 to 9, b at 10 to 29, c at
    // 30 to 44.
    const std::vector<uint8_t> exported = export_of(s.store, "card");
    REQUIRE_EQ(exported.size(), size_t{4} * SL_CARD_MBIT_BYTES);
    sl_card_image* raw = nullptr;
    REQUIRE_EQ(sl_card_image_open(exported.data(), exported.size(), &raw), SL_CARD_OK);
    const std::unique_ptr<sl_card_image, decltype(&sl_card_image_close)> opened(raw, &sl_card_image_close);
    const sl_card_image_info* opened_info = sl_card_image_get_info(opened.get());
    CHECK_EQ(opened_info->free_blocks, 59 - 40);
    CHECK_EQ(opened_info->file_count, 3);
    CHECK_EQ(opened_info->device_id, 7);
    const uint16_t first_blocks[3] = {5, 10, 30};
    for (int i = 0; i < 3; ++i) {
        sl_card_dir_entry entry;
        REQUIRE_EQ(sl_card_image_entry(opened.get(), image.slots[i], &entry), SL_CARD_OK);
        sl_card_dir_entry expected = image.entries[i];
        expected.first_block = first_blocks[i];
        CHECK(same_entry(entry, expected));
        std::vector<uint8_t> blocks(image.data[i].size());
        REQUIRE_EQ(sl_card_image_read_file(opened.get(), image.slots[i], blocks.data(), blocks.size()), SL_CARD_OK);
        CHECK(blocks == image.data[i]);
    }
    size_t size = 0;
    std::vector<uint8_t> small(exported.size() - 1);
    CHECK_EQ(sl_memcard_store_export_image(s.store, "card", small.data(), small.size(), &size), SL_MEMCARD_FATAL_ERROR);

    // Imported and exported again: the same bytes.
    REQUIRE_EQ(sl_memcard_store_import_image(s.store, "copy", exported.data(), exported.size(), 0), SL_MEMCARD_READY);
    CHECK(export_of(s.store, "copy") == exported);
    CHECK(cards_of(s.store) == (std::vector<std::string>{"card", "copy"}));

    // A damaged image is refused.
    std::vector<uint8_t> damaged = image.bytes;
    damaged.resize(damaged.size() / 2);
    CHECK_EQ(sl_memcard_store_import_image(s.store, "half", damaged.data(), damaged.size(), 0), SL_MEMCARD_BROKEN);
    CHECK(!s.has_save("half"));
}

TEST_CASE("a GCI is added at the first free slot, read back, and replaced only when asked") {
    Store s("store_add");
    sl_card_format_desc format{};
    format.size_mbits = 4;
    REQUIRE_EQ(sl_memcard_store_create(s.store, "card", &format, 0), SL_MEMCARD_READY);
    const std::vector<uint8_t> one = make_gci("one", 2, 1);
    const std::vector<uint8_t> two = make_gci("two", 1, 2);
    uint32_t file_no = 99;
    REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card", one.data(), one.size(), 0, &file_no), SL_MEMCARD_READY);
    CHECK_EQ(file_no, 0u);
    REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card", two.data(), two.size(), 0, &file_no), SL_MEMCARD_READY);
    CHECK_EQ(file_no, 1u);
    CHECK(get_gci(s.store, "card", 0) == one);
    CHECK(get_gci(s.store, "card", 1) == two);
    size_t size = 0;
    CHECK_EQ(sl_memcard_store_get_gci(s.store, "card", 2, nullptr, 0, &size), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_store_get_gci(s.store, "card", 127, nullptr, 0, &size), SL_MEMCARD_FATAL_ERROR);
    std::vector<uint8_t> small(two.size() - 1);
    CHECK_EQ(sl_memcard_store_get_gci(s.store, "card", 1, small.data(), small.size(), &size), SL_MEMCARD_FATAL_ERROR);

    // A removed file's slot is the first free one again.
    REQUIRE_EQ(sl_memcard_store_remove_file(s.store, "card", 0), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_store_remove_file(s.store, "card", 0), SL_MEMCARD_NO_FILE);
    const std::vector<uint8_t> three = make_gci("three", 3, 3);
    REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card", three.data(), three.size(), 0, nullptr), SL_MEMCARD_READY);
    CHECK(get_gci(s.store, "card", 0) == three);

    // The same game, maker and name: refused, then put in the first's slot.
    const std::vector<uint8_t> two_again = make_gci("two", 2, 0x20);
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "card", two_again.data(), two_again.size(), 0, &file_no),
             SL_MEMCARD_EXIST);
    CHECK(get_gci(s.store, "card", 1) == two);
    REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card", two_again.data(), two_again.size(), SL_MEMCARD_STORE_REPLACE,
                                        &file_no),
               SL_MEMCARD_READY);
    CHECK_EQ(file_no, 1u);
    CHECK(get_gci(s.store, "card", 1) == two_again);

    // 3 and 2 of the 59 blocks are used: 55 more do not fit, and nothing is written; 54 do.
    const std::map<std::string, std::string> before = s.host_files();
    const std::vector<uint8_t> big = make_gci("big", 55, 4);
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "card", big.data(), big.size(), 0, nullptr),
             SL_MEMCARD_INSUFFICIENT_SPACE);
    std::vector<uint8_t> damaged = two;
    damaged.pop_back();
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "card", damaged.data(), damaged.size(), 0, nullptr), SL_MEMCARD_BROKEN);
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "none", two.data(), two.size(), 0, nullptr), SL_MEMCARD_NO_CARD);
    CHECK(s.host_files() == before);
    const std::vector<uint8_t> fits = make_gci("fits", 54, 4);
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "card", fits.data(), fits.size(), 0, &file_no), SL_MEMCARD_READY);
    CHECK_EQ(file_no, 2u);

    // A card of 127 files takes no 128th.
    std::vector<uint8_t> full(16 * SL_CARD_MBIT_BYTES);
    sl_card_format_desc full_format{};
    full_format.size_mbits = 16;
    REQUIRE_EQ(sl_card_image_format(full.data(), full.size(), &full_format), SL_CARD_OK);
    const std::vector<uint8_t> block = make_blocks(1, 5);
    for (int i = 0; i < 127; ++i) {
        char name[8];
        std::snprintf(name, sizeof name, "f%d", i);
        const sl_card_dir_entry entry = make_entry(name, 1);
        REQUIRE_EQ(sl_card_image_add_file(full.data(), full.size(), &entry, block.data(), nullptr), SL_CARD_OK);
    }
    REQUIRE_EQ(sl_memcard_store_import_image(s.store, "full", full.data(), full.size(), 0), SL_MEMCARD_READY);
    const std::map<std::string, std::string> full_before = s.host_files();
    const std::vector<uint8_t> last = make_gci("last", 1, 6);
    CHECK_EQ(sl_memcard_store_add_gci(s.store, "full", last.data(), last.size(), 0, nullptr), SL_MEMCARD_NO_ENTRY);
    CHECK(s.host_files() == full_before);
}

TEST_CASE("the store API shows a card as the kit's insert does") {
    Game g("store_insert");
    Store& s = *g.files;
    sl_card_format_desc format{};
    REQUIRE_EQ(sl_memcard_store_create(s.store, "card-a", &format, 0), SL_MEMCARD_READY);
    const std::vector<uint8_t> good = make_gci("good", 1, 1);
    REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card-a", good.data(), good.size(), 0, nullptr), SL_MEMCARD_READY);

    // As memcard_test's damaged file saves: one with the good one's name, one not a GCI, one too big to fit, one past
    // the directory, and one whose name is no file save's.
    s.put_section("card-a-f001", "card.gci", good.data(), good.size());
    const uint8_t junk[5] = {1, 2, 3, 4, 5};
    s.put_section("card-a-f002", "card.gci", junk, sizeof junk);
    const std::vector<uint8_t> big = make_gci("big", 251, 2);
    s.put_section("card-a-f003", "card.gci", big.data(), big.size());
    const std::vector<uint8_t> extra = make_gci("extra", 1, 3);
    s.put_section("card-a-f127", "card.gci", extra.data(), extra.size());
    s.put_section("card-a-fx", "card.gci", extra.data(), extra.size());

    g.warnings.clear();
    const std::vector<SeenFile> files = files_of(s.store, "card-a");
    REQUIRE_EQ(files.size(), 1u);
    CHECK_EQ(files[0].file_no, 0u);
    CHECK(files[0].gci == good);
    const std::vector<std::string> logged = {
        "card-a-f001: the card has another file of its name",
        "card-a-f002: not a card file",
        "card-a-f003: 251 blocks do not fit the card",
        "card-a-f127: directory slot 127 is past the card's last",
    };
    CHECK(g.warnings == logged);
    g.warnings.clear();
    std::vector<uint8_t> exported(16 * SL_CARD_MBIT_BYTES);
    size_t size = 0;
    REQUIRE_EQ(sl_memcard_store_export_image(s.store, "card-a", exported.data(), exported.size(), &size),
               SL_MEMCARD_READY);
    CHECK_EQ(size, exported.size());
    CHECK(g.warnings == logged);
    sl_card_image* raw = nullptr;
    REQUIRE_EQ(sl_card_image_open(exported.data(), exported.size(), &raw), SL_CARD_OK);
    const std::unique_ptr<sl_card_image, decltype(&sl_card_image_close)> opened(raw, &sl_card_image_close);
    const sl_card_image_info* opened_info = sl_card_image_get_info(opened.get());
    CHECK_EQ(opened_info->file_count, 1);
    CHECK_EQ(opened_info->free_blocks, 250);
    // Left in the store.
    for (const char* name : {"card-a-f001", "card-a-f002", "card-a-f003", "card-a-f127", "card-a-fx"})
        CHECK(s.has_save(name));

    // The kit's insert shows the same files, entries and bytes, of this card, of an imported image, and of imported
    // GCIs.
    const Image image;
    REQUIRE_EQ(sl_memcard_store_import_image(s.store, "card-b", image.bytes.data(), image.bytes.size(), 0),
               SL_MEMCARD_READY);
    const std::vector<uint8_t> gcis[2] = {make_gci("one", 2, 0x60), make_gci("two", 3, 0x70)};
    const void* gci_data[2] = {gcis[0].data(), gcis[1].data()};
    const size_t gci_sizes[2] = {gcis[0].size(), gcis[1].size()};
    REQUIRE_EQ(sl_memcard_store_import_gcis(s.store, "card-c", &format, gci_data, gci_sizes, 2, 0), SL_MEMCARD_READY);
    REQUIRE_EQ(g.start(), SL_OK);
    for (const char* card : {"card-a", "card-b", "card-c"}) {
        const std::vector<SeenFile> shown = files_of(s.store, card);
        sl_memcard_card_desc desc{.name = card, .size_mbits = 0};
        REQUIRE_EQ(sl_memcard_insert(0, &desc), SL_OK);
        REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
        size_t next = 0;
        for (uint32_t file_no = 0; file_no < SL_CARD_MAX_FILES; ++file_no) {
            sl_card_dir_entry entry;
            const int32_t r = sl_memcard_get_entry(0, file_no, &entry);
            if (next < shown.size() && shown[next].file_no == file_no) {
                CHECK_EQ(r, SL_MEMCARD_READY);
                CHECK(same_entry(entry, shown[next].entry));
                sl_memcard_file file;
                REQUIRE_EQ(sl_memcard_open_slot(0, file_no, &file), SL_MEMCARD_READY);
                std::vector<uint8_t> bytes(SL_CARD_GCI_HEADER_SIZE + file.length);
                sl_card_dir_entry_encode(&entry, bytes.data());
                REQUIRE_EQ(
                    sl_memcard_read(&file, bytes.data() + SL_CARD_GCI_HEADER_SIZE, file.length, 0, nullptr, nullptr),
                    SL_MEMCARD_READY);
                CHECK(bytes == shown[next].gci);
                ++next;
            } else {
                CHECK_EQ(r, SL_MEMCARD_NO_FILE);
            }
        }
        CHECK_EQ(next, shown.size());
        sl_memcard_eject(0);
    }
}

TEST_CASE("a card a slot holds is busy for every change through its store") {
    Game g("store_busy", "card-a");
    Store& s = *g.files;
    REQUIRE_EQ(g.start(), SL_OK);
    char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1];
    REQUIRE_EQ(sl_memcard_get_card(0, name, sizeof name), SL_MEMCARD_READY);
    const sl_save_store other = open_store("other");
    const Image image;
    const std::vector<uint8_t> gci = make_gci("one", 1, 1);
    const void* gci_data = gci.data();
    const size_t gci_size = gci.size();
    sl_card_format_desc format{};

    // Every changing call, in the order a test of each needs: a card, a file, an image over them, then removed.
    const auto changes = [&](sl_save_store store) {
        std::vector<int32_t> out;
        out.push_back(sl_memcard_store_create(store, "card-a", &format, SL_MEMCARD_STORE_REPLACE));
        out.push_back(sl_memcard_store_add_gci(store, "card-a", gci.data(), gci.size(), 0, nullptr));
        out.push_back(sl_memcard_store_remove_file(store, "card-a", 0));
        out.push_back(sl_memcard_store_import_image(store, "card-a", image.bytes.data(), image.bytes.size(),
                                                    SL_MEMCARD_STORE_REPLACE));
        out.push_back(
            sl_memcard_store_import_gcis(store, "card-a", &format, &gci_data, &gci_size, 1, SL_MEMCARD_STORE_REPLACE));
        out.push_back(sl_memcard_store_remove(store, "card-a"));
        return out;
    };
    const std::vector<int32_t> busy(6, SL_MEMCARD_BUSY);
    const std::vector<int32_t> done(6, SL_MEMCARD_READY);

    // Put in by the slot's setting: busy through its store, not through another.
    CHECK(changes(s.store) == busy);
    sl_card_image_info info{};
    CHECK_EQ(sl_memcard_store_info(s.store, "card-a", &info), SL_MEMCARD_READY);
    CHECK(changes(other) == done);
    REQUIRE_EQ(sl_settings_set_string(sl_settings_find("kit.card.slot_a"), ""), SL_OK);
    g.tick();
    REQUIRE_EQ(sl_memcard_get_card(0, name, sizeof name), SL_MEMCARD_NO_CARD);
    CHECK(changes(s.store) == done);

    // Put in by sl_memcard_insert, which writes the card the store lacks.
    sl_memcard_card_desc desc{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &desc), SL_OK);
    CHECK(changes(s.store) == busy);
    sl_memcard_eject(0);
    CHECK(changes(s.store) == done);
    sl_save_store_close(other);
}

TEST_CASE("a store failure part way leaves every save whole") {
    Game g("store_order");
    Store& s = *g.files;
    const Image image;

    // The third file save's temporary file cannot be written: d and b are written, c is not.
    std::filesystem::create_directories(s.host("card-f007.slsave.tmp"));
    CHECK_EQ(sl_memcard_store_import_image(s.store, "card", image.bytes.data(), image.bytes.size(), 0),
             SL_MEMCARD_IO_ERROR);
    CHECK(s.has_save("card"));
    CHECK(s.gci("card-f000") == image.gci(0));
    CHECK(s.gci("card-f003") == image.gci(1));
    CHECK(!s.has_save("card-f007"));
    REQUIRE_EQ(g.start(), SL_OK);
    sl_memcard_card_desc desc{.name = "card", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &desc), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    uint32_t mbits = 0;
    CHECK_EQ(sl_memcard_probe(0, &mbits, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(mbits, 4u);
    sl_card_dir_entry entry;
    CHECK_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK(same_entry(entry, image.entries[0]));
    CHECK_EQ(sl_memcard_get_entry(0, 3, &entry), SL_MEMCARD_READY);
    CHECK(same_entry(entry, image.entries[1]));
    CHECK_EQ(sl_memcard_get_entry(0, 7, &entry), SL_MEMCARD_NO_FILE);
    sl_memcard_eject(0);

    // A replace writes over the old saves, which become their backups.
    std::filesystem::remove(s.host("card-f007.slsave.tmp"));
    REQUIRE_EQ(sl_memcard_store_import_image(s.store, "card", image.bytes.data(), image.bytes.size(),
                                             SL_MEMCARD_STORE_REPLACE),
               SL_MEMCARD_READY);
    for (const char* file : {"card.slsave.1", "card-f000.slsave.1", "card-f003.slsave.1"})
        CHECK(sonar::test::host_exists(s.host(file)));
    CHECK(!sonar::test::host_exists(s.host("card-f007.slsave.1")));
    CHECK(s.gci("card-f007") == image.gci(2));

    // A closed store refuses every call, and nothing is written.
    const std::map<std::string, std::string> before = s.host_files();
    const sl_save_store closed = s.store;
    sl_save_store_close(closed);
    s.store = sl_save_store{0};
    const std::vector<uint8_t> gci = make_gci("one", 1, 1);
    sl_card_format_desc format{};
    sl_card_image_info info{};
    std::vector<uint8_t> buffer(image.bytes.size());
    size_t size = 0;
    const auto no_card = [](void*, const char*) -> int { return 0; };
    const auto no_file = [](void*, uint32_t, const sl_card_dir_entry*, const void*, size_t) -> int { return 0; };
    CHECK_EQ(sl_memcard_store_cards(closed, no_card, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_info(closed, "card", &info), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_files(closed, "card", no_file, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_create(closed, "card", &format, SL_MEMCARD_STORE_REPLACE), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_create(closed, "new", &format, 0), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(
        sl_memcard_store_import_image(closed, "card", image.bytes.data(), image.bytes.size(), SL_MEMCARD_STORE_REPLACE),
        SL_MEMCARD_IO_ERROR);
    const void* gci_data = gci.data();
    const size_t gci_size = gci.size();
    CHECK_EQ(sl_memcard_store_import_gcis(closed, "card", &format, &gci_data, &gci_size, 1, SL_MEMCARD_STORE_REPLACE),
             SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_import_gcis(closed, "new", &format, &gci_data, &gci_size, 1, 0), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_export_image(closed, "card", buffer.data(), buffer.size(), &size), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_add_gci(closed, "card", gci.data(), gci.size(), 0, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_get_gci(closed, "card", 0, buffer.data(), buffer.size(), &size), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_remove_file(closed, "card", 0), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_store_remove(closed, "card"), SL_MEMCARD_IO_ERROR);
    CHECK(s.host_files() == before);
}

TEST_CASE("store.h is valid C, and needs only a store") {
    Store s("store_c");
    CHECK_EQ(sl_test_card_store_c(s.store), 0);
}

// A file's banner is its save's picture: C8 with its palette, or RGB5A3, decoded to RGBA8.
TEST_CASE("a file's banner, C8 or RGB5A3, becomes its save's picture; a file with none gives none") {
    Store s("store_banner");
    sl_card_format_desc format{};
    format.size_mbits = 4;
    REQUIRE_EQ(sl_memcard_store_create(s.store, "card", &format, 0), SL_MEMCARD_READY);

    // C8: the first row of 8x4 tiles (rows 0 to 3, 384 bytes) index 5, green; the rest index 6, blue.
    sl_card_dir_entry c8 = make_entry("c8", 1);
    c8.icon_address = 0;
    c8.banner_format = SL_CARD_GRAPHIC_C8;
    std::vector<uint8_t> c8_blocks = make_blocks(1, 0);
    std::memset(c8_blocks.data(), 6, 96 * 32);
    std::memset(c8_blocks.data(), 5, 384);
    std::memset(c8_blocks.data() + 96 * 32, 0, 512);
    sl_store_be16(c8_blocks.data() + 96 * 32 + 2 * 5, 0x83e0); // RGB555 green
    sl_store_be16(c8_blocks.data() + 96 * 32 + 2 * 6, 0x801f); // blue
    // RGB5A3: every pixel opaque red.
    sl_card_dir_entry rgb = make_entry("rgb", 1);
    rgb.icon_address = 0;
    rgb.banner_format = SL_CARD_GRAPHIC_RGB5A3;
    std::vector<uint8_t> rgb_blocks = make_blocks(1, 0);
    for (size_t i = 0; i < 96 * 32; ++i)
        sl_store_be16(rgb_blocks.data() + 2 * i, 0xfc00);
    const std::vector<uint8_t> gcis[3] = {make_gci(c8, c8_blocks), make_gci(rgb, rgb_blocks),
                                          make_gci("none", 1, 0x40)};
    for (const std::vector<uint8_t>& gci : gcis)
        REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card", gci.data(), gci.size(), 0, nullptr), SL_MEMCARD_READY);

    // Each save's picture, or none.
    auto picture = [&](const char* name, std::vector<uint8_t>& out) {
        sl_save save{0};
        REQUIRE_EQ(sl_save_load(s.store, name, &save, nullptr), SL_OK);
        sl_save_metadata metadata{};
        REQUIRE_EQ(sl_save_get_metadata(save, &metadata), SL_OK);
        out.clear();
        if (metadata.image_rgba8) {
            CHECK_EQ(metadata.image_width, 96u);
            CHECK_EQ(metadata.image_height, 32u);
            const auto* p = static_cast<const uint8_t*>(metadata.image_rgba8);
            out.assign(p, p + size_t{metadata.image_width} * metadata.image_height * 4);
        }
        sl_save_release(save);
    };
    auto pixel = [](const std::vector<uint8_t>& image, uint32_t x, uint32_t y) {
        const uint8_t* p = image.data() + (size_t{y} * 96 + x) * 4;
        return uint32_t{p[0]} << 24 | uint32_t{p[1]} << 16 | uint32_t{p[2]} << 8 | p[3];
    };
    std::vector<uint8_t> image;
    picture("card-f000", image);
    REQUIRE_EQ(image.size(), size_t{96 * 32 * 4});
    CHECK_EQ(pixel(image, 0, 0), 0x00ff00ffu);
    CHECK_EQ(pixel(image, 95, 3), 0x00ff00ffu);
    CHECK_EQ(pixel(image, 0, 4), 0x0000ffffu);
    CHECK_EQ(pixel(image, 95, 31), 0x0000ffffu);
    picture("card-f001", image);
    REQUIRE_EQ(image.size(), size_t{96 * 32 * 4});
    CHECK_EQ(pixel(image, 0, 0), 0xff0000ffu);
    CHECK_EQ(pixel(image, 50, 20), 0xff0000ffu);
    picture("card-f002", image);
    CHECK(image.empty());
}

#ifdef SONAR_WITH_UI
TEST_CASE("memcard UI registration attaches the card manager section to the overlay Saves page") {
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    {
        Store s("memcard_ui");
        sl_card_format_desc format{};
        format.size_mbits = 16;
        REQUIRE_EQ(sl_memcard_store_create(s.store, "card_a", &format, 0), SL_MEMCARD_READY);
        REQUIRE_EQ(sl_memcard_store_create(s.store, "card_b", &format, 0), SL_MEMCARD_READY);
        const std::vector<uint8_t> gci = make_gci("CHAR_SAVE", 2, 0x5A);
        REQUIRE_EQ(sl_memcard_store_add_gci(s.store, "card_b", gci.data(), gci.size(), 0, nullptr), SL_MEMCARD_READY);

        sl_ui_desc udesc{};
        REQUIRE_EQ(sl_ui_init(&udesc), SL_OK);
        REQUIRE_EQ(sl_memcard_ui_register(s.store), SL_OK);
        // Re-registering replaces the existing section cleanly.
        REQUIRE_EQ(sl_memcard_ui_register(s.store), SL_OK);
        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
        REQUIRE_EQ(sl_ui_show(), SL_OK);

        sl_ui_frame_desc fdesc{};
        fdesc.width = 1280;
        fdesc.height = 720;
        fdesc.delta_seconds = 1.0f / 60.0f;
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);

        // Dropping an external .raw memory card image asks the player without altering card_a or card_b.
        size_t raw_size = 0;
        (void)sl_memcard_store_export_image(s.store, "card_b", nullptr, 0, &raw_size);
        REQUIRE(raw_size > 0);
        std::vector<uint8_t> raw(raw_size);
        REQUIRE_EQ(sl_memcard_store_export_image(s.store, "card_b", raw.data(), raw.size(), &raw_size),
                   SL_MEMCARD_READY);
        const std::filesystem::path raw_path = s.tmp.path() / "card_a.raw";
        {
            std::FILE* fp = std::fopen(raw_path.string().c_str(), "wb");
            REQUIRE(fp != nullptr);
            REQUIRE_EQ(std::fwrite(raw.data(), 1, raw.size(), fp), raw.size());
            std::fclose(fp);
        }
        sl_ui_event drop{};
        drop.type = SL_UI_EVENT_DROP_FILE;
        const std::string raw_str = raw_path.string();
        drop.text = raw_str.c_str();
        REQUIRE_EQ(sl_ui_handle_event(&drop), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        // Existing card_a must still be untouched (0 files) while waiting for user choice.
        sl_card_image_info card_a_info{};
        REQUIRE_EQ(sl_memcard_store_info(s.store, "card_a", &card_a_info), SL_MEMCARD_READY);
        CHECK_EQ(card_a_info.file_count, 0u);
        // Pressing Enter accepts the primary action ("Import as New Memory Card") which picks "card_a-2", keeping
        // card_a completely intact.
        sl_ui_event enter{};
        enter.type = SL_UI_EVENT_KEY;
        enter.code = SL_INPUT_KEY_RETURN;
        enter.down = 1;
        REQUIRE_EQ(sl_ui_handle_event(&enter), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        REQUIRE_EQ(sl_memcard_store_info(s.store, "card_a", &card_a_info), SL_MEMCARD_READY);
        CHECK_EQ(card_a_info.file_count, 0u);
        sl_card_image_info imported_info{};
        REQUIRE_EQ(sl_memcard_store_info(s.store, "card_a-2", &imported_info), SL_MEMCARD_READY);
        CHECK_EQ(imported_info.file_count, 1u);

        // Dropping a Dolphin GCI folder imports all valid .gci files into a new card while skipping .deleted files.
        const std::filesystem::path gci_dir = s.tmp.path() / "Card A";
        std::filesystem::create_directories(gci_dir);
        auto make_game_gci = [](const char game_code[4], const char maker_code[2], const char* fname, uint8_t fill) {
            std::vector<uint8_t> out = make_gci(fname, 1, fill);
            std::memcpy(out.data(), game_code, 4);
            std::memcpy(out.data() + 4, maker_code, 2);
            return out;
        };
        const std::vector<uint8_t> sys_gci = make_game_gci("G001", "AA", "SYS_SAVE", 0x11);
        const std::vector<uint8_t> chr_gci = make_game_gci("G001", "AA", "CHAR_SAVE", 0x22);
        const std::vector<uint8_t> other_gci = make_game_gci("G002", "BB", "OTHER_SAVE", 0x33);
        auto write_bin = [](const std::filesystem::path& p, const std::vector<uint8_t>& data) {
            std::FILE* fp = std::fopen(p.string().c_str(), "wb");
            REQUIRE(fp != nullptr);
            REQUIRE_EQ(std::fwrite(data.data(), 1, data.size(), fp), data.size());
            std::fclose(fp);
        };
        write_bin(gci_dir / "AA-G001-SYS_SAVE.gci", sys_gci);
        write_bin(gci_dir / "AA-G001-CHAR_SAVE.gci", chr_gci);
        write_bin(gci_dir / "BB-G002-OTHER_SAVE.gci", other_gci);
        write_bin(gci_dir / "BB-G002-old.gci.deleted", other_gci);

        const std::string gci_dir_str = gci_dir.string();
        drop.text = gci_dir_str.c_str();
        REQUIRE_EQ(sl_ui_handle_event(&drop), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        REQUIRE_EQ(sl_ui_handle_event(&enter), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        sl_card_image_info folder_info{};
        REQUIRE_EQ(sl_memcard_store_info(s.store, "card_a-3", &folder_info), SL_MEMCARD_READY);
        CHECK_EQ(folder_info.file_count, 3u);

        // Dropping a single CHAR_SAVE.gci automatically groups its sibling G001AA save(s) in the same folder
        // into one new card (2 files: SYS_SAVE + CHAR_SAVE), excluding unrelated G002 saves.
        const std::string chr_drop_str = (gci_dir / "AA-G001-CHAR_SAVE.gci").string();
        drop.text = chr_drop_str.c_str();
        REQUIRE_EQ(sl_ui_handle_event(&drop), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        REQUIRE_EQ(sl_ui_handle_event(&enter), 1);
        REQUIRE_EQ(sl_ui_frame(&fdesc), SL_OK);
        sl_card_image_info set_info{};
        REQUIRE_EQ(sl_memcard_store_info(s.store, "g001_card_a", &set_info), SL_MEMCARD_READY);
        CHECK_EQ(set_info.file_count, 2u);

        sl_memcard_ui_unregister();
        sl_ui_shutdown();
    }
    sl_shutdown();
}
#endif
