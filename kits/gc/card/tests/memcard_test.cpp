// SPDX-License-Identifier: GPL-3.0-or-later
// The virtual memory card: the card library's results and their order, callbacks in interrupt context at the next
// dispatch, files reached by owner and permission, and every change in the save store, where a card read back is the
// card written.
#include <sonar/endian.h>
#include <sonar/kit/card/card.h>
#include <sonar/kit/card/store.h>
#include <sonar/os.h>
#include <sonar/runtime.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

extern "C" int sl_test_card_memcard_c(void);

namespace {

constexpr uint8_t game[4] = {'G', 'A', 'F', 'E'};
constexpr uint8_t maker[2] = {'0', '1'};

struct Completion {
    uint32_t slot;
    int32_t result;
    bool in_interrupt;
};

void record(void* user, uint32_t slot, sl_memcard_result result) {
    static_cast<std::vector<Completion>*>(user)->push_back({slot, result, sl_os_is_irq_active() != 0});
}

// A call made on a thread that is not a game thread, where a busy slot is no dispatch point.
template <class Call>
int32_t off_game_thread(Call call) {
    int32_t result = 0;
    std::thread([&] { result = call(); }).join();
    return result;
}

// Core os started deterministically with the test's thread a game thread, a memory store, and the kit started for
// the game above, for one case.
struct Boot {
    explicit Boot(bool with_store = true, uint16_t encoding = 0) {
        sl_os_desc desc{};
        sl_os_calendar start{};
        desc.deterministic = 1;
        desc.time_fn = [](void* user) { return static_cast<std::atomic<uint64_t>*>(user)->load(); };
        desc.time_user = &ns;
        start.year = 2000;
        start.month = 1;
        start.day = 1;
        desc.start_calendar = &start;
        started = sl_os_start(&desc) == SL_OK;
        sl_os_thread_desc thread{};
        thread.name = "test-main";
        attached = started && sl_os_thread_attach(&thread, &self) == SL_OK;
        if (with_store) {
            sl_save_store_desc store_desc{};
            store_desc.flags = SL_SAVE_STORE_MEMORY | SL_SAVE_STORE_NO_BACKUPS;
            store_ok = sl_save_store_open(&store_desc, &store) == SL_OK;
        }
        kit_ok = attached && start_kit(encoding) == SL_OK;
    }
    ~Boot() {
        sl_memcard_shutdown();
        if (store.id)
            sl_save_store_close(store);
        if (attached)
            sl_os_thread_exit(nullptr);
        sl_os_stop();
    }
    Boot(const Boot&) = delete;
    Boot& operator=(const Boot&) = delete;

    sl_result start_kit(uint16_t encoding) {
        sl_memcard_desc desc{};
        desc.store = store;
        std::memcpy(desc.game_code, game, 4);
        std::memcpy(desc.maker_code, maker, 2);
        desc.encoding = encoding;
        desc.views = views;
        desc.view_count = view_count;
        return sl_memcard_init(&desc);
    }
    // Restarts the kit on the same store, as the next run of the game.
    sl_result restart(uint16_t encoding = 0) {
        sl_memcard_shutdown();
        return start_kit(encoding);
    }
    // Restarts it with views of the game's files.
    sl_result start_views(const sl_memcard_view* v, uint32_t count) {
        views = v;
        view_count = count;
        return restart();
    }

    // Inserts and mounts a card, without callbacks.
    bool mount(uint32_t slot = 0, const char* name = "card-a", uint16_t mbits = 0) {
        sl_memcard_card_desc card{.name = name, .size_mbits = mbits};
        return sl_memcard_insert(slot, &card) == SL_OK &&
               sl_memcard_mount(slot, record, &detached, nullptr, nullptr) == SL_MEMCARD_READY;
    }

    void dispatch() { sl_os_irq_dispatch(); }
    void set_seconds(uint64_t seconds) { ns.store(seconds * 1000000000u); }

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

    // A file save's GCI as the store holds it: what export copies. Empty when there is none.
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

    std::atomic<uint64_t> ns{0};
    sl_os_thread self{};
    sl_save_store store{0};
    bool started = false;
    bool attached = false;
    bool store_ok = false;
    bool kit_ok = false;
    std::vector<Completion> done;
    std::vector<Completion> detached;
    const sl_memcard_view* views = nullptr;
    uint32_t view_count = 0;
};

// A GCI of another game's file of `blocks` blocks, each block's bytes its index.
std::vector<uint8_t> foreign_gci(const char* name, uint8_t permissions, uint16_t blocks) {
    sl_card_dir_entry entry{};
    std::memcpy(entry.game_code, "GMPE", 4);
    std::memcpy(entry.maker_code, "8P", 2);
    entry.reserved0 = 0xff;
    std::memcpy(entry.file_name, name, std::strlen(name));
    entry.icon_address = SL_CARD_ADDRESS_NONE;
    entry.comment_address = SL_CARD_ADDRESS_NONE;
    entry.permissions = permissions;
    entry.first_block = 5;
    entry.block_count = blocks;
    entry.reserved1 = 0xffff;
    std::vector<uint8_t> gci(SL_CARD_GCI_HEADER_SIZE + size_t{blocks} * SL_CARD_BLOCK_SIZE);
    sl_card_dir_entry_encode(&entry, gci.data());
    for (uint16_t b = 0; b < blocks; ++b)
        std::memset(gci.data() + SL_CARD_GCI_HEADER_SIZE + size_t{b} * SL_CARD_BLOCK_SIZE, b, SL_CARD_BLOCK_SIZE);
    return gci;
}

// ---- Views ----

// A toy view's calls, and the console bytes its last to_console started from: the kit's console bytes, which no
// call reads while the file is covered.
struct ToyView {
    int to_host = 0;
    int to_console = 0;
    std::vector<uint8_t> console_in;
};

// The toy layout: a file of two blocks holding a big-endian u32 at 0, a 16-bit checksum at 4 that makes the file's
// 16-bit words sum to 0, a big-endian u16 at the second block's start, and holes the view leaves as they are.
constexpr uint32_t toy_length = 2 * SL_CARD_BLOCK_SIZE;
constexpr uint32_t toy_sum_at = 4;
constexpr uint32_t toy_u16_at = SL_CARD_BLOCK_SIZE;

uint16_t host16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
uint32_t host32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
void put_host16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
void put_host32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }

// What a file's 16-bit words sum to: big-endian words in the console's bytes, native ones in the host's.
uint16_t console_sum(const uint8_t* bytes, size_t length) {
    uint16_t sum = 0;
    for (size_t i = 0; i < length; i += 2)
        sum = static_cast<uint16_t>(sum + sl_load_be16(bytes + i));
    return sum;
}
uint16_t host_sum(const uint8_t* bytes, size_t length) {
    uint16_t sum = 0;
    for (size_t i = 0; i < length; i += 2)
        sum = static_cast<uint16_t>(sum + host16(bytes + i));
    return sum;
}

// The toy view, by hand. Its checksum carries what the words sum to, so it is valid in one layout exactly when it is
// valid in the other.
void toy_to_host(void* user, const sl_card_dir_entry*, const void* console, void* host, uint32_t length) {
    ++static_cast<ToyView*>(user)->to_host;
    const auto* c = static_cast<const uint8_t*>(console);
    auto* h = static_cast<uint8_t*>(host);
    put_host32(h, sl_load_be32(c));
    put_host16(h + toy_u16_at, sl_load_be16(c + toy_u16_at));
    put_host16(h + toy_sum_at, 0);
    put_host16(h + toy_sum_at, static_cast<uint16_t>(console_sum(c, length) - host_sum(h, length)));
}

void toy_to_console(void* user, const sl_card_dir_entry*, const void* host, void* console, uint32_t length) {
    auto* view = static_cast<ToyView*>(user);
    const auto* h = static_cast<const uint8_t*>(host);
    auto* c = static_cast<uint8_t*>(console);
    ++view->to_console;
    view->console_in.assign(c, c + length);
    sl_store_be32(c, host32(h));
    sl_store_be16(c + toy_u16_at, host16(h + toy_u16_at));
    sl_store_be16(c + toy_sum_at, 0);
    sl_store_be16(c + toy_sum_at, static_cast<uint16_t>(host_sum(h, length) - console_sum(c, length)));
}

// A file's host bytes in the toy layout: its holes `hole`, the fields given, and a valid checksum.
std::vector<uint8_t> toy_host(uint32_t u32, uint16_t u16, uint8_t hole = 0) {
    std::vector<uint8_t> host(toy_length, hole);
    put_host32(host.data(), u32);
    put_host16(&host[toy_u16_at], u16);
    put_host16(&host[toy_sum_at], 0);
    put_host16(&host[toy_sum_at], static_cast<uint16_t>(0 - host_sum(host.data(), toy_length)));
    return host;
}

// A GCI of the game's file in the toy layout, made by hand: the u32 0x12345678, the u16 0xBEEF, a valid checksum,
// and holes of 0xA5.
std::vector<uint8_t> toy_gci(const char* name) {
    sl_card_dir_entry entry{};
    std::memcpy(entry.game_code, game, 4);
    std::memcpy(entry.maker_code, maker, 2);
    entry.reserved0 = 0xff;
    std::memcpy(entry.file_name, name, std::strlen(name));
    entry.icon_address = SL_CARD_ADDRESS_NONE;
    entry.comment_address = SL_CARD_ADDRESS_NONE;
    entry.permissions = SL_CARD_PERM_PUBLIC;
    entry.block_count = 2;
    entry.reserved1 = 0xffff;
    std::vector<uint8_t> gci(SL_CARD_GCI_HEADER_SIZE + toy_length, 0xa5);
    sl_card_dir_entry_encode(&entry, gci.data());
    uint8_t* blocks = gci.data() + SL_CARD_GCI_HEADER_SIZE;
    sl_store_be32(blocks, 0x12345678);
    sl_store_be16(blocks + toy_u16_at, 0xbeef);
    sl_store_be16(blocks + toy_sum_at, 0);
    sl_store_be16(blocks + toy_sum_at, static_cast<uint16_t>(0 - console_sum(blocks, toy_length)));
    return gci;
}

// Whether every byte of the toy layout's holes is `hole`.
bool toy_holes(const uint8_t* bytes, uint8_t hole) {
    for (uint32_t i = toy_sum_at + 2; i < toy_length; ++i)
        if ((i < toy_u16_at || i >= toy_u16_at + 2) && bytes[i] != hole)
            return false;
    return true;
}

// The second toy view: the file's bytes as they are, but for a big-endian u16 where its data starts, after its
// banner and icons (sl_card_graphics_layout).
uint32_t data_at(const sl_card_dir_entry* entry) {
    sl_card_graphics graphics;
    sl_card_graphics_layout(entry, &graphics);
    return graphics.data;
}

void data_to_host(void* user, const sl_card_dir_entry* entry, const void* console, void* host, uint32_t length) {
    ++static_cast<ToyView*>(user)->to_host;
    const uint32_t at = data_at(entry);
    std::memcpy(host, console, length);
    put_host16(static_cast<uint8_t*>(host) + at, sl_load_be16(static_cast<const uint8_t*>(console) + at));
}

void data_to_console(void* user, const sl_card_dir_entry* entry, const void* host, void* console, uint32_t length) {
    auto* view = static_cast<ToyView*>(user);
    auto* c = static_cast<uint8_t*>(console);
    const uint32_t at = data_at(entry);
    ++view->to_console;
    view->console_in.assign(c, c + length);
    std::memcpy(console, host, length);
    sl_store_be16(c + at, host16(static_cast<const uint8_t*>(host) + at));
}

// The blocks of a GCI, or none.
std::vector<uint8_t> blocks_of(const std::vector<uint8_t>& gci) {
    if (gci.size() < SL_CARD_GCI_HEADER_SIZE)
        return {};
    return std::vector<uint8_t>(gci.begin() + SL_CARD_GCI_HEADER_SIZE, gci.end());
}

} // namespace

TEST_CASE("a new card is formatted into the store, probed, mounted and measured") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_probe(0, nullptr, nullptr), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_probe(2, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);

    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);
    CHECK(boot.has_save("card-a"));
    CHECK_EQ(sl_memcard_insert(0, &card), SL_ERROR_BUSY);
    CHECK_EQ(sl_memcard_insert(1, &card), SL_ERROR_BUSY); // one card, one slot
    sl_memcard_card_desc bad{.name = "Card A", .size_mbits = 0};
    CHECK_EQ(sl_memcard_insert(1, &bad), SL_ERROR_INVALID_ARGUMENT);
    sl_memcard_card_desc odd_size{.name = "card-b", .size_mbits = 12};
    CHECK_EQ(sl_memcard_insert(1, &odd_size), SL_ERROR_INVALID_ARGUMENT);

    uint32_t mbits = 0, sector = 0;
    CHECK_EQ(sl_memcard_probe(0, &mbits, &sector), SL_MEMCARD_READY);
    CHECK_EQ(mbits, 16u);
    CHECK_EQ(sector, SL_CARD_BLOCK_SIZE);
    // Probing needs no mount; everything else does.
    CHECK_EQ(sl_memcard_free_space(0, nullptr, nullptr), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_check(0, nullptr, nullptr), SL_MEMCARD_READY);
    uint32_t bytes = 0, files = 0;
    CHECK_EQ(sl_memcard_free_space(0, &bytes, &files), SL_MEMCARD_READY);
    CHECK_EQ(bytes, 251u * SL_CARD_BLOCK_SIZE);
    CHECK_EQ(files, 127u);
    CHECK_EQ(sl_memcard_unmount(0), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_free_space(0, nullptr, nullptr), SL_MEMCARD_NO_CARD);

    // The card's name, into a buffer that fits every name.
    char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1] = "x";
    CHECK_EQ(sl_memcard_get_card(0, name, sizeof name), SL_MEMCARD_READY);
    CHECK_EQ(std::string(name), "card-a");
    CHECK_EQ(sl_memcard_get_card(1, name, sizeof name), SL_MEMCARD_NO_CARD);
    CHECK_EQ(std::string(name), "");
    name[0] = 'x';
    CHECK_EQ(sl_memcard_get_card(0, name, sizeof name - 1), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(name[0], '\0');
    CHECK_EQ(sl_memcard_get_card(0, nullptr, sizeof name), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_get_card(0, name, 0), SL_MEMCARD_FATAL_ERROR);

    sl_memcard_card_desc big{.name = "card-b", .size_mbits = 128};
    REQUIRE_EQ(sl_memcard_insert(1, &big), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(1, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_free_space(1, &bytes, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(bytes, 2043u * SL_CARD_BLOCK_SIZE);
}

TEST_CASE("a file is created, written, read and found again on the card the store gives back") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    boot.set_seconds(100);
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "Animal Crossing", 2 * SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr),
               SL_MEMCARD_READY);
    CHECK_EQ(file.slot, 0u);
    CHECK_EQ(file.file_no, 0u);
    CHECK_EQ(file.length, 2 * SL_CARD_BLOCK_SIZE);
    CHECK(boot.has_save("card-a-f000"));

    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE);
    CHECK_EQ(sl_memcard_read(&file, block.data(), SL_MEMCARD_READ_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(block[0], 0xff);
    CHECK_EQ(block[SL_MEMCARD_READ_SIZE - 1], 0xff);

    sl_card_dir_entry entry{};
    REQUIRE_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK(std::memcmp(entry.game_code, game, 4) == 0);
    CHECK(std::memcmp(entry.maker_code, maker, 2) == 0);
    CHECK(std::strncmp(reinterpret_cast<const char*>(entry.file_name), "Animal Crossing", SL_CARD_NAME_MAX_LEN) == 0);
    CHECK_EQ(entry.permissions, SL_CARD_PERM_PUBLIC);
    CHECK_EQ(entry.block_count, 2);
    CHECK_EQ(entry.first_block, 0);
    CHECK_EQ(entry.time, 100u);
    CHECK_EQ(entry.icon_address, SL_CARD_ADDRESS_NONE);
    CHECK_EQ(entry.comment_address, SL_CARD_ADDRESS_NONE);
    CHECK_EQ(entry.reserved0, 0xff);
    CHECK_EQ(entry.reserved1, 0xffff);

    boot.set_seconds(250);
    for (size_t i = 0; i < block.size(); ++i)
        block[i] = static_cast<uint8_t>(i * 7);
    CHECK_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK_EQ(entry.time, 250u);
    uint32_t bytes = 0, files = 0;
    CHECK_EQ(sl_memcard_free_space(0, &bytes, &files), SL_MEMCARD_READY);
    CHECK_EQ(bytes, 249u * SL_CARD_BLOCK_SIZE);
    CHECK_EQ(files, 126u);

    // The file's save is its GCI.
    sl_save save;
    REQUIRE_EQ(sl_save_load(boot.store, "card-a-f000", &save, nullptr), SL_OK);
    sl_save_section section;
    REQUIRE_EQ(sl_save_find_section(save, "card.gci", &section), SL_OK);
    sl_card_dir_entry stored{};
    CHECK_EQ(sl_card_gci_read(section.data, section.size, &stored), SL_CARD_OK);
    CHECK_EQ(stored.time, 250u);
    CHECK(std::memcmp(static_cast<const uint8_t*>(section.data) + SL_CARD_GCI_HEADER_SIZE + SL_CARD_BLOCK_SIZE,
                      block.data(), SL_CARD_BLOCK_SIZE) == 0);
    sl_save_release(save);

    // Ejected and inserted again, after the game restarts, the card holds the same file.
    sl_memcard_eject(0);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_open(0, "Animal Crossing", &file), SL_MEMCARD_NO_CARD);
    REQUIRE_EQ(boot.restart(), SL_OK);
    REQUIRE(boot.mount());
    sl_memcard_file again{};
    REQUIRE_EQ(sl_memcard_open(0, "Animal Crossing", &again), SL_MEMCARD_READY);
    CHECK_EQ(again.file_no, 0u);
    CHECK_EQ(again.length, 2 * SL_CARD_BLOCK_SIZE);
    std::vector<uint8_t> read(SL_CARD_BLOCK_SIZE);
    CHECK_EQ(sl_memcard_read(&again, read.data(), SL_CARD_BLOCK_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_READY);
    CHECK(read == block);
    CHECK_EQ(sl_memcard_free_space(0, &bytes, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(bytes, 249u * SL_CARD_BLOCK_SIZE);
}

TEST_CASE("a call given a callback returns at once and completes at the next dispatch in interrupt context") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(1, &card), SL_OK);
    CHECK_EQ(sl_memcard_mount(1, nullptr, nullptr, record, &boot.done), SL_MEMCARD_READY);
    CHECK_EQ(off_game_thread([] { return sl_memcard_get_result(1); }), SL_MEMCARD_BUSY);
    CHECK_EQ(
        off_game_thread([] { return sl_memcard_create(1, "save", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr); }),
        SL_MEMCARD_BUSY);
    CHECK_EQ(off_game_thread([] { return sl_memcard_unmount(1); }), SL_MEMCARD_BUSY);
    CHECK(boot.done.empty());
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].slot, 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_READY);
    CHECK(boot.done[0].in_interrupt);
    CHECK_EQ(sl_memcard_get_result(1), SL_MEMCARD_READY);

    sl_memcard_file file{};
    CHECK_EQ(sl_memcard_create(1, "save", SL_CARD_BLOCK_SIZE, &file, record, &boot.done), SL_MEMCARD_READY);
    // The work is done when the call returns; only the callback waits.
    CHECK_EQ(file.length, SL_CARD_BLOCK_SIZE);
    CHECK(boot.has_save("card-a-f000"));
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 2u);
    CHECK_EQ(boot.done[1].result, SL_MEMCARD_READY);

    // An error that keeps a call from starting is returned and never called back.
    CHECK_EQ(sl_memcard_create(1, "save", SL_CARD_BLOCK_SIZE, nullptr, record, &boot.done), SL_MEMCARD_EXIST);
    CHECK_EQ(sl_memcard_get_result(1), SL_MEMCARD_EXIST);
    boot.dispatch();
    CHECK_EQ(boot.done.size(), 2u);

    // A mount that finds a wrong encoding starts, and calls back with it.
    sl_memcard_eject(1);
    REQUIRE_EQ(boot.restart(1), SL_OK);
    REQUIRE_EQ(sl_memcard_insert(1, &card), SL_OK);
    CHECK_EQ(sl_memcard_mount(1, nullptr, nullptr, record, &boot.done), SL_MEMCARD_READY);
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 3u);
    CHECK_EQ(boot.done[2].result, SL_MEMCARD_ENCODING);
    CHECK_EQ(sl_memcard_get_result(1), SL_MEMCARD_ENCODING);
    // Mounted all the same; formatting takes the console's encoding.
    CHECK_EQ(sl_memcard_format(1, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(1, "save", nullptr), SL_MEMCARD_NO_FILE);
    CHECK(!boot.has_save("card-a-f000"));
    sl_memcard_eject(1);
    REQUIRE_EQ(sl_memcard_insert(1, &card), SL_OK);
    CHECK_EQ(sl_memcard_mount(1, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
}

TEST_CASE("arguments and space are checked in the card library's order") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount(0, "small", 4)); // 59 data blocks
    const char long_name[] = "a name of thirty-three characters";
    static_assert(sizeof long_name == 34);
    CHECK_EQ(sl_memcard_create(0, long_name, 0, nullptr, nullptr, nullptr), SL_MEMCARD_NAME_TOO_LONG);
    CHECK_EQ(sl_memcard_create(0, "a", 0, nullptr, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_create(0, "a", 100, nullptr, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_create(0, "a", 60 * SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr),
             SL_MEMCARD_INSUFFICIENT_SPACE);
    sl_memcard_file file{};
    CHECK_EQ(sl_memcard_create(0, "a", 59 * SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    // A full card still says EXIST first.
    CHECK_EQ(sl_memcard_create(0, "a", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_EXIST);
    CHECK_EQ(sl_memcard_create(0, "b", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_INSUFFICIENT_SPACE);
    // A name of exactly 32 bytes fits.
    CHECK_EQ(sl_memcard_open(0, "abcdefghijklmnopqrstuvwxyz012345", nullptr), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_open(0, long_name, nullptr), SL_MEMCARD_NO_FILE);

    uint8_t buffer[SL_CARD_BLOCK_SIZE] = {};
    CHECK_EQ(sl_memcard_read(&file, buffer, 100, 0, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_read(&file, buffer, SL_MEMCARD_READ_SIZE, 1, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_read(&file, buffer, SL_MEMCARD_READ_SIZE, 59 * SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_LIMIT);
    CHECK_EQ(sl_memcard_read(&file, buffer, SL_MEMCARD_READ_SIZE, 59 * SL_CARD_BLOCK_SIZE - SL_MEMCARD_READ_SIZE,
                             nullptr, nullptr),
             SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_write(&file, buffer, SL_MEMCARD_READ_SIZE, 0, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_write(&file, buffer, SL_CARD_BLOCK_SIZE, 59 * SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_LIMIT);
    CHECK_EQ(sl_memcard_read(&file, nullptr, 0, 0, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file gone{0, 5, SL_CARD_BLOCK_SIZE};
    CHECK_EQ(sl_memcard_read(&gone, buffer, SL_MEMCARD_READ_SIZE, 0, nullptr, nullptr), SL_MEMCARD_NO_FILE);
    sl_memcard_file out_of_range{0, 127, SL_CARD_BLOCK_SIZE};
    CHECK_EQ(sl_memcard_read(&out_of_range, buffer, SL_MEMCARD_READ_SIZE, 0, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_FATAL_ERROR);

    // Every directory slot used.
    REQUIRE(boot.mount(1, "big", 128));
    char name[8];
    for (int i = 0; i < 127; ++i) {
        std::snprintf(name, sizeof name, "f%d", i);
        REQUIRE_EQ(sl_memcard_create(1, name, SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    }
    CHECK_EQ(sl_memcard_create(1, "more", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_NO_ENTRY);
    uint32_t files = 1;
    CHECK_EQ(sl_memcard_free_space(1, nullptr, &files), SL_MEMCARD_READY);
    CHECK_EQ(files, 0u);
    CHECK_EQ(sl_memcard_delete(1, "f40", nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(!boot.has_save("big-f040"));
    CHECK_EQ(sl_memcard_create(1, "more", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(file.file_no, 40u);
}

TEST_CASE("another game's file is reached by slot, and only read, and only when public") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    const std::vector<uint8_t> shared = foreign_gci("party", SL_CARD_PERM_PUBLIC, 2);
    const std::vector<uint8_t> secret = foreign_gci("secret", 0, 1);
    boot.put_section("card-a-f003", "card.gci", shared.data(), shared.size());
    boot.put_section("card-a-f007", "card.gci", secret.data(), secret.size());
    REQUIRE(boot.mount());

    CHECK_EQ(sl_memcard_open(0, "party", nullptr), SL_MEMCARD_NO_FILE);
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_open_slot(0, 3, &file), SL_MEMCARD_READY);
    CHECK_EQ(file.length, 2 * SL_CARD_BLOCK_SIZE);
    uint8_t buffer[SL_CARD_BLOCK_SIZE];
    CHECK_EQ(sl_memcard_read(&file, buffer, SL_MEMCARD_READ_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_READY);
    CHECK_EQ(buffer[0], 1);
    sl_card_dir_entry entry{};
    REQUIRE_EQ(sl_memcard_get_entry(0, 3, &entry), SL_MEMCARD_READY);
    CHECK_EQ(entry.first_block, 5); // as its GCI had it
    CHECK_EQ(sl_memcard_write(&file, buffer, SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_NO_PERMISSION);
    CHECK_EQ(sl_memcard_delete_slot(0, 3, nullptr, nullptr), SL_MEMCARD_NO_PERMISSION);
    CHECK_EQ(sl_memcard_set_permissions(0, 3, 0, nullptr, nullptr), SL_MEMCARD_NO_PERMISSION);
    CHECK_EQ(sl_memcard_set_graphics(0, 3, &entry, nullptr, nullptr), SL_MEMCARD_NO_PERMISSION);

    CHECK_EQ(sl_memcard_open_slot(0, 7, &file), SL_MEMCARD_NO_PERMISSION);
    CHECK_EQ(sl_memcard_get_entry(0, 7, &entry), SL_MEMCARD_NO_PERMISSION);
    CHECK_EQ(sl_memcard_open_slot(0, 1, &file), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_open_slot(0, 127, &file), SL_MEMCARD_FATAL_ERROR);

    // Their blocks count, and the first free slot is taken around them; the same name is the game's own file.
    uint32_t bytes = 0, files = 0;
    CHECK_EQ(sl_memcard_free_space(0, &bytes, &files), SL_MEMCARD_READY);
    CHECK_EQ(bytes, 248u * SL_CARD_BLOCK_SIZE);
    CHECK_EQ(files, 125u);
    CHECK_EQ(sl_memcard_create(0, "party", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(file.file_no, 0u);
}

TEST_CASE("a slot set to another game's codes finds, changes and creates that game's files") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    const std::vector<uint8_t> secret = foreign_gci("secret", 0, 1);
    boot.put_section("card-a-f007", "card.gci", secret.data(), secret.size());
    const uint8_t* other_game = reinterpret_cast<const uint8_t*>("GMPE");
    const uint8_t* other_maker = reinterpret_cast<const uint8_t*>("8P");
    REQUIRE_EQ(sl_memcard_set_owner(0, other_game, other_maker), SL_MEMCARD_READY); // before any card
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_open(0, "secret", &file), SL_MEMCARD_READY);
    CHECK_EQ(file.file_no, 7u);
    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 9);
    CHECK_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_create(0, "theirs", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    sl_card_dir_entry entry{};
    REQUIRE_EQ(sl_memcard_get_entry(0, file.file_no, &entry), SL_MEMCARD_READY);
    CHECK_EQ(std::memcmp(entry.game_code, "GMPE", 4), 0);
    CHECK_EQ(std::memcmp(entry.maker_code, "8P", 2), 0);

    // NULL takes the game's codes back: the other game's secret file is out of reach again.
    REQUIRE_EQ(sl_memcard_set_owner(0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(0, "secret", nullptr), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_open_slot(0, 7, nullptr), SL_MEMCARD_NO_PERMISSION);

    // The codes stay through a mount, as the disk ID did.
    REQUIRE_EQ(sl_memcard_set_owner(0, other_game, other_maker), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_unmount(0), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(0, "secret", nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(1, "secret", nullptr), SL_MEMCARD_NO_CARD);
    CHECK_EQ(sl_memcard_set_owner(2, other_game, other_maker), SL_MEMCARD_FATAL_ERROR);
}

TEST_CASE("a mounted card's serial is its header's, and a format gives it a new one") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    uint8_t serial[32] = {};
    CHECK_EQ(sl_memcard_get_serial(0, serial), SL_MEMCARD_NO_CARD);
    REQUIRE(boot.mount());
    REQUIRE_EQ(sl_memcard_get_serial(0, serial), SL_MEMCARD_READY);
    uint8_t expected[32] = {};
    sl_memcard_store_new_serial("card-a", 0, expected);
    CHECK_EQ(std::memcmp(serial, expected, sizeof serial), 0);
    CHECK_EQ(sl_memcard_get_serial(0, nullptr), SL_MEMCARD_READY);

    boot.set_seconds(5);
    REQUIRE_EQ(sl_memcard_format(0, nullptr, nullptr), SL_MEMCARD_READY);
    uint8_t formatted[32] = {};
    REQUIRE_EQ(sl_memcard_get_serial(0, formatted), SL_MEMCARD_READY);
    CHECK(std::memcmp(serial, formatted, sizeof serial) != 0);
    CHECK_EQ(sl_memcard_get_serial(2, serial), SL_MEMCARD_FATAL_ERROR);
}

TEST_CASE("files are renamed, deleted and given graphics, entries and permissions") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "one", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_create(0, "two", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_READY);

    CHECK_EQ(sl_memcard_rename(0, "one", "two", nullptr, nullptr), SL_MEMCARD_EXIST);
    CHECK_EQ(sl_memcard_rename(0, "one", "one", nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_rename(0, "none", "three", nullptr, nullptr), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_rename(0, "one", "a name of thirty-three characters", nullptr, nullptr),
             SL_MEMCARD_NAME_TOO_LONG);
    boot.set_seconds(30);
    CHECK_EQ(sl_memcard_rename(0, "one", "three", nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file renamed{};
    CHECK_EQ(sl_memcard_open(0, "one", nullptr), SL_MEMCARD_NO_FILE);
    REQUIRE_EQ(sl_memcard_open(0, "three", &renamed), SL_MEMCARD_READY);
    CHECK_EQ(renamed.file_no, file.file_no);

    sl_card_dir_entry graphics{};
    graphics.banner_format = SL_CARD_GRAPHIC_RGB5A3;
    graphics.icon_address = 0;
    graphics.icon_formats = SL_CARD_GRAPHIC_C8;
    graphics.icon_speeds = 3;
    graphics.comment_address = SL_CARD_BLOCK_SIZE - 64;
    graphics.permissions = 0; // ignored
    boot.set_seconds(40);
    CHECK_EQ(sl_memcard_set_graphics(0, 0, &graphics, nullptr, nullptr), SL_MEMCARD_READY);
    sl_card_dir_entry entry{};
    REQUIRE_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK_EQ(entry.banner_format, SL_CARD_GRAPHIC_RGB5A3);
    CHECK_EQ(entry.icon_address, 0u);
    CHECK_EQ(entry.icon_formats, SL_CARD_GRAPHIC_C8);
    CHECK_EQ(entry.icon_speeds, 3);
    CHECK_EQ(entry.comment_address, SL_CARD_BLOCK_SIZE - 64);
    CHECK_EQ(entry.permissions, SL_CARD_PERM_PUBLIC);
    CHECK_EQ(entry.time, 40u);
    graphics.comment_address = SL_CARD_BLOCK_SIZE - 63;
    CHECK_EQ(sl_memcard_set_graphics(0, 0, &graphics, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);
    graphics.comment_address = SL_CARD_ADDRESS_NONE;
    graphics.icon_address = SL_MEMCARD_READ_SIZE;
    CHECK_EQ(sl_memcard_set_graphics(0, 0, &graphics, nullptr, nullptr), SL_MEMCARD_FATAL_ERROR);

    CHECK_EQ(sl_memcard_set_permissions(0, 0, SL_CARD_PERM_GLOBAL, nullptr, nullptr), SL_MEMCARD_NO_PERMISSION);
    boot.set_seconds(50);
    CHECK_EQ(sl_memcard_set_permissions(0, 0, SL_CARD_PERM_NO_COPY, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK_EQ(entry.permissions, SL_CARD_PERM_NO_COPY);
    CHECK_EQ(entry.time, 40u);

    // The raw entry: anything but where the blocks are, but not another file's name.
    sl_card_dir_entry raw = entry;
    std::memset(raw.file_name, 0, sizeof raw.file_name);
    std::memcpy(raw.file_name, "two", 3);
    CHECK_EQ(sl_memcard_set_entry(0, 0, &raw, nullptr, nullptr), SL_MEMCARD_EXIST);
    std::memcpy(raw.file_name, "six", 3);
    raw.time = 7;
    raw.copy_count = 2;
    raw.block_count = 9;
    raw.first_block = 77;
    CHECK_EQ(sl_memcard_set_entry(0, 0, &raw, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_READY);
    CHECK_EQ(entry.time, 7u);
    CHECK_EQ(entry.copy_count, 2);
    CHECK_EQ(entry.block_count, 1);
    CHECK_EQ(entry.first_block, 0);
    CHECK_EQ(sl_memcard_open(0, "six", nullptr), SL_MEMCARD_READY);

    CHECK_EQ(sl_memcard_delete(0, "three", nullptr, nullptr), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_delete(0, "six", record, &boot.done), SL_MEMCARD_READY);
    CHECK(!boot.has_save("card-a-f000"));
    CHECK_EQ(off_game_thread([&] { return sl_memcard_get_entry(0, 0, &entry); }), SL_MEMCARD_BUSY);
    boot.dispatch();
    CHECK_EQ(sl_memcard_get_entry(0, 0, &entry), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_delete_slot(0, 1, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_delete_slot(0, 1, nullptr, nullptr), SL_MEMCARD_NO_FILE);
}

TEST_CASE("a busy slot delivers the pending completion on a game thread") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);

    // A game polling the result sees the callback run first, in interrupt context, as normal mode ran it.
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, record, &boot.done), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_READY);
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_READY);
    CHECK(boot.done[0].in_interrupt);

    // Any other call on the busy slot does the same, then proceeds.
    REQUIRE_EQ(sl_memcard_create(0, "one", SL_CARD_BLOCK_SIZE, nullptr, record, &boot.done), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_create(0, "two", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(boot.done.size(), 2u);
    CHECK_EQ(boot.done[1].result, SL_MEMCARD_READY);

    // With interrupts disabled nothing is delivered and the slot stays busy, as on the console.
    REQUIRE_EQ(sl_memcard_delete(0, "two", record, &boot.done), SL_MEMCARD_READY);
    const int previous = sl_os_irq_disable();
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_BUSY);
    CHECK_EQ(sl_memcard_unmount(0), SL_MEMCARD_BUSY);
    sl_os_irq_restore(previous);
    CHECK_EQ(boot.done.size(), 2u);
    CHECK_EQ(sl_memcard_unmount(0), SL_MEMCARD_READY);
    REQUIRE_EQ(boot.done.size(), 3u);
    CHECK_EQ(boot.done[2].result, SL_MEMCARD_READY);
}

TEST_CASE("ejecting a mounted card calls its detach callback after a pending operation's") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    CHECK_EQ(sl_memcard_create(0, "save", SL_CARD_BLOCK_SIZE, nullptr, record, &boot.done), SL_MEMCARD_READY);
    sl_memcard_eject(0);
    CHECK_EQ(off_game_thread([] { return sl_memcard_get_result(0); }), SL_MEMCARD_BUSY);
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_READY);
    REQUIRE_EQ(boot.detached.size(), 1u);
    CHECK_EQ(boot.detached[0].slot, 0u);
    CHECK_EQ(boot.detached[0].result, SL_MEMCARD_NO_CARD);
    CHECK(boot.detached[0].in_interrupt);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_NO_CARD);
    // The file was written before the eject.
    CHECK(boot.has_save("card-a-f000"));

    // An unmounted card ejects without a call.
    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);
    sl_memcard_eject(0);
    boot.dispatch();
    CHECK_EQ(boot.detached.size(), 1u);
}

TEST_CASE("a damaged header save breaks the card until it is formatted; damaged file saves are skipped") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    const uint8_t junk[5] = {1, 2, 3, 4, 5};
    boot.put_section("card-a", "card.header", junk, sizeof junk);
    REQUIRE_EQ(sl_memcard_create(0, "x", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_NO_CARD);
    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);
    CHECK_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_BROKEN);
    CHECK_EQ(sl_memcard_check(0, record, &boot.done), SL_MEMCARD_READY);
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_BROKEN);
    CHECK_EQ(sl_memcard_format(0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_check(0, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_eject(0);

    // Files: one good, one not a GCI, one past the directory, one with the good one's name, one too big to fit.
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_create(0, "good", SL_CARD_BLOCK_SIZE, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_eject(0);
    sl_save save;
    REQUIRE_EQ(sl_save_load(boot.store, "card-a-f000", &save, nullptr), SL_OK);
    sl_save_section section;
    REQUIRE_EQ(sl_save_find_section(save, "card.gci", &section), SL_OK);
    boot.put_section("card-a-f001", "card.gci", section.data, section.size);
    sl_save_release(save);
    boot.put_section("card-a-f002", "card.gci", junk, sizeof junk);
    const std::vector<uint8_t> big = foreign_gci("big", SL_CARD_PERM_PUBLIC, 251);
    boot.put_section("card-a-f003", "card.gci", big.data(), big.size());
    const std::vector<uint8_t> extra = foreign_gci("extra", SL_CARD_PERM_PUBLIC, 1);
    boot.put_section("card-a-f127", "card.gci", extra.data(), extra.size());
    boot.put_section("card-a-fx", "card.gci", extra.data(), extra.size());

    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    uint32_t files = 0;
    CHECK_EQ(sl_memcard_free_space(0, nullptr, &files), SL_MEMCARD_READY);
    CHECK_EQ(files, 126u);
    CHECK_EQ(sl_memcard_open(0, "good", nullptr), SL_MEMCARD_READY);
    // Left in the store.
    CHECK(boot.has_save("card-a-f002"));
    // Formatting removes every file save of the card, shown or not, and no other save.
    CHECK_EQ(sl_memcard_format(0, nullptr, nullptr), SL_MEMCARD_READY);
    for (const char* name : {"card-a-f000", "card-a-f001", "card-a-f002", "card-a-f003", "card-a-f127"})
        CHECK(!boot.has_save(name));
    CHECK(boot.has_save("card-a-fx"));
    CHECK(boot.has_save("card-a"));
}

TEST_CASE("a change the store refuses leaves the card as it was") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "save", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    sl_save_store_close(boot.store);
    boot.store = sl_save_store{0};

    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 0x5a);
    CHECK_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_read(&file, block.data(), SL_MEMCARD_READ_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(block[0], 0xff);
    CHECK_EQ(sl_memcard_rename(0, "save", "other", nullptr, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_open(0, "save", nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_create(0, "new", SL_CARD_BLOCK_SIZE, nullptr, record, &boot.done), SL_MEMCARD_READY);
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_open(0, "new", nullptr), SL_MEMCARD_NO_FILE);
    uint32_t files = 0;
    CHECK_EQ(sl_memcard_free_space(0, nullptr, &files), SL_MEMCARD_READY);
    CHECK_EQ(files, 126u);
    CHECK_EQ(sl_memcard_delete(0, "save", nullptr, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK_EQ(sl_memcard_open(0, "save", nullptr), SL_MEMCARD_READY);

    sl_memcard_eject(0);
    sl_memcard_card_desc card{.name = "card-b", .size_mbits = 0};
    CHECK_EQ(sl_memcard_insert(0, &card), SL_ERROR_IO);
    CHECK_EQ(sl_memcard_probe(0, nullptr, nullptr), SL_MEMCARD_NO_CARD);
}

TEST_CASE("without a store the cards live in memory") {
    Boot boot(false);
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "save", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 3);
    CHECK_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    block.assign(block.size(), 0);
    CHECK_EQ(sl_memcard_read(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(block[100], 3);
    CHECK_EQ(sl_memcard_format(0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(0, "save", nullptr), SL_MEMCARD_NO_FILE);
    sl_memcard_eject(0);
    REQUIRE(boot.mount());
    CHECK_EQ(sl_memcard_open(0, "save", nullptr), SL_MEMCARD_NO_FILE);
}

TEST_CASE("a view's file reads in the host's layout, a part at a time") {
    ToyView toy;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    const std::vector<uint8_t> gci = toy_gci("toy-save");
    boot.put_section("card-a-f000", "card.gci", gci.data(), gci.size());
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_open(0, "toy-save", &file), SL_MEMCARD_READY);

    // The second block's u16 first, without a read of the first block.
    uint8_t part[SL_MEMCARD_READ_SIZE];
    CHECK_EQ(sl_memcard_read(&file, part, sizeof part, toy_u16_at, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(host16(part), 0xbeef);
    CHECK_EQ(part[2], 0); // a hole, as to_host leaves it
    CHECK_EQ(sl_memcard_read(&file, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(host32(part), 0x12345678u);
    CHECK_EQ(part[toy_sum_at + 2], 0);
    std::vector<uint8_t> host(toy_length);
    CHECK_EQ(sl_memcard_read(&file, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(host_sum(host.data(), toy_length), 0); // the checksum valid in the host's layout too
    CHECK(toy_holes(host.data(), 0));
    CHECK_EQ(toy.to_host, 1); // one host copy serves every read
    CHECK_EQ(toy.to_console, 0);
}

TEST_CASE("a write converts the whole file and keeps the console bytes no field covers") {
    ToyView toy;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    const std::vector<uint8_t> gci = toy_gci("toy-save");
    boot.put_section("card-a-f000", "card.gci", gci.data(), gci.size());
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_open(0, "toy-save", &file), SL_MEMCARD_READY);
    std::vector<uint8_t> host(toy_length);
    REQUIRE_EQ(sl_memcard_read(&file, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);

    // Block 1 alone, with a new u16; the game keeps its words' sum with a word of its own beside it.
    put_host16(&host[toy_u16_at], 0x1234);
    put_host16(&host[toy_u16_at + 2], static_cast<uint16_t>(0xbeef - 0x1234));
    REQUIRE_EQ(host_sum(host.data(), toy_length), 0);
    CHECK_EQ(
        sl_memcard_write(&file, &host[SL_CARD_BLOCK_SIZE], SL_CARD_BLOCK_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
        SL_MEMCARD_READY);
    std::vector<uint8_t> console = blocks_of(boot.gci("card-a-f000"));
    REQUIRE_EQ(console.size(), toy_length);
    CHECK_EQ(sl_load_be16(&console[toy_u16_at]), 0x1234);
    CHECK_EQ(sl_load_be32(console.data()), 0x12345678u);
    CHECK(toy_holes(console.data(), 0xa5)); // both blocks' holes as the console wrote them
    CHECK_EQ(console_sum(console.data(), toy_length), 0);

    // Written again with a wrong checksum: the console's is wrong by as much.
    put_host16(&host[toy_sum_at], static_cast<uint16_t>(host16(&host[toy_sum_at]) + 1));
    CHECK_EQ(sl_memcard_write(&file, host.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    console = blocks_of(boot.gci("card-a-f000"));
    REQUIRE_EQ(console.size(), toy_length);
    CHECK_EQ(console_sum(console.data(), toy_length), 1);
    CHECK(toy_holes(console.data(), 0xa5));
    CHECK_EQ(toy.to_host, 1);
    CHECK_EQ(toy.to_console, 2);
}

TEST_CASE("a file read and never written exports as it came") {
    ToyView toy;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    const std::vector<uint8_t> gci = toy_gci("toy-save");
    boot.put_section("card-a-f000", "card.gci", gci.data(), gci.size());
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_open(0, "toy-save", &file), SL_MEMCARD_READY);
    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE);
    CHECK_EQ(sl_memcard_read(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_read(&file, block.data(), SL_CARD_BLOCK_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
             SL_MEMCARD_READY);
    CHECK_EQ(toy.to_host, 1);
    sl_memcard_eject(0);
    CHECK(boot.gci("card-a-f000") == gci);
}

TEST_CASE("a file comes back the same after a write, an eject and an insert") {
    ToyView toy;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "toy-save", toy_length, &file, nullptr, nullptr), SL_MEMCARD_READY);
    const std::vector<uint8_t> written = toy_host(0xcafef00d, 0x0102, 0x77);
    CHECK_EQ(sl_memcard_write(&file, written.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);

    sl_memcard_eject(0);
    REQUIRE(boot.mount());
    REQUIRE_EQ(sl_memcard_open(0, "toy-save", &file), SL_MEMCARD_READY);
    std::vector<uint8_t> host(toy_length);
    CHECK_EQ(sl_memcard_read(&file, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(host32(host.data()), 0xcafef00du);
    CHECK_EQ(host16(&host[toy_u16_at]), 0x0102);
    CHECK_EQ(host_sum(host.data(), toy_length), 0);
    CHECK(toy_holes(host.data(), 0)); // the game's 0x77 never reached the console
    CHECK_EQ(toy.to_host, 2);         // the write's copy, and the one after the insert
}

TEST_CASE("which view covers a file") {
    ToyView toy, longer;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy},
                                     {"toy-long", toy_to_host, toy_to_console, &longer}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 2), SL_OK);
    const std::vector<uint8_t> party = foreign_gci("toy-party", SL_CARD_PERM_PUBLIC, 2);
    boot.put_section("card-a-f009", "card.gci", party.data(), party.size());
    REQUIRE(boot.mount());
    sl_memcard_file one{}, two{}, plain{}, foreign{};
    REQUIRE_EQ(sl_memcard_create(0, "toy-1", toy_length, &one, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_create(0, "toy-long-1", toy_length, &two, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_create(0, "plain", toy_length, &plain, nullptr, nullptr), SL_MEMCARD_READY);
    uint8_t part[SL_MEMCARD_READ_SIZE];

    // The longer prefix wins.
    CHECK_EQ(sl_memcard_read(&two, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(longer.to_host, 1);
    CHECK_EQ(toy.to_host, 0);
    CHECK_EQ(sl_memcard_read(&one, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(toy.to_host, 1);
    CHECK_EQ(longer.to_host, 1);

    // A file no view covers, and another game's public file under a view's prefix, read as their bytes.
    CHECK_EQ(sl_memcard_read(&plain, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(part[toy_sum_at + 2], 0xff);
    REQUIRE_EQ(sl_memcard_open_slot(0, 9, &foreign), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_read(&foreign, part, sizeof part, SL_CARD_BLOCK_SIZE, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(part[0], 1);
    CHECK_EQ(toy.to_host + longer.to_host, 2);

    // A rename within one prefix keeps the host copy, and converts again.
    const std::vector<uint8_t> written = toy_host(0xcafef00d, 0x0102);
    CHECK_EQ(sl_memcard_write(&one, written.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_rename(0, "toy-1", "toy-2", nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(toy.to_console, 2);
    std::vector<uint8_t> host(toy_length);
    CHECK_EQ(sl_memcard_read(&one, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(host == written);
    CHECK_EQ(toy.to_host, 1);

    // A rename to another view's prefix, then to a name no view covers.
    CHECK_EQ(sl_memcard_rename(0, "toy-2", "toy-long-2", nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_read(&one, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(host32(part), 0xcafef00du);
    CHECK_EQ(longer.to_host, 2);
    CHECK_EQ(toy.to_console, 2);
    CHECK_EQ(sl_memcard_rename(0, "toy-long-2", "plain-2", nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_read(&one, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_load_be32(part), 0xcafef00du);
    CHECK_EQ(longer.to_console, 0);

    // Another game's codes take the file out of every view.
    CHECK_EQ(sl_memcard_write(&two, written.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    sl_card_dir_entry entry{};
    REQUIRE_EQ(sl_memcard_get_entry(0, two.file_no, &entry), SL_MEMCARD_READY);
    std::memcpy(entry.game_code, "GMPE", 4);
    CHECK_EQ(sl_memcard_set_entry(0, two.file_no, &entry, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_open_slot(0, two.file_no, &foreign), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_read(&foreign, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_load_be32(part), 0xcafef00du);
    CHECK_EQ(longer.to_host, 2);
    CHECK_EQ(longer.to_console, 1);
}

TEST_CASE("an entry change converts the file again") {
    ToyView data;
    const sl_memcard_view views[] = {{"dat", data_to_host, data_to_console, &data}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "dat-save", toy_length, &file, nullptr, nullptr), SL_MEMCARD_READY);

    // The file's data will start after a C8 banner and one C8 icon at 0, with their palettes; it is written first.
    sl_card_dir_entry graphics{};
    graphics.banner_format = SL_CARD_GRAPHIC_C8;
    graphics.icon_address = 0;
    graphics.icon_formats = SL_CARD_GRAPHIC_C8;
    graphics.comment_address = SL_CARD_ADDRESS_NONE;
    const uint32_t at = data_at(&graphics);
    REQUIRE_EQ(at, 96u * 32 + 512 + 32 * 32 + 512);
    std::vector<uint8_t> host(toy_length);
    for (size_t i = 0; i < host.size(); ++i)
        host[i] = static_cast<uint8_t>(i * 7 + 1);
    put_host16(&host[at], 0x1234);
    CHECK_EQ(sl_memcard_write(&file, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> console = blocks_of(boot.gci("card-a-f000"));
    REQUIRE_EQ(console.size(), toy_length);
    CHECK_EQ(sl_load_be16(console.data()), host16(host.data())); // no graphics yet: the data starts at 0
    CHECK(std::memcmp(&console[2], &host[2], toy_length - 2) == 0);

    CHECK_EQ(sl_memcard_set_graphics(0, file.file_no, &graphics, nullptr, nullptr), SL_MEMCARD_READY);
    console = blocks_of(boot.gci("card-a-f000"));
    REQUIRE_EQ(console.size(), toy_length);
    CHECK_EQ(sl_load_be16(&console[at]), 0x1234);
    CHECK(std::memcmp(console.data(), host.data(), at) == 0); // the first two bytes the written ones again
    CHECK(std::memcmp(&console[at + 2], &host[at + 2], toy_length - at - 2) == 0);
    std::vector<uint8_t> read(toy_length);
    CHECK_EQ(sl_memcard_read(&file, read.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(read == host);
    CHECK_EQ(data.to_host, 1);
    CHECK_EQ(data.to_console, 2);

    // A file with no host copy gets one first, from the entry before the change; the same layout gives the same
    // bytes again.
    sl_memcard_eject(0);
    REQUIRE(boot.mount());
    CHECK_EQ(sl_memcard_set_permissions(0, file.file_no, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(data.to_host, 2);
    CHECK_EQ(data.to_console, 3);
    CHECK(blocks_of(boot.gci("card-a-f000")) == console);

    // Refused, the change leaves the entry and both copies as they were.
    sl_card_dir_entry before{}, after{};
    REQUIRE_EQ(sl_memcard_get_entry(0, file.file_no, &before), SL_MEMCARD_READY);
    sl_save_store_close(boot.store);
    boot.store = sl_save_store{0};
    sl_card_dir_entry none = graphics;
    none.icon_address = SL_CARD_ADDRESS_NONE;
    boot.set_seconds(500);
    CHECK_EQ(sl_memcard_set_graphics(0, file.file_no, &none, nullptr, nullptr), SL_MEMCARD_IO_ERROR);
    REQUIRE_EQ(sl_memcard_get_entry(0, file.file_no, &after), SL_MEMCARD_READY);
    CHECK(std::memcmp(&before, &after, sizeof before) == 0);
    CHECK_EQ(sl_memcard_read(&file, read.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(read == host);
    CHECK_EQ(sl_memcard_set_permissions(0, file.file_no, 0, nullptr, nullptr), SL_MEMCARD_IO_ERROR);
    CHECK(data.console_in == console); // where the next conversion starts: the console bytes from before
}

TEST_CASE("a view's host copy is aligned") {
    // Where each call's host bytes start, modulo SL_MEMCARD_HOST_ALIGN, kept per callback.
    struct Seen {
        std::vector<uintptr_t> to_host, to_console;
    } seen;
    const auto to_host = [](void* user, const sl_card_dir_entry*, const void* console, void* host, uint32_t length) {
        static_cast<Seen*>(user)->to_host.push_back(reinterpret_cast<uintptr_t>(host) % SL_MEMCARD_HOST_ALIGN);
        std::memcpy(host, console, length);
    };
    const auto to_console = [](void* user, const sl_card_dir_entry*, const void* host, void* console, uint32_t length) {
        static_cast<Seen*>(user)->to_console.push_back(reinterpret_cast<uintptr_t>(host) % SL_MEMCARD_HOST_ALIGN);
        std::memcpy(console, host, length);
    };
    const sl_memcard_view views[] = {{"aln", to_host, to_console, &seen}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    REQUIRE(boot.mount());
    for (uint32_t blocks = 1; blocks <= 5; ++blocks) {
        char name[8];
        std::snprintf(name, sizeof name, "aln-%u", static_cast<unsigned>(blocks));
        const uint32_t length = blocks * SL_CARD_BLOCK_SIZE;
        sl_memcard_file file{};
        REQUIRE_EQ(sl_memcard_create(0, name, length, &file, nullptr, nullptr), SL_MEMCARD_READY);
        std::vector<uint8_t> bytes(length);
        CHECK_EQ(sl_memcard_read(&file, bytes.data(), length, 0, nullptr, nullptr), SL_MEMCARD_READY);
        std::fill(bytes.begin(), bytes.end(), static_cast<uint8_t>(blocks));
        CHECK_EQ(sl_memcard_write(&file, bytes.data(), length, 0, nullptr, nullptr), SL_MEMCARD_READY);
        CHECK_EQ(sl_memcard_set_permissions(0, file.file_no, SL_CARD_PERM_PUBLIC, nullptr, nullptr), SL_MEMCARD_READY);
    }
    // Each file's create converts nothing, its read makes the host copy (to_host), and its write and its entry change
    // each convert that copy back (to_console).
    CHECK_EQ(seen.to_host.size(), 5u);
    CHECK_EQ(seen.to_console.size(), 10u);
    CHECK(std::all_of(seen.to_host.begin(), seen.to_host.end(), [](uintptr_t at) { return at == 0; }));
    CHECK(std::all_of(seen.to_console.begin(), seen.to_console.end(), [](uintptr_t at) { return at == 0; }));
}

TEST_CASE("a refused write leaves both copies") {
    ToyView toy;
    const sl_memcard_view views[] = {{"toy", toy_to_host, toy_to_console, &toy}};
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE_EQ(boot.start_views(views, 1), SL_OK);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "toy-save", toy_length, &file, nullptr, nullptr), SL_MEMCARD_READY);
    const std::vector<uint8_t> written = toy_host(0x11111111, 0x2222);
    CHECK_EQ(sl_memcard_write(&file, written.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    const std::vector<uint8_t> console = blocks_of(boot.gci("card-a-f000"));
    REQUIRE_EQ(console.size(), toy_length);
    sl_save_store_close(boot.store);
    boot.store = sl_save_store{0};

    const std::vector<uint8_t> changed = toy_host(0x33333333, 0x4444, 0x55);
    CHECK_EQ(
        sl_memcard_write(&file, &changed[SL_CARD_BLOCK_SIZE], SL_CARD_BLOCK_SIZE, SL_CARD_BLOCK_SIZE, nullptr, nullptr),
        SL_MEMCARD_IO_ERROR);
    std::vector<uint8_t> host(toy_length);
    CHECK_EQ(sl_memcard_read(&file, host.data(), toy_length, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(host == written);
    CHECK_EQ(sl_memcard_write(&file, changed.data(), toy_length, 0, record, &boot.done), SL_MEMCARD_READY);
    boot.dispatch();
    REQUIRE_EQ(boot.done.size(), 1u);
    CHECK_EQ(boot.done[0].result, SL_MEMCARD_IO_ERROR);
    CHECK(toy.console_in == console); // where the next conversion starts: the console bytes from before
}

TEST_CASE("views are checked at init") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    ToyView toy;
    const sl_memcard_view view{"toy", toy_to_host, toy_to_console, &toy};
    const std::string longest(SL_CARD_NAME_MAX_LEN, 'a');
    const std::string too_long(SL_CARD_NAME_MAX_LEN + 1, 'a');
    sl_memcard_view bad = view;
    bad.prefix = "";
    CHECK_EQ(boot.start_views(&bad, 1), SL_ERROR_INVALID_ARGUMENT);
    bad.prefix = nullptr;
    CHECK_EQ(boot.start_views(&bad, 1), SL_ERROR_INVALID_ARGUMENT);
    bad.prefix = too_long.c_str();
    CHECK_EQ(boot.start_views(&bad, 1), SL_ERROR_INVALID_ARGUMENT);
    bad.prefix = longest.c_str();
    CHECK_EQ(boot.start_views(&bad, 1), SL_OK);
    bad = view;
    bad.to_host = nullptr;
    CHECK_EQ(boot.start_views(&bad, 1), SL_ERROR_INVALID_ARGUMENT);
    bad = view;
    bad.to_console = nullptr;
    CHECK_EQ(boot.start_views(&bad, 1), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(boot.start_views(nullptr, 1), SL_ERROR_INVALID_ARGUMENT);

    // A prefix twice, by its bytes.
    const std::string again = "toy";
    sl_memcard_view twice[2] = {view, view};
    twice[1].prefix = again.c_str();
    CHECK_EQ(boot.start_views(twice, 2), SL_ERROR_INVALID_ARGUMENT);
    twice[1].prefix = "toy-";
    CHECK_EQ(boot.start_views(twice, 2), SL_OK);

    std::vector<std::string> prefixes;
    for (uint32_t i = 0; i <= SL_MEMCARD_MAX_VIEWS; ++i)
        prefixes.push_back("toy" + std::to_string(i));
    std::vector<sl_memcard_view> many(SL_MEMCARD_MAX_VIEWS + 1, view);
    for (size_t i = 0; i < many.size(); ++i)
        many[i].prefix = prefixes[i].c_str();
    CHECK_EQ(boot.start_views(many.data(), SL_MEMCARD_MAX_VIEWS + 1), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(boot.start_views(many.data(), SL_MEMCARD_MAX_VIEWS), SL_OK);

    // The views are copied: their prefixes need not outlive init.
    prefixes.assign(prefixes.size(), std::string(SL_CARD_NAME_MAX_LEN, 'z'));
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "toy15", toy_length, &file, nullptr, nullptr), SL_MEMCARD_READY);
    uint8_t part[SL_MEMCARD_READ_SIZE];
    CHECK_EQ(sl_memcard_read(&file, part, sizeof part, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(toy.to_host, 1);
}

// ---- The slots' settings ----

namespace {

// The kit's warnings, in the order logged.
void capture_card(void* user, const sl_log_record* record) {
    if (record->module && std::strcmp(record->module, "card") == 0)
        static_cast<std::vector<std::string>*>(user)->push_back(record->message);
}

// The library with the slots' settings bound to the defaults given, core os and the runtime with the test's thread
// the tick thread, under a virtual clock unless `deterministic` is 0, and a memory store, for one case. The kit starts
// at start().
struct Slots {
    Slots(const char* default_a, const char* default_b, int32_t deterministic = 1) {
        REQUIRE_EQ(sl_log_add_sink(capture_card, &warnings, &sink), SL_OK);
        sl_log_set_console(0);
        sl_init_desc init{};
        init.log_level = SL_LOG_OFF;
        initialized = sl_init(&init) == SL_OK;
        sl_log_set_level("card", SL_LOG_WARN);
        bound = initialized && sl_memcard_settings_bind(default_a, default_b) == SL_OK;
        sl_os_desc os{};
        os.deterministic = deterministic;
        started = initialized && sl_os_start(&os) == SL_OK;
        sl_os_thread_desc thread{};
        thread.name = "test-main";
        attached = started && sl_os_thread_attach(&thread, &self) == SL_OK;
        sl_runtime_desc runtime{};
        runtime.deterministic = deterministic;
        running = attached && sl_runtime_start(&runtime) == SL_OK;
        sl_save_store_desc store_desc{};
        store_desc.flags = SL_SAVE_STORE_MEMORY | SL_SAVE_STORE_NO_BACKUPS;
        ready = running && bound && sl_save_store_open(&store_desc, &store) == SL_OK;
    }
    ~Slots() {
        sl_memcard_shutdown();
        if (store.id)
            sl_save_store_close(store);
        if (running)
            sl_runtime_stop();
        if (attached)
            sl_os_thread_exit(nullptr);
        if (started)
            sl_os_stop();
        sl_shutdown();
        sl_log_set_level("card", SL_LOG_DEFAULT);
        sl_log_remove_sink(sink);
        sl_log_set_console(1);
    }
    Slots(const Slots&) = delete;
    Slots& operator=(const Slots&) = delete;

    sl_result start() {
        sl_memcard_desc desc{};
        desc.store = store;
        std::memcpy(desc.game_code, game, 4);
        std::memcpy(desc.maker_code, maker, 2);
        return sl_memcard_init(&desc);
    }

    // Changes a slot's setting, which applies at the next tick boundary.
    sl_result set(uint32_t slot, const char* name) {
        return sl_settings_set_string(sl_settings_find(slot == 0 ? "kit.card.slot_a" : "kit.card.slot_b"), name);
    }
    // Waits for the next tick, whose boundary applies the changes, and delivers the interrupt the watch raised.
    bool tick() {
        if (sl_tick_wait(nullptr) != SL_OK)
            return false;
        sl_os_irq_dispatch();
        return true;
    }

    // The slot's card, or "" for none.
    std::string card(uint32_t slot) {
        char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1];
        const sl_memcard_result result = sl_memcard_get_card(slot, name, sizeof name);
        CHECK_EQ(result, name[0] ? SL_MEMCARD_READY : SL_MEMCARD_NO_CARD);
        return name;
    }

    bool has_save(const char* name) {
        sl_save save;
        if (sl_save_load(store, name, &save, nullptr) != SL_OK)
            return false;
        sl_save_release(save);
        return true;
    }

    // Creates a file of one block on the mounted card in the slot and writes `fill` over it.
    bool put_file(uint32_t slot, const char* name, uint8_t fill) {
        sl_memcard_file file{};
        const std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, fill);
        return sl_memcard_create(slot, name, SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr) == SL_MEMCARD_READY &&
               sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr) == SL_MEMCARD_READY;
    }
    // Whether the mounted card in the slot holds the file, every byte `fill`.
    bool has_file(uint32_t slot, const char* name, uint8_t fill) {
        sl_memcard_file file{};
        std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE);
        return sl_memcard_open(slot, name, &file) == SL_MEMCARD_READY &&
               sl_memcard_read(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr) == SL_MEMCARD_READY &&
               block == std::vector<uint8_t>(SL_CARD_BLOCK_SIZE, fill);
    }

    std::vector<std::string> warnings;
    sl_log_sink sink{};
    sl_os_thread self{};
    sl_save_store store{0};
    bool initialized = false;
    bool bound = false;
    bool started = false;
    bool attached = false;
    bool running = false;
    bool ready = false;
    std::vector<Completion> done;
};

} // namespace

TEST_CASE("the slots follow their settings") {
    Slots slots("card-a", nullptr);
    REQUIRE(slots.ready);
    CHECK_EQ(slots.card(0), ""); // before init
    REQUIRE_EQ(slots.start(), SL_OK);
    CHECK_EQ(slots.card(0), "card-a");
    CHECK_EQ(slots.card(1), "");
    CHECK_EQ(slots.card(SL_MEMCARD_SLOTS), "");
    CHECK(slots.has_save("card-a"));

    // A change reaches its slot at the tick boundary that applies it, at 16 Mbit for a new card.
    REQUIRE_EQ(slots.set(1, "card-b"), SL_OK);
    CHECK_EQ(slots.card(1), "");
    REQUIRE(slots.tick());
    CHECK_EQ(slots.card(1), "card-b");
    uint32_t mbits = 0, sector = 0;
    CHECK_EQ(sl_memcard_probe(1, &mbits, &sector), SL_MEMCARD_READY);
    CHECK_EQ(mbits, 16u);
    CHECK(slots.has_save("card-b"));

    // The other slot's card is refused, and the setting keeps the player's text.
    REQUIRE_EQ(slots.set(0, "card-b"), SL_OK);
    REQUIRE(slots.tick());
    CHECK_EQ(slots.card(0), "");
    CHECK_EQ(slots.card(1), "card-b");
    REQUIRE_EQ(slots.warnings.size(), 1u);
    CHECK_EQ(slots.warnings[0], "slot A: \"card-b\" is in the other slot; the slot is left empty");
    char text[64];
    CHECK_EQ(sl_settings_get_string(sl_settings_find("kit.card.slot_a"), text, sizeof text, nullptr), SL_OK);
    CHECK_EQ(std::string(text), "card-b");

    // Emptied, a mounted card's slot calls its detach callback in interrupt context.
    REQUIRE_EQ(slots.set(0, "card-a"), SL_OK);
    REQUIRE(slots.tick());
    CHECK_EQ(slots.card(0), "card-a");
    REQUIRE_EQ(sl_memcard_mount(0, record, &slots.done, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(slots.set(0, ""), SL_OK);
    REQUIRE(slots.tick());
    CHECK_EQ(slots.card(0), "");
    REQUIRE_EQ(slots.done.size(), 1u);
    CHECK_EQ(slots.done[0].slot, 0u);
    CHECK_EQ(slots.done[0].result, SL_MEMCARD_NO_CARD);
    CHECK(slots.done[0].in_interrupt);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_NO_CARD);
    CHECK_EQ(slots.warnings.size(), 1u); // an empty name is no card
}

TEST_CASE("a refused name leaves the slot empty") {
    Slots slots("card-a", nullptr);
    REQUIRE(slots.ready);
    REQUIRE_EQ(slots.start(), SL_OK);
    const std::string sixty(60, 'a');
    const char* refused[] = {"Card A", sixty.c_str(), "card-f001", ""};
    for (const char* name : refused) {
        REQUIRE_EQ(slots.set(0, name), SL_OK);
        REQUIRE(slots.tick());
        CHECK_EQ(slots.card(0), "");
        // Only a change marks the slot: a tick without one tries the name again nowhere.
        const size_t logged = slots.warnings.size();
        REQUIRE(slots.tick());
        CHECK_EQ(slots.warnings.size(), logged);
        CHECK_EQ(slots.card(0), "");
        REQUIRE_EQ(slots.set(0, "card-a"), SL_OK);
        REQUIRE(slots.tick());
        CHECK_EQ(slots.card(0), "card-a");
    }
    REQUIRE_EQ(slots.warnings.size(), 3u);
    CHECK_EQ(slots.warnings[0], "slot A: \"Card A\" is not a card name; the slot is left empty");
    CHECK_EQ(slots.warnings[1],
             "slot A: \"" + std::string(59, 'a') + "...\" is not a card name; the slot is left empty");
    CHECK_EQ(slots.warnings[2], "slot A: \"card-f001\" is not a card name; the slot is left empty");

    // A name ending in "-f" and three digits reads as a file save of the card its start names.
    const sl_memcard_card_desc file_save{.name = "card-f001", .size_mbits = 0};
    CHECK_EQ(sl_memcard_insert(1, &file_save), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(slots.card(1), "");
    for (const char* name : {"card-f01", "card-fun", "card-f0001"}) {
        const sl_memcard_card_desc card{.name = name, .size_mbits = 0};
        CHECK_EQ(sl_memcard_insert(1, &card), SL_OK);
        CHECK_EQ(slots.card(1), name);
        sl_memcard_eject(1);
    }
}

TEST_CASE("a long name is logged by its start") {
    Slots slots("card-a", nullptr);
    REQUIRE(slots.ready);
    REQUIRE_EQ(slots.start(), SL_OK);
    std::string name;
    for (size_t i = 0; i < 80; ++i)
        name += static_cast<char>('a' + i % 26);
    REQUIRE_EQ(slots.set(0, name.c_str()), SL_OK);
    REQUIRE(slots.tick());
    CHECK_EQ(slots.card(0), "");
    REQUIRE_EQ(slots.warnings.size(), 1u);
    CHECK_EQ(slots.warnings[0], "slot A: \"" + name.substr(0, 59) + "...\" is not a card name; the slot is left empty");

    // The kit compares the whole name: one that differs past the first 59 characters is a change.
    name.back() = '-';
    REQUIRE_EQ(slots.set(0, name.c_str()), SL_OK);
    REQUIRE(slots.tick());
    CHECK_EQ(slots.warnings.size(), 2u);
}

namespace {

// Slot A's card at each settings change, from a watch added after the kit's.
void see_slot_a(void* user, sl_setting) {
    char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1];
    (void)sl_memcard_get_card(0, name, sizeof name);
    static_cast<std::vector<std::string>*>(user)->push_back(name);
}

// With card-a in slot A and card-b in B, each holding a file, both settings change at one tick boundary. Its first
// watch marks both slots, and every marked card comes out before any goes in. Under the host clock the test's thread
// holds its CPU token at the boundary, as a port's game thread does, so the interrupt runs inside that watch; under a
// virtual clock it waits for the next dispatch.
void exchange(int32_t deterministic) {
    std::vector<std::string> seen;
    Slots slots("card-a", "card-b", deterministic);
    REQUIRE(slots.ready);
    REQUIRE_EQ(slots.start(), SL_OK);
    REQUIRE_EQ(sl_settings_add_watch(see_slot_a, &seen), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_mount(1, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE(slots.put_file(0, "a-file", 0xa1));
    REQUIRE(slots.put_file(1, "b-file", 0xb2));

    REQUIRE_EQ(slots.set(0, "card-b"), SL_OK);
    REQUIRE_EQ(slots.set(1, "card-a"), SL_OK);
    REQUIRE_EQ(sl_tick_wait(nullptr), SL_OK);
    REQUIRE_EQ(seen.size(), 2u); // a watch for each setting
    CHECK_EQ(seen[0], deterministic ? "card-a" : "card-b");
    if (deterministic) {
        CHECK_EQ(slots.card(0), "card-a");
        CHECK_EQ(slots.card(1), "card-b");
        sl_os_irq_dispatch();
    }
    CHECK_EQ(slots.card(0), "card-b");
    CHECK_EQ(slots.card(1), "card-a");
    CHECK(slots.warnings.empty());
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_mount(1, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(slots.has_file(0, "b-file", 0xb2));
    CHECK(slots.has_file(1, "a-file", 0xa1));
    CHECK_EQ(sl_memcard_open(0, "a-file", nullptr), SL_MEMCARD_NO_FILE);
    CHECK_EQ(sl_memcard_open(1, "b-file", nullptr), SL_MEMCARD_NO_FILE);
}

} // namespace

TEST_CASE("one change exchanges the two cards") {
    exchange(1);
    exchange(0);
}

// Under the host clock, with the test's thread holding its CPU token as a port's game thread does, slot B's change
// loaded on another thread, as a settings file loaded there is: its watch runs there, and the interrupt it raises
// waits for the test thread's next dispatch point. A write on slot A reads the time before it takes the kit's lock,
// and that read delivers the change; under the lock it would take the lock again in the interrupt and hang.
TEST_CASE("a change pending at a card call is delivered before its lock") {
    Slots slots("card-a", nullptr, 0);
    REQUIRE(slots.ready);
    REQUIRE_EQ(slots.start(), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "save", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);

    sl_result loaded = SL_ERROR_INVALID_ARGUMENT;
    std::thread loader([&loaded] {
        const char* text = "kit.card.slot_b = \"card-b\"\n";
        loaded = sl_settings_load_text(text, std::strlen(text), nullptr);
    });
    loader.join();
    REQUIRE_EQ(loaded, SL_OK);
    CHECK_EQ(slots.card(1), "");

    const std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 0x5a);
    CHECK_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(slots.card(1), "card-b");
    CHECK_EQ(sl_memcard_format(0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_open(0, "save", nullptr), SL_MEMCARD_NO_FILE);
    uint32_t mbits = 0;
    CHECK_EQ(sl_memcard_probe(1, &mbits, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(mbits, 16u);
    CHECK(slots.has_save("card-b"));
    CHECK(slots.warnings.empty());
}

TEST_CASE("a completion pending at a swap is delivered first") {
    Slots slots("card-a", nullptr);
    REQUIRE(slots.ready);
    REQUIRE_EQ(slots.start(), SL_OK);
    REQUIRE_EQ(sl_memcard_mount(0, record, &slots.done, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "save", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    const std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 0x5a);
    REQUIRE_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, record, &slots.done), SL_MEMCARD_READY);
    CHECK_EQ(off_game_thread([] { return sl_memcard_get_result(0); }), SL_MEMCARD_BUSY);

    // Loading the settings runs the watch at once; the interrupt it raises waits for the next dispatch.
    const char* text = "kit.card.slot_a = \"card-b\"\n";
    REQUIRE_EQ(sl_settings_load_text(text, std::strlen(text), nullptr), SL_OK);
    CHECK(slots.done.empty());
    sl_os_irq_dispatch();
    REQUIRE_EQ(slots.done.size(), 2u);
    CHECK_EQ(slots.done[0].slot, 0u);
    CHECK_EQ(slots.done[0].result, SL_MEMCARD_READY); // the write's, as a transfer finished before the card came out
    CHECK(slots.done[0].in_interrupt);
    CHECK_EQ(slots.done[1].slot, 0u);
    CHECK_EQ(slots.done[1].result, SL_MEMCARD_NO_CARD);
    CHECK(slots.done[1].in_interrupt);
    CHECK_EQ(slots.card(0), "card-b");

    // The old card in the store holds the write.
    sl_save save;
    REQUIRE_EQ(sl_save_load(slots.store, "card-a-f000", &save, nullptr), SL_OK);
    sl_save_section section;
    REQUIRE_EQ(sl_save_find_section(save, "card.gci", &section), SL_OK);
    REQUIRE_EQ(section.size, SL_CARD_GCI_HEADER_SIZE + SL_CARD_BLOCK_SIZE);
    CHECK(std::memcmp(static_cast<const uint8_t*>(section.data) + SL_CARD_GCI_HEADER_SIZE, block.data(),
                      SL_CARD_BLOCK_SIZE) == 0);
    sl_save_release(save);
}

namespace {

// The file system with a case's directory mounted as "test:", for a file store whose copies a case reads.
struct Disk {
    explicit Disk(const char* name) : tmp(name) {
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
    }
    ~Disk() { sl_fs_shutdown(); }
    Disk(const Disk&) = delete;
    Disk& operator=(const Disk&) = delete;

    // The first byte of each block of a card file's GCI in one copy of its save in "test:saves": the save for 0, its
    // n-th backup for n. Empty when there is no such copy.
    std::vector<uint8_t> fills(const char* save, int copy) const {
        std::string file = std::string(save) + ".slsave";
        if (copy > 0)
            file += "." + std::to_string(copy);
        const std::filesystem::path path = tmp.path() / "saves" / file;
        std::vector<uint8_t> out;
        if (!std::filesystem::exists(path))
            return out;
        const std::string bytes = sonar::test::read_host_file(path.string());
        sl_save_store_desc desc{};
        desc.flags = SL_SAVE_STORE_MEMORY;
        sl_save_store memory{};
        REQUIRE_EQ(sl_save_store_open(&desc, &memory), SL_OK);
        REQUIRE_EQ(sl_save_import(memory, "copy", bytes.data(), bytes.size()), SL_OK);
        sl_save loaded;
        REQUIRE_EQ(sl_save_load(memory, "copy", &loaded, nullptr), SL_OK);
        sl_save_section section;
        REQUIRE_EQ(sl_save_find_section(loaded, "card.gci", &section), SL_OK);
        const auto* gci = static_cast<const uint8_t*>(section.data);
        for (size_t at = SL_CARD_GCI_HEADER_SIZE; at < section.size; at += SL_CARD_BLOCK_SIZE)
            out.push_back(gci[at]);
        sl_save_release(loaded);
        sl_save_store_close(memory);
        return out;
    }

    sonar::test::TempDir tmp;
};

} // namespace

TEST_CASE("a card file's backups are the game's earlier saves, each whole") {
    Disk disk("card_save_backups");
    Boot boot(false);
    REQUIRE(boot.attached);
    sl_save_store_desc desc{};
    desc.path = "test:saves";
    desc.backups = 2;
    REQUIRE_EQ(sl_save_store_open(&desc, &boot.store), SL_OK);
    REQUIRE_EQ(boot.restart(), SL_OK);
    REQUIRE(boot.mount());
    using Fills = std::vector<uint8_t>;
    const auto copy = [&](int n) { return disk.fills("card-a-f000", n); };

    boot.set_seconds(100);
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "save", 2 * SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    REQUIRE_EQ(file.file_no, 0u);
    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE);
    const auto write = [&](uint32_t index, uint8_t fill, uint64_t seconds) {
        boot.set_seconds(seconds);
        std::fill(block.begin(), block.end(), fill);
        REQUIRE_EQ(
            sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, index * SL_CARD_BLOCK_SIZE, nullptr, nullptr),
            SL_MEMCARD_READY);
    };

    // The first save's writes continue the save the file's creation began: neither the empty file nor half a save is
    // a backup.
    write(0, 1, 100);
    write(1, 1, 101);
    CHECK_EQ(copy(0), (Fills{1, 1}));
    CHECK(copy(1).empty());
    // Each later save keeps the one before it, whole.
    write(0, 2, 200);
    write(1, 2, 201);
    CHECK_EQ(copy(0), (Fills{2, 2}));
    CHECK_EQ(copy(1), (Fills{1, 1}));
    CHECK(copy(2).empty());
    write(0, 3, 300);
    write(1, 3, 304);
    CHECK_EQ(copy(0), (Fills{3, 3}));
    CHECK_EQ(copy(1), (Fills{2, 2}));
    CHECK_EQ(copy(2), (Fills{1, 1}));

    // A change to the entry alone keeps the backups.
    boot.set_seconds(400);
    REQUIRE_EQ(sl_memcard_set_permissions(0, file.file_no, SL_CARD_PERM_NO_COPY, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(copy(1), (Fills{2, 2}));
    CHECK_EQ(copy(2), (Fills{1, 1}));

    // Writes 5 seconds apart are two saves.
    write(0, 4, 500);
    write(1, 4, 505);
    CHECK_EQ(copy(0), (Fills{4, 4}));
    CHECK_EQ(copy(1), (Fills{4, 3}));
    CHECK_EQ(copy(2), (Fills{3, 3}));

    // So is a write more than a minute after the save's first, however close the writes before it came.
    write(0, 5, 600);
    write(1, 5, 604);
    for (uint64_t seconds = 608; seconds <= 660; seconds += 4)
        write(0, 6, seconds);
    CHECK_EQ(copy(1), (Fills{4, 4}));
    write(1, 6, 664);
    CHECK_EQ(copy(0), (Fills{6, 6}));
    CHECK_EQ(copy(1), (Fills{6, 5}));
    CHECK_EQ(copy(2), (Fills{4, 4}));
}

TEST_CASE("the kit starts once, after core os") {
    sl_memcard_desc desc{};
    CHECK_EQ(sl_memcard_init(&desc), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_memcard_init(nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_memcard_get_result(0), SL_MEMCARD_FATAL_ERROR);
    sl_memcard_card_desc card{.name = "card-a", .size_mbits = 0};
    CHECK_EQ(sl_memcard_insert(0, &card), SL_ERROR_NOT_INITIALIZED);
    sl_memcard_shutdown();
    Boot boot;
    REQUIRE(boot.kit_ok);
    CHECK_EQ(sl_memcard_init(&desc), SL_ERROR_ALREADY_INITIALIZED);
    CHECK_EQ(sl_test_card_memcard_c(), 0);
}

TEST_CASE("sl_memcard_close and sl_memcard_trim_cache preserve written data across remounts") {
    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());
    sl_memcard_file file{};
    REQUIRE_EQ(sl_memcard_create(0, "trimtest", SL_CARD_BLOCK_SIZE, &file, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> block(SL_CARD_BLOCK_SIZE, 0x42);
    REQUIRE_EQ(sl_memcard_write(&file, block.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_close(&file), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_close(nullptr), SL_MEMCARD_FATAL_ERROR);
    sl_memcard_trim_cache();
    CHECK_EQ(sl_memcard_unmount(0), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_mount(0, nullptr, nullptr, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file reopened{};
    REQUIRE_EQ(sl_memcard_open(0, "trimtest", &reopened), SL_MEMCARD_READY);
    std::vector<uint8_t> readback(SL_CARD_BLOCK_SIZE, 0);
    REQUIRE_EQ(sl_memcard_read(&reopened, readback.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(readback[0], 0x42);
    CHECK_EQ(readback[SL_CARD_BLOCK_SIZE - 1], 0x42);
    CHECK_EQ(sl_memcard_close(&reopened), SL_MEMCARD_READY);
}

TEST_CASE("sl_memcard_set_storage_codec round-trips encoded files and falls back cleanly") {
    struct CodecGuard {
        ~CodecGuard() { sl_memcard_set_storage_codec(nullptr); }
    } guard;
    struct CodecStats {
        int encode_calls = 0;
        int decode_calls = 0;
    } stats{};

    const sl_memcard_storage_codec codec{
        &stats,
        [](void* user, const sl_card_dir_entry* entry, const uint8_t* raw_blocks, size_t raw_size, uint8_t* out,
           size_t out_cap, size_t* out_size) -> int {
            auto* st = static_cast<CodecStats*>(user);
            ++st->encode_calls;
            const char* tag = reinterpret_cast<const char*>(entry->file_name);
            if (std::strncmp(tag, "CODEC_FILE", SL_CARD_NAME_MAX_LEN) != 0 || out_cap < raw_size)
                return 0;
            for (size_t i = 0; i < raw_size; ++i)
                out[i] = static_cast<uint8_t>(raw_blocks[i] ^ 0xA5u);
            *out_size = raw_size;
            return 1;
        },
        [](void* user, const sl_card_dir_entry* entry, const uint8_t* stored, size_t stored_size, uint8_t* out,
           size_t raw_size) -> int {
            auto* st = static_cast<CodecStats*>(user);
            ++st->decode_calls;
            const char* tag = reinterpret_cast<const char*>(entry->file_name);
            if (std::strncmp(tag, "CODEC_FILE", SL_CARD_NAME_MAX_LEN) != 0 || stored_size != raw_size)
                return 0;
            for (size_t i = 0; i < raw_size; ++i)
                out[i] = static_cast<uint8_t>(stored[i] ^ 0xA5u);
            return 1;
        },
    };
    sl_memcard_set_storage_codec(&codec);

    Boot boot;
    REQUIRE(boot.kit_ok);
    REQUIRE(boot.mount());

    sl_memcard_file cf{};
    REQUIRE_EQ(sl_memcard_create(0, "CODEC_FILE", SL_CARD_BLOCK_SIZE, &cf, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> payload(SL_CARD_BLOCK_SIZE);
    for (size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
    REQUIRE_EQ(sl_memcard_write(&cf, payload.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_close(&cf), SL_MEMCARD_READY);

    sl_memcard_file pf{};
    REQUIRE_EQ(sl_memcard_create(0, "PLAIN_FILE", SL_CARD_BLOCK_SIZE, &pf, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> plain(SL_CARD_BLOCK_SIZE, 0x5Au);
    REQUIRE_EQ(sl_memcard_write(&pf, plain.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_close(&pf), SL_MEMCARD_READY);

    // Underlying save store holds version 2 XOR'd bytes for CODEC_FILE and version 1 raw bytes for PLAIN_FILE.
    sl_save save{};
    REQUIRE_EQ(sl_save_load(boot.store, "card-a-f000", &save, nullptr), SL_OK);
    sl_save_section sec{};
    REQUIRE_EQ(sl_save_find_section(save, "card.gci", &sec), SL_OK);
    CHECK_EQ(sec.version, 2u);
    CHECK_EQ(static_cast<const uint8_t*>(sec.data)[SL_CARD_GCI_HEADER_SIZE], static_cast<uint8_t>(payload[0] ^ 0xA5u));
    sl_save_release(save);

    REQUIRE_EQ(sl_save_load(boot.store, "card-a-f001", &save, nullptr), SL_OK);
    REQUIRE_EQ(sl_save_find_section(save, "card.gci", &sec), SL_OK);
    CHECK_EQ(sec.version, 1u);
    CHECK_EQ(static_cast<const uint8_t*>(sec.data)[SL_CARD_GCI_HEADER_SIZE], 0x5Au);
    sl_save_release(save);

    // Restarting card kit decodes both back to exact original GCI payloads.
    REQUIRE_EQ(boot.restart(), SL_OK);
    REQUIRE(boot.mount());
    sl_memcard_file opened{};
    REQUIRE_EQ(sl_memcard_open(0, "CODEC_FILE", &opened), SL_MEMCARD_READY);
    std::vector<uint8_t> got(SL_CARD_BLOCK_SIZE, 0);
    REQUIRE_EQ(sl_memcard_read(&opened, got.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(got == payload);
    CHECK_EQ(sl_memcard_close(&opened), SL_MEMCARD_READY);

    REQUIRE_EQ(sl_memcard_open(0, "PLAIN_FILE", &opened), SL_MEMCARD_READY);
    REQUIRE_EQ(sl_memcard_read(&opened, got.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(got == plain);
    CHECK_EQ(sl_memcard_close(&opened), SL_MEMCARD_READY);

    // sl_memcard_store_files also exposes exact decoded original GCI bytes.
    struct Seen {
        int count = 0;
        std::vector<uint8_t> codec_gci;
    } seen;
    CHECK_EQ(sl_memcard_store_files(
                 boot.store, "card-a",
                 [](void* u, uint32_t, const sl_card_dir_entry* entry, const void* gci, size_t size) -> int {
                     auto* s = static_cast<Seen*>(u);
                     ++s->count;
                     if (std::strncmp(reinterpret_cast<const char*>(entry->file_name), "CODEC_FILE",
                                      SL_CARD_NAME_MAX_LEN) == 0) {
                         const auto* b = static_cast<const uint8_t*>(gci);
                         s->codec_gci.assign(b, b + size);
                     }
                     return 0;
                 },
                 &seen),
             SL_MEMCARD_READY);
    CHECK_EQ(seen.count, 2);
    REQUIRE_EQ(seen.codec_gci.size(), SL_CARD_GCI_HEADER_SIZE + SL_CARD_BLOCK_SIZE);
    CHECK(std::equal(payload.begin(), payload.end(), seen.codec_gci.begin() + SL_CARD_GCI_HEADER_SIZE));
    CHECK(stats.encode_calls > 0);
    CHECK(stats.decode_calls > 0);

    // Clearing codec refuses undecodable v2 files cleanly while keeping v1 PLAIN_FILE intact.
    sl_memcard_set_storage_codec(nullptr);
    REQUIRE_EQ(boot.restart(), SL_OK);
    REQUIRE(boot.mount());
    CHECK_EQ(sl_memcard_open(0, "CODEC_FILE", &opened), SL_MEMCARD_NO_FILE);
    REQUIRE_EQ(sl_memcard_open(0, "PLAIN_FILE", &opened), SL_MEMCARD_READY);
    CHECK_EQ(sl_memcard_close(&opened), SL_MEMCARD_READY);
}

TEST_CASE("sl_memcard_reload_card reloads restored backups and fires detach cleanly") {
    Disk disk("card_reload_backup");
    Boot boot(false);
    REQUIRE(boot.attached);
    sl_save_store_desc sdesc{};
    sdesc.path = "test:saves";
    sdesc.backups = 4;
    REQUIRE_EQ(sl_save_store_open(&sdesc, &boot.store), SL_OK);
    REQUIRE_EQ(boot.restart(), SL_OK);
    sl_memcard_card_desc card{};
    card.name = "card-a";
    REQUIRE_EQ(sl_memcard_insert(0, &card), SL_OK);

    int detached = 0;
    const auto on_detach = [](void* u, uint32_t, sl_memcard_result r) {
        if (r == SL_MEMCARD_NO_CARD)
            ++(*static_cast<int*>(u));
    };
    REQUIRE_EQ(sl_memcard_mount(0, on_detach, &detached, nullptr, nullptr), SL_MEMCARD_READY);

    boot.set_seconds(100);
    sl_memcard_file f{};
    REQUIRE_EQ(sl_memcard_create(0, "SAVEFILE", SL_CARD_BLOCK_SIZE, &f, nullptr, nullptr), SL_MEMCARD_READY);
    std::vector<uint8_t> v1(SL_CARD_BLOCK_SIZE, 0x11u);
    std::vector<uint8_t> v2(SL_CARD_BLOCK_SIZE, 0x22u);
    REQUIRE_EQ(sl_memcard_write(&f, v1.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    // Advance virtual clock beyond the 5-second coalesce window so v2 rotates v1 into backup #1.
    boot.set_seconds(200);
    REQUIRE_EQ(sl_memcard_write(&f, v2.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);

    // Restore backup #1 (v1) in the save store and reload the mounted card safely.
    REQUIRE_EQ(sl_save_restore_backup(boot.store, "card-a-f000", 1), SL_OK);
    REQUIRE_EQ(sl_memcard_reload_card(boot.store, "card-a"), SL_OK);
    (void)sl_os_irq_dispatch();
    CHECK_EQ(detached, 1);

    // Re-mount and verify the game reads the restored v1 bytes, not the old cached v2 bytes.
    REQUIRE_EQ(sl_memcard_mount(0, on_detach, &detached, nullptr, nullptr), SL_MEMCARD_READY);
    sl_memcard_file reopened{};
    REQUIRE_EQ(sl_memcard_open(0, "SAVEFILE", &reopened), SL_MEMCARD_READY);
    std::vector<uint8_t> got(SL_CARD_BLOCK_SIZE, 0);
    REQUIRE_EQ(sl_memcard_read(&reopened, got.data(), SL_CARD_BLOCK_SIZE, 0, nullptr, nullptr), SL_MEMCARD_READY);
    CHECK(got == v1);
}
