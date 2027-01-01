// SPDX-License-Identifier: GPL-3.0-or-later
#include "fs/file_system.hpp"
#include "fs/save_format.hpp"
#include "fs/save_store.hpp"

#include <sonar/endian.h>
#include <sonar/hash.h>
#include <sonar/fs.h>
#include <sonar/save.h>

#include "fs_test_util.hpp"

#include <string>
#include <vector>

using namespace sonar::fs;
using sonar::ByteBuffer;
using sonar::test::TempDir;

namespace {

enum class Kind { file, memory };

// A store of either kind, with a file system for the file kind.
class TestStore {
  public:
    TestStore(Kind kind, const TempDir& tmp, uint32_t backups = 0, const sl_save_schema* schemas = nullptr,
              uint32_t schema_count = 0, const sl_save_migration* migrations = nullptr, uint32_t migration_count = 0)
        : kind_(kind), root_(tmp / "profile") {
        if (kind == Kind::file) {
            sl_fs_desc fs_desc{};
            fs_desc.user_root = root_.c_str();
            fs_desc.io_threads = 1;
            REQUIRE_EQ(fs_.start(&fs_desc), SL_OK);
        }
        sl_save_store_desc desc{};
        desc.flags = kind == Kind::memory ? SL_SAVE_STORE_MEMORY : 0;
        desc.backups = backups;
        desc.schemas = schemas;
        desc.schema_count = schema_count;
        desc.migrations = migrations;
        desc.migration_count = migration_count;
        REQUIRE_EQ(SaveStore::open(fs_, &desc, &store_), SL_OK);
    }
    ~TestStore() {
        if (store_)
            store_->destroy();
        fs_.stop();
    }
    TestStore(const TestStore&) = delete;
    TestStore& operator=(const TestStore&) = delete;

    SaveStore& operator*() { return *store_; }
    SaveStore* operator->() { return store_; }
    // The host path of one of the store's files (file stores only).
    std::string host(const char* file) const { return root_ + "/saves/" + file; }
    Kind kind() const { return kind_; }

    // Reopens the store over the same files, as a restarted game would; memory stores keep their storage.
    void reopen_file_store() {
        if (kind_ != Kind::file)
            return;
        store_->destroy();
        store_ = nullptr;
        sl_save_store_desc desc{};
        REQUIRE_EQ(SaveStore::open(fs_, &desc, &store_), SL_OK);
    }

  private:
    Kind kind_;
    std::string root_;
    FileSystem fs_;
    SaveStore* store_ = nullptr;
};

sl_result write_save(SaveStore& store, const char* name, const std::string& game, uint32_t version = 1,
                     int64_t saved_at = 0, uint64_t flags = 0) {
    sl_save_section section{"game", version, game.data(), game.size()};
    sl_save_metadata metadata{};
    metadata.saved_at_unix_ms = saved_at;
    sl_save_write_desc desc{};
    desc.name = name;
    desc.metadata = &metadata;
    desc.sections = &section;
    desc.section_count = 1;
    desc.flags = flags;
    return store.write(desc);
}

// The "game" section of the newest good copy, or a description of the failure.
std::string load_game(SaveStore& store, const char* name, sl_save_info* info = nullptr) {
    LoadedSave* save = nullptr;
    const sl_result result = store.load(name, &save, info);
    if (result != SL_OK)
        return std::string("<") + sl_result_string(result) + ">";
    std::string game;
    for (const sl_save_section& s : save->sections) {
        if (std::strcmp(s.id, "game") == 0)
            game.assign(static_cast<const char*>(s.data), s.size);
    }
    sonar::mem_delete(save);
    return game;
}

std::string read_copy(SaveStore& store, const char* file) {
    ByteBuffer bytes;
    const sl_result result = store.storage().read(file, bytes);
    if (result != SL_OK)
        return std::string("<") + sl_result_string(result) + ">";
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

uint64_t copy_sequence(SaveStore& store, const char* file) {
    ByteBuffer bytes;
    save::Decoded decoded;
    if (store.storage().read(file, bytes) != SL_OK || save::decode(bytes.data(), bytes.size(), decoded) != SL_OK)
        return 0;
    return decoded.sequence;
}

// Flips one byte of a stored copy; a negative offset counts from the end.
void damage(SaveStore& store, const char* file, long offset) {
    ByteBuffer bytes;
    REQUIRE_EQ(store.storage().read(file, bytes), SL_OK);
    const size_t at = offset < 0 ? bytes.size() - static_cast<size_t>(-offset) : static_cast<size_t>(offset);
    REQUIRE(at < bytes.size());
    bytes.data()[at] ^= 0x5a;
    REQUIRE_EQ(store.storage().write_synced(file, bytes.data(), bytes.size()), SL_OK);
}

void truncate_copy(SaveStore& store, const char* file, size_t size) {
    ByteBuffer bytes;
    REQUIRE_EQ(store.storage().read(file, bytes), SL_OK);
    REQUIRE_EQ(store.storage().write_synced(file, bytes.data(), size), SL_OK);
}

const char* kind_name(Kind kind) { return kind == Kind::file ? "file" : "memory"; }

#define FOR_EACH_KIND(...)                                                                                             \
    for (Kind kind : {Kind::file, Kind::memory}) {                                                                     \
        std::fprintf(stderr, "  [%s store]\n", kind_name(kind));                                                       \
        __VA_ARGS__                                                                                                    \
    }

} // namespace

TEST_CASE("a save round-trips its sections and metadata"){FOR_EACH_KIND({
    TempDir tmp("save_round_trip");
    TestStore store(kind, tmp);
    const std::string game(1000, 'g');
    const char port[] = "port data";
    const sl_save_section sections[] = {
        {"game", 3, game.data(), game.size()}, {"port", 1, port, sizeof port}, {"mod.speedrun", 7, nullptr, 0}};
    const char* mods[] = {"speedrun", "hd-textures"};
    const uint8_t image[2 * 3 * 4] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    sl_save_metadata metadata{};
    metadata.port_id = "pso-native";
    metadata.build = "1.2.3";
    metadata.mods = mods;
    metadata.mod_count = 2;
    metadata.play_time_ms = 123456789;
    metadata.saved_at_unix_ms = -5;
    metadata.image_rgba8 = image;
    metadata.image_width = 2;
    metadata.image_height = 3;
    sl_save_write_desc desc{};
    desc.name = "slot_1";
    desc.metadata = &metadata;
    desc.sections = sections;
    desc.section_count = 3;
    REQUIRE_EQ(store->write(desc), SL_OK);

    store.reopen_file_store();
    LoadedSave* save = nullptr;
    sl_save_info info{};
    REQUIRE_EQ(store->load("slot_1", &save, &info), SL_OK);
    CHECK_EQ(info.source, 0u);
    CHECK_EQ(info.damaged_copies, 0u);
    CHECK_EQ(info.migrated_sections, 0u);
    CHECK_EQ(info.sequence, uint64_t{1});
    const sl_save_metadata& m = save->decoded.metadata;
    CHECK_EQ(m.port_id, "pso-native");
    CHECK_EQ(m.build, "1.2.3");
    REQUIRE_EQ(m.mod_count, 2u);
    CHECK_EQ(m.mods[0], "speedrun");
    CHECK_EQ(m.mods[1], "hd-textures");
    CHECK_EQ(m.play_time_ms, uint64_t{123456789});
    CHECK_EQ(m.saved_at_unix_ms, int64_t{-5});
    CHECK_EQ(m.image_width, 2u);
    CHECK_EQ(m.image_height, 3u);
    REQUIRE(m.image_rgba8 != nullptr);
    CHECK(std::memcmp(m.image_rgba8, image, sizeof image) == 0);
    REQUIRE_EQ(save->sections.size(), size_t{3});
    CHECK_EQ(save->sections[0].id, "game");
    CHECK_EQ(save->sections[0].version, 3u);
    CHECK_EQ(save->sections[0].size, game.size());
    CHECK(std::memcmp(save->sections[0].data, game.data(), game.size()) == 0);
    CHECK_EQ(save->sections[1].id, "port");
    CHECK(std::memcmp(save->sections[1].data, port, sizeof port) == 0);
    CHECK_EQ(save->sections[2].id, "mod.speedrun");
    CHECK_EQ(save->sections[2].size, size_t{0});
    for (const sl_save_section& s : save->sections)
        CHECK_EQ(reinterpret_cast<uintptr_t>(s.data) % 16, uintptr_t{0});
    sonar::mem_delete(save);
    if (kind == Kind::file)
        CHECK(sonar::test::host_exists(store.host("slot_1.slsave")));
})}

// The layout docs/file-formats.md describes under "Save container".
TEST_CASE("the container matches its documented layout") {
    const char data[] = "abc";
    const sl_save_section section{"game", 9, data, 3};
    sl_save_metadata metadata{};
    metadata.port_id = "p";
    sl_save_write_desc desc{};
    desc.name = "x";
    desc.metadata = &metadata;
    desc.sections = &section;
    desc.section_count = 1;
    ByteBuffer bytes;
    REQUIRE_EQ(save::encode(desc, 42, bytes), SL_OK);
    const uint8_t* f = bytes.data();
    CHECK(std::memcmp(f, "SLSAVE\x1A\n", 8) == 0);
    CHECK_EQ(sl_load_le16(f + 8), uint16_t{1});
    CHECK_EQ(sl_load_le16(f + 10), uint16_t{64});
    CHECK_EQ(sl_load_le32(f + 12), 2u); // sonar.meta and game
    CHECK_EQ(sl_load_le32(f + 16), 96u);
    CHECK_EQ(sl_load_le64(f + 24), uint64_t{bytes.size()});
    CHECK_EQ(sl_load_le64(f + 32), uint64_t{42});
    CHECK_EQ(sl_load_le64(f + 40), sl_hash_xxh3(f + 64, 2 * 96, 0));
    CHECK_EQ(sl_load_le64(f + 56), sl_hash_xxh3(f, 56, 0));
    const uint8_t* meta = f + 64;
    CHECK_EQ(reinterpret_cast<const char*>(meta), "sonar.meta");
    CHECK_EQ(sl_load_le64(meta + 72), uint64_t{256}); // 64 + 2 * 96, already 16-aligned
    // Metadata: 32 fixed bytes, then "p" and "" as length-prefixed, NUL-terminated strings.
    CHECK_EQ(sl_load_le64(meta + 80), uint64_t{32 + 4 + 2 + 4 + 1});
    const uint8_t* game = f + 64 + 96;
    CHECK_EQ(reinterpret_cast<const char*>(game), "game");
    CHECK_EQ(sl_load_le32(game + 64), 9u);
    CHECK_EQ(sl_load_le64(game + 72), uint64_t{256 + 48}); // 256 + 43 rounded up to 16
    CHECK_EQ(sl_load_le64(game + 80), uint64_t{3});
    CHECK_EQ(sl_load_le64(game + 88), sl_hash_xxh3(data, 3, 0));
    CHECK_EQ(bytes.size(), size_t{256 + 48 + 3});
    CHECK(std::memcmp(f + 304, "abc", 3) == 0);

    save::Decoded decoded;
    CHECK_EQ(save::decode(bytes.data(), bytes.size(), decoded), SL_OK);
    CHECK_EQ(decoded.sequence, uint64_t{42});

    // A newer format version is refused as such, not as damage.
    sl_store_le16(bytes.data() + 8, 2);
    sl_store_le64(bytes.data() + 56, sl_hash_xxh3(bytes.data(), 56, 0));
    CHECK_EQ(save::decode(bytes.data(), bytes.size(), decoded), SL_ERROR_VERSION_MISMATCH);
    // Any damage is caught.
    REQUIRE_EQ(save::encode(desc, 42, bytes), SL_OK);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes.data()[i] ^= 0x01;
        CHECK_EQ(save::decode(bytes.data(), bytes.size(), decoded), SL_ERROR_IO);
        bytes.data()[i] ^= 0x01;
    }
    CHECK_EQ(save::decode(bytes.data(), bytes.size() - 1, decoded), SL_ERROR_IO);
    CHECK_EQ(save::decode(bytes.data(), 10, decoded), SL_ERROR_IO);
}

TEST_CASE("writes keep the configured number of backups") {
    FOR_EACH_KIND({
        TempDir tmp("save_backups");
        TestStore store(kind, tmp, 2);
        for (int i = 1; i <= 4; ++i)
            REQUIRE_EQ(write_save(*store, "slot", "v" + std::to_string(i)), SL_OK);
        CHECK_EQ(copy_sequence(*store, "slot.slsave"), uint64_t{4});
        CHECK_EQ(copy_sequence(*store, "slot.slsave.1"), uint64_t{3});
        CHECK_EQ(copy_sequence(*store, "slot.slsave.2"), uint64_t{2});
        CHECK_EQ(read_copy(*store, "slot.slsave.3"), "<not found>");
        CHECK_EQ(read_copy(*store, "slot.slsave.tmp"), "<not found>");
        sl_save_info info{};
        CHECK_EQ(load_game(*store, "slot", &info), "v4");
        CHECK_EQ(info.sequence, uint64_t{4});
    })
    TempDir tmp("save_no_backups");
    TestStore store(Kind::memory, tmp);
    sl_save_store_desc desc{};
    desc.flags = SL_SAVE_STORE_MEMORY | SL_SAVE_STORE_NO_BACKUPS;
    SaveStore* none = nullptr;
    FileSystem unused;
    REQUIRE_EQ(SaveStore::open(unused, &desc, &none), SL_OK);
    REQUIRE_EQ(write_save(*none, "slot", "a"), SL_OK);
    REQUIRE_EQ(write_save(*none, "slot", "b"), SL_OK);
    CHECK_EQ(read_copy(*none, "slot.slsave.1"), "<not found>");
    CHECK_EQ(load_game(*none, "slot"), "b");
    none->destroy();
}

TEST_CASE("a write that continues a save keeps the backups"){FOR_EACH_KIND({
    TempDir tmp("save_keep_backups");
    TestStore store(kind, tmp, 2);
    for (int i = 1; i <= 3; ++i)
        REQUIRE_EQ(write_save(*store, "slot", "v" + std::to_string(i)), SL_OK);
    // A step of the save v3 began replaces it alone: the backups still hold v2 and v1.
    REQUIRE_EQ(write_save(*store, "slot", "v3b", 1, 0, SL_SAVE_WRITE_KEEP_BACKUPS), SL_OK);
    CHECK_EQ(copy_sequence(*store, "slot.slsave"), uint64_t{4});
    CHECK_EQ(copy_sequence(*store, "slot.slsave.1"), uint64_t{2});
    CHECK_EQ(copy_sequence(*store, "slot.slsave.2"), uint64_t{1});
    CHECK_EQ(read_copy(*store, "slot.slsave.tmp"), "<not found>");
    CHECK_EQ(load_game(*store, "slot"), "v3b");
    // The next save rotates them again.
    REQUIRE_EQ(write_save(*store, "slot", "v5"), SL_OK);
    CHECK_EQ(copy_sequence(*store, "slot.slsave.1"), uint64_t{4});
    CHECK_EQ(copy_sequence(*store, "slot.slsave.2"), uint64_t{2});
    // Other bits are refused, the save as it was.
    CHECK_EQ(write_save(*store, "slot", "v6", 1, 0, 0x2), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(load_game(*store, "slot"), "v5");

    // A copy from a newer build is kept as a backup even by a write that continues a save.
    ByteBuffer newer;
    REQUIRE_EQ(store->storage().read("slot.slsave", newer), SL_OK);
    sl_store_le16(newer.data() + 8, 2);
    sl_store_le64(newer.data() + 56, sl_hash_xxh3(newer.data(), 56, 0));
    REQUIRE_EQ(store->storage().write_synced("slot.slsave", newer.data(), newer.size()), SL_OK);
    REQUIRE_EQ(write_save(*store, "slot", "v7", 1, 0, SL_SAVE_WRITE_KEEP_BACKUPS), SL_OK);
    const std::string kept(reinterpret_cast<const char*>(newer.data()), newer.size());
    CHECK_EQ(read_copy(*store, "slot.slsave.1"), kept);
    CHECK_EQ(copy_sequence(*store, "slot.slsave.2"), uint64_t{4});
    CHECK_EQ(load_game(*store, "slot"), "v7");
})}

TEST_CASE("a crash during a write leaves the previous save loadable"){FOR_EACH_KIND({
    TempDir tmp("save_crash");
    TestStore store(kind, tmp);
    REQUIRE_EQ(write_save(*store, "slot", "before"), SL_OK);

    // Crash right after the temporary file was flushed: it is left behind and ignored.
    store->set_crash_point(SaveStore::CrashPoint::after_temp);
    CHECK_EQ(write_save(*store, "slot", "lost"), SL_ERROR_IO);
    if (kind == Kind::file)
        CHECK(sonar::test::host_exists(store.host("slot.slsave.tmp")));
    CHECK(read_copy(*store, "slot.slsave.tmp") != "<not found>");
    store->set_crash_point(SaveStore::CrashPoint::none);
    store.reopen_file_store();
    sl_save_info info{};
    CHECK_EQ(load_game(*store, "slot", &info), "before");
    CHECK_EQ(info.source, 0u);
    CHECK_EQ(info.sequence, uint64_t{1});

    // Crash after the backup was written but before the rename: the save is still the previous one.
    store->set_crash_point(SaveStore::CrashPoint::after_backup);
    CHECK_EQ(write_save(*store, "slot", "lost again"), SL_ERROR_IO);
    store->set_crash_point(SaveStore::CrashPoint::none);
    store.reopen_file_store();
    CHECK_EQ(load_game(*store, "slot", &info), "before");
    CHECK_EQ(info.source, 0u);
    CHECK_EQ(copy_sequence(*store, "slot.slsave.1"), uint64_t{1});

    // The next write replaces the leftover temporary file.
    REQUIRE_EQ(write_save(*store, "slot", "after"), SL_OK);
    CHECK_EQ(load_game(*store, "slot", &info), "after");
    CHECK_EQ(info.sequence, uint64_t{2});
    CHECK_EQ(read_copy(*store, "slot.slsave.tmp"), "<not found>");
    if (kind == Kind::file)
        CHECK(!sonar::test::host_exists(store.host("slot.slsave.tmp")));
})}

TEST_CASE("a damaged save recovers from its newest good backup") {
    FOR_EACH_KIND({
        TempDir tmp("save_recovery");
        TestStore store(kind, tmp, 3);
        REQUIRE_EQ(write_save(*store, "slot", "one"), SL_OK);
        REQUIRE_EQ(write_save(*store, "slot", "two"), SL_OK);
        REQUIRE_EQ(write_save(*store, "slot", "three"), SL_OK);

        // Damaged section data, then a damaged backup too.
        damage(*store, "slot.slsave", -1);
        sl_save_info info{};
        CHECK_EQ(load_game(*store, "slot", &info), "two");
        CHECK_EQ(info.source, 1u);
        CHECK_EQ(info.damaged_copies, 1u);
        CHECK_EQ(info.sequence, uint64_t{2});
        damage(*store, "slot.slsave.1", 70); // the table
        CHECK_EQ(load_game(*store, "slot", &info), "one");
        CHECK_EQ(info.source, 2u);
        CHECK_EQ(info.damaged_copies, 2u);

        // A write after damage never keeps the damaged copy as a backup, and continues the sequence.
        REQUIRE_EQ(write_save(*store, "slot", "four"), SL_OK);
        CHECK_EQ(load_game(*store, "slot", &info), "four");
        CHECK_EQ(info.sequence, uint64_t{2});
        CHECK_EQ(info.damaged_copies, 0u);
        CHECK_EQ(copy_sequence(*store, "slot.slsave.1"), uint64_t{0}); // still the damaged "two", untouched

        // A truncated save, and a save that is all damage.
        truncate_copy(*store, "slot.slsave", 40);
        CHECK_EQ(load_game(*store, "slot", &info), "one");
        for (const char* file : {"slot.slsave.1", "slot.slsave.2"})
            truncate_copy(*store, file, 0);
        REQUIRE_EQ(store->storage().write_synced("slot.slsave.3", "junk", 4), SL_OK);
        CHECK_EQ(load_game(*store, "slot", &info), "<input/output error>");
        CHECK_EQ(info.damaged_copies, 4u);
        CHECK_EQ(load_game(*store, "missing"), "<not found>");
    })
}

namespace {

// Migrations that append a marker per step, so the test sees each one ran once and in order.
sl_result append_step(void* user, const void* data, size_t size, sl_save_buffer* out) {
    const char* marker = static_cast<const char*>(user);
    const size_t marker_size = std::strlen(marker);
    auto* bytes = static_cast<char*>(sl_save_buffer_resize(out, size + marker_size));
    if (!bytes)
        return SL_ERROR_OUT_OF_MEMORY;
    std::memcpy(bytes, data, size);
    std::memcpy(bytes + size, marker, marker_size);
    return SL_OK;
}

sl_result failing_step(void*, const void*, size_t, sl_save_buffer*) { return SL_ERROR_IO; }

} // namespace

TEST_CASE("loading migrates old sections step by step and refuses newer ones") {
    FOR_EACH_KIND({
        TempDir tmp("save_migrations");
        char to2[] = "+2";
        char to3[] = "+3";
        const sl_save_schema schemas[] = {{"game", 3}};
        const sl_save_migration migrations[] = {{"game", 2, &append_step, to3}, {"game", 1, &append_step, to2}};
        TestStore store(kind, tmp, 0, schemas, 1, migrations, 2);
        REQUIRE_EQ(write_save(*store, "old", "v1", 1), SL_OK);
        REQUIRE_EQ(write_save(*store, "mid", "v2", 2), SL_OK);
        REQUIRE_EQ(write_save(*store, "now", "v3", 3), SL_OK);
        REQUIRE_EQ(write_save(*store, "new", "v4", 4), SL_OK);
        REQUIRE_EQ(write_save(*store, "ancient", "v0", 0), SL_OK);

        LoadedSave* save = nullptr;
        sl_save_info info{};
        REQUIRE_EQ(store->load("old", &save, &info), SL_OK);
        CHECK_EQ(info.migrated_sections, 1u);
        CHECK_EQ(save->sections[0].version, 3u);
        CHECK_EQ(std::string(static_cast<const char*>(save->sections[0].data), save->sections[0].size).c_str(),
                 "v1+2+3");
        CHECK_EQ(reinterpret_cast<uintptr_t>(save->sections[0].data) % 16, uintptr_t{0});
        sonar::mem_delete(save);
        CHECK_EQ(load_game(*store, "mid"), "v2+3");
        CHECK_EQ(load_game(*store, "now", &info), "v3");
        CHECK_EQ(info.migrated_sections, 0u);
        CHECK_EQ(load_game(*store, "new"), "<API version mismatch>");
        CHECK_EQ(load_game(*store, "ancient"), "<API version mismatch>"); // no migration from 0
    })
    TempDir tmp("save_migration_failure");
    const sl_save_schema schemas[] = {{"game", 2}};
    const sl_save_migration migrations[] = {{"game", 1, &failing_step, nullptr}};
    TestStore store(Kind::memory, tmp, 0, schemas, 1, migrations, 1);
    REQUIRE_EQ(write_save(*store, "slot", "v1", 1), SL_OK);
    CHECK_EQ(load_game(*store, "slot"), "<input/output error>");
}

TEST_CASE("saves are listed, exported, imported and removed"){FOR_EACH_KIND({
    TempDir tmp("save_manage");
    TestStore store(kind, tmp);
    for (const char* name : {"slot_b", "slot_a", "auto", "slot-c"})
        REQUIRE_EQ(write_save(*store, name, name), SL_OK);
    REQUIRE_EQ(write_save(*store, "slot_a", "second"), SL_OK);
    REQUIRE_EQ(store->storage().write_synced("notes.txt", "x", 1), SL_OK);
    std::vector<std::string> names;
    REQUIRE_EQ(store->list(
                   [](void* user, const char* name) {
                       static_cast<std::vector<std::string>*>(user)->emplace_back(name);
                       return 0;
                   },
                   &names),
               SL_OK);
    REQUIRE_EQ(names.size(), size_t{4});
    CHECK_EQ(names[0].c_str(), "auto");
    CHECK_EQ(names[1].c_str(), "slot-c");
    CHECK_EQ(names[2].c_str(), "slot_a");
    CHECK_EQ(names[3].c_str(), "slot_b");

    size_t size = 0;
    REQUIRE_EQ(store->export_save("slot_a", nullptr, 0, &size), SL_OK);
    std::vector<uint8_t> bytes(size);
    CHECK_EQ(store->export_save("slot_a", bytes.data(), size - 1, &size), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(store->export_save("slot_a", bytes.data(), bytes.size(), &size), SL_OK);
    REQUIRE_EQ(store->import("copy", bytes.data(), bytes.size()), SL_OK);
    sl_save_info info{};
    CHECK_EQ(load_game(*store, "copy", &info), "second");
    CHECK_EQ(info.sequence, uint64_t{2});
    bytes[bytes.size() - 1] ^= 1;
    CHECK_EQ(store->import("bad", bytes.data(), bytes.size()), SL_ERROR_INVALID_ARGUMENT);

    CHECK_EQ(store->remove("slot_a"), SL_OK);
    CHECK_EQ(read_copy(*store, "slot_a.slsave.1"), "<not found>");
    CHECK_EQ(load_game(*store, "slot_a"), "<not found>");
    CHECK_EQ(store->remove("slot_a"), SL_ERROR_NOT_FOUND);
    if (kind == Kind::file)
        CHECK(!sonar::test::host_exists(store.host("slot_a.slsave")));
})}

TEST_CASE("exports copy a save's newest good copy between stores, and imports keep backups") {
    TempDir tmp("save_copy");
    TestStore file(Kind::file, tmp, 2);
    TestStore memory(Kind::memory, tmp, 2);
    REQUIRE_EQ(write_save(*file, "slot", "one"), SL_OK);
    REQUIRE_EQ(write_save(*file, "slot", "two"), SL_OK);
    const auto export_bytes = [&](SaveStore& store, const char* name, std::string& out) {
        size_t size = 0;
        const sl_result found = store.export_save(name, nullptr, 0, &size);
        if (found != SL_OK)
            return found;
        out.assign(size, '\0');
        return store.export_save(name, out.data(), out.size(), &size);
    };

    // The newest copy is damaged, so the export is its backup's bytes, which the memory store takes as they are.
    damage(*file, "slot.slsave", -1);
    std::string bytes;
    REQUIRE_EQ(export_bytes(*file, "slot", bytes), SL_OK);
    CHECK(bytes == read_copy(*file, "slot.slsave.1"));
    REQUIRE_EQ(memory->import("slot", bytes.data(), bytes.size()), SL_OK);
    CHECK(read_copy(*memory, "slot.slsave") == bytes);
    CHECK_EQ(load_game(*memory, "slot"), "one");

    // An import over a save keeps the copy it replaces as a backup.
    REQUIRE_EQ(write_save(*file, "slot", "three"), SL_OK);
    std::string newer;
    REQUIRE_EQ(export_bytes(*file, "slot", newer), SL_OK);
    REQUIRE_EQ(memory->import("slot", newer.data(), newer.size()), SL_OK);
    CHECK_EQ(load_game(*memory, "slot"), "three");
    CHECK(read_copy(*memory, "slot.slsave.1") == bytes);

    // Refused imports leave the save as it was.
    CHECK_EQ(memory->import("slot", newer.data(), newer.size() / 2), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(memory->import("slot", nullptr, 4), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(memory->import("../slot", newer.data(), newer.size()), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(load_game(*memory, "slot"), "three");
    CHECK(read_copy(*memory, "slot.slsave.1") == bytes);

    // Nothing to export: a missing save, and one whose every copy is damaged.
    size_t size = 99;
    CHECK_EQ(file->export_save("missing", nullptr, 0, &size), SL_ERROR_NOT_FOUND);
    CHECK_EQ(size, size_t{0});
    for (const char* copy : {"slot.slsave", "slot.slsave.1", "slot.slsave.2"})
        if (read_copy(*file, copy) != "<not found>")
            truncate_copy(*file, copy, 0);
    CHECK_EQ(export_bytes(*file, "slot", bytes), SL_ERROR_IO);
    CHECK_EQ(file->export_save("slot", nullptr, 0, nullptr), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("bad names, sections and descriptors are refused") {
    TempDir tmp("save_invalid");
    TestStore store(Kind::memory, tmp);
    for (const char* name : {"", "Slot", "a/b", "../x", "slot.1", "a b"})
        CHECK_EQ(write_save(*store, name, "x"), SL_ERROR_INVALID_ARGUMENT);
    const std::string longest(SL_SAVE_NAME_MAX_LEN, 'a');
    CHECK_EQ(write_save(*store, longest.c_str(), "x"), SL_OK);
    CHECK_EQ(write_save(*store, (longest + "a").c_str(), "x"), SL_ERROR_INVALID_ARGUMENT);

    sl_save_write_desc desc{};
    desc.name = "slot";
    const sl_save_section reserved[] = {{"sonar.meta", 1, "x", 1}};
    desc.sections = reserved;
    desc.section_count = 1;
    CHECK_EQ(store->write(desc), SL_ERROR_INVALID_ARGUMENT);
    const sl_save_section duplicate[] = {{"game", 1, "x", 1}, {"game", 1, "y", 1}};
    desc.sections = duplicate;
    desc.section_count = 2;
    CHECK_EQ(store->write(desc), SL_ERROR_INVALID_ARGUMENT);
    const sl_save_section upper[] = {{"Game", 1, "x", 1}};
    desc.sections = upper;
    desc.section_count = 1;
    CHECK_EQ(store->write(desc), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(read_copy(*store, "slot.slsave"), "<not found>");

    FileSystem stopped;
    SaveStore* out = nullptr;
    sl_save_store_desc store_desc{};
    CHECK_EQ(SaveStore::open(stopped, &store_desc, &out), SL_ERROR_NOT_INITIALIZED);
    store_desc.flags = SL_SAVE_STORE_MEMORY;
    store_desc.backups = SL_SAVE_MAX_BACKUPS + 1;
    CHECK_EQ(SaveStore::open(stopped, &store_desc, &out), SL_ERROR_INVALID_ARGUMENT);
    const sl_save_schema reserved_schema[] = {{"sonar.meta", 2}};
    store_desc.backups = 0;
    store_desc.schemas = reserved_schema;
    store_desc.schema_count = 1;
    CHECK_EQ(SaveStore::open(stopped, &store_desc, &out), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("a memory store produces the same files as a file store") {
    TempDir tmp("save_equivalence");
    TestStore file(Kind::file, tmp, 2);
    TestStore memory(Kind::memory, tmp, 2);
    for (TestStore* store : {&file, &memory}) {
        for (int i = 0; i < 4; ++i)
            REQUIRE_EQ(write_save(**store, "slot", "data " + std::to_string(i), 1, 1000 + i), SL_OK);
        REQUIRE_EQ(write_save(**store, "other", "x"), SL_OK);
        damage(**store, "slot.slsave", -2);
        REQUIRE_EQ(write_save(**store, "slot", "after damage", 1, 2000), SL_OK);
        (*store)->set_crash_point(SaveStore::CrashPoint::after_temp);
        CHECK_EQ(write_save(**store, "other", "crashed"), SL_ERROR_IO);
        (*store)->set_crash_point(SaveStore::CrashPoint::none);
    }
    for (const char* name : {"slot.slsave", "slot.slsave.1", "slot.slsave.2", "slot.slsave.3", "other.slsave",
                             "other.slsave.1", "other.slsave.tmp"}) {
        const std::string a = read_copy(*file, name);
        const std::string b = read_copy(*memory, name);
        CHECK(a == b);
    }
}

TEST_CASE("the C API drives a file store") {
    TempDir tmp("save_c_api");
    const std::string root = tmp / "profile";
    sl_fs_desc fs_desc{};
    fs_desc.user_root = root.c_str();
    fs_desc.io_threads = 1;
    REQUIRE_EQ(sl_fs_init(&fs_desc), SL_OK);
    sl_save_store store{};
    REQUIRE_EQ(sl_save_store_open(nullptr, &store), SL_OK);
    const char data[] = "progress";
    const sl_save_section section{"game", 1, data, sizeof data};
    sl_save_write_desc desc{};
    desc.name = "slot";
    desc.sections = &section;
    desc.section_count = 1;
    REQUIRE_EQ(sl_save_write(store, &desc), SL_OK);
    CHECK(sonar::test::host_exists(root + "/saves/slot.slsave"));
    sl_save save{};
    REQUIRE_EQ(sl_save_load(store, "slot", &save, nullptr), SL_OK);
    sl_save_section loaded{};
    CHECK_EQ(sl_save_section_count(save), 1u);
    REQUIRE_EQ(sl_save_section_at(save, 0, &loaded), SL_OK);
    CHECK_EQ(loaded.id, "game");
    CHECK_EQ(sl_save_section_at(save, 1, &loaded), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_save_find_section(save, "port", &loaded), SL_ERROR_NOT_FOUND);
    sl_save_store_close(store);
    // A loaded save outlives its store.
    sl_save_metadata metadata{};
    CHECK_EQ(sl_save_get_metadata(save, &metadata), SL_OK);
    CHECK_EQ(metadata.port_id, "");
    sl_save_release(save);
    CHECK_EQ(sl_save_section_count(save), 0u);
    CHECK_EQ(sl_save_write(store, &desc), SL_ERROR_INVALID_ARGUMENT);
    sl_fs_shutdown();
}

TEST_CASE("a write desc of the size before its flags is read without them") {
    sl_save_store_desc store_desc{};
    store_desc.flags = SL_SAVE_STORE_MEMORY;
    sl_save_store store{};
    REQUIRE_EQ(sl_save_store_open(&store_desc, &store), SL_OK);
    const char data[] = "progress";
    const sl_save_section section{"game", 1, data, sizeof data};
    sl_save_write_desc desc{};
    desc.name = "slot";
    desc.sections = &section;
    desc.section_count = 1;
    desc.flags = 0x2; // no flag: refused when read
    CHECK_EQ(sl_save_write(store, &desc), SL_ERROR_INVALID_ARGUMENT);
    desc.struct_size = offsetof(sl_save_write_desc, flags);
    CHECK_EQ(sl_save_write(store, &desc), SL_OK);
    desc.struct_size = sizeof(sl_save_write_desc);
    desc.flags = SL_SAVE_WRITE_KEEP_BACKUPS;
    CHECK_EQ(sl_save_write(store, &desc), SL_OK);
    sl_save_store_close(store);
}

TEST_CASE("sl_save_list_backups and sl_save_restore_backup list and reversibly restore backups") {
    sl_save_store_desc store_desc{};
    store_desc.flags = SL_SAVE_STORE_MEMORY;
    store_desc.backups = 4;
    sl_save_store store{};
    REQUIRE_EQ(sl_save_store_open(&store_desc, &store), SL_OK);

    const auto write_ver = [&](uint32_t ver, int64_t ts) {
        sl_save_metadata meta{};
        meta.saved_at_unix_ms = ts;
        meta.play_time_ms = ver * 1000u;
        const sl_save_section section{"game", 1, &ver, sizeof ver};
        sl_save_write_desc desc{};
        desc.name = "slot";
        desc.metadata = &meta;
        desc.sections = &section;
        desc.section_count = 1;
        REQUIRE_EQ(sl_save_write(store, &desc), SL_OK);
    };
    const auto read_ver = [&]() -> uint32_t {
        sl_save save{};
        REQUIRE_EQ(sl_save_load(store, "slot", &save, nullptr), SL_OK);
        sl_save_section sec{};
        REQUIRE_EQ(sl_save_find_section(save, "game", &sec), SL_OK);
        REQUIRE_EQ(sec.size, sizeof(uint32_t));
        uint32_t val = 0;
        std::memcpy(&val, sec.data, sizeof val);
        sl_save_release(save);
        return val;
    };

    write_ver(10, 10000);
    write_ver(20, 20000);
    write_ver(30, 30000);
    CHECK_EQ(read_ver(), 30u);

    std::vector<sl_save_backup_info> backups;
    REQUIRE_EQ(sl_save_list_backups(
                   store, "slot",
                   [](void* user, const sl_save_backup_info* info) -> int {
                       static_cast<std::vector<sl_save_backup_info>*>(user)->push_back(*info);
                       return 0;
                   },
                   &backups),
               SL_OK);
    REQUIRE_EQ(backups.size(), 2u);
    CHECK_EQ(backups[0].copy, 1u);
    CHECK_EQ(backups[0].valid, 1u);
    CHECK_EQ(backups[0].saved_at_unix_ms, 20000);
    CHECK_EQ(backups[1].copy, 2u);
    CHECK_EQ(backups[1].valid, 1u);
    CHECK_EQ(backups[1].saved_at_unix_ms, 10000);

    // Restore backup #2 (ver 10): active becomes 10, previous active (30) rotates into backup #1.
    REQUIRE_EQ(sl_save_restore_backup(store, "slot", 2), SL_OK);
    CHECK_EQ(read_ver(), 10u);

    // Restoring backup #1 undoes the restore cleanly, bringing back ver 30.
    REQUIRE_EQ(sl_save_restore_backup(store, "slot", 1), SL_OK);
    CHECK_EQ(read_ver(), 30u);

    // Invalid copy numbers and missing backups are refused cleanly.
    CHECK_EQ(sl_save_restore_backup(store, "slot", 0), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_save_restore_backup(store, "slot", SL_SAVE_MAX_BACKUPS + 1), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_save_restore_backup(store, "slot", 10), SL_ERROR_NOT_FOUND);
    sl_save_store_close(store);
}
