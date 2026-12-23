// SPDX-License-Identifier: GPL-3.0-or-later
#include "fs/file_system.hpp"
#include "fs/mount.hpp"
#include "fs/path.hpp"
#include "fs/user_dirs.hpp"

#include <sonar/fs.h>
#include <sonar/mods.h>
#include <sonar/base/config.h>
#include <sonar/runtime.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using sonar::test::read_host_file;
using sonar::test::TempDir;
using sonar::test::write_host_file;
using namespace sonar::fs;

extern "C" int sl_test_fs_c(const char* root);

namespace {

sl_fs_desc local_desc(uint32_t io_threads = 2) {
    sl_fs_desc desc{};
    desc.io_threads = io_threads;
    desc.flags = SL_FS_INIT_NO_USER_MOUNT;
    return desc;
}

sl_mount mount_dir(FileSystem& fs, const char* name, const std::string& host, uint32_t flags) {
    sl_mount m{};
    const sl_mount_desc desc{
        .name = name, .host_path = host.c_str(), .flags = flags, .importer = nullptr, .importer_version = 0};
    REQUIRE_EQ(fs.mount(&desc, &m), SL_OK);
    return m;
}

std::string read_all(FileSystem& fs, const char* path) {
    sl_file file{};
    if (fs.open(path, 0, &file) != SL_OK)
        return "<missing>";
    uint64_t size = 0;
    REQUIRE_EQ(fs.size(file, &size), SL_OK);
    std::string data(static_cast<size_t>(size), '\0');
    size_t read = 0;
    CHECK_EQ(fs.read(file, 0, data.data(), data.size(), &read), SL_OK);
    CHECK_EQ(read, data.size());
    CHECK_EQ(fs.close(file), SL_OK);
    return data;
}

struct Names {
    std::vector<std::string> names;
    static int add(void* self, const char* name, int) {
        static_cast<Names*>(self)->names.emplace_back(name);
        return 0;
    }
};

} // namespace

TEST_CASE("virtual paths normalize and never leave their mount") {
    VirtualPath vp;
    REQUIRE_EQ(parse_virtual_path("game:stage/../stage/./forest.pak", vp), SL_OK);
    CHECK_EQ(vp.mount, "game");
    CHECK_EQ(vp.rel, "stage/forest.pak");
    REQUIRE_EQ(parse_virtual_path("user:/a//b\\c/", vp), SL_OK);
    CHECK_EQ(vp.rel, "a/b/c");
    CHECK_EQ(vp.rel_size, size_t{5});
    REQUIRE_EQ(parse_virtual_path("game:", vp), SL_OK);
    CHECK_EQ(vp.rel, "");
    REQUIRE_EQ(parse_virtual_path("game:a/..", vp), SL_OK);
    CHECK_EQ(vp.rel, "");

    CHECK_EQ(parse_virtual_path("game:..", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("game:../x", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("game:a/../../x", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("game:a\\..\\..\\x", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("no-mount", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path(":x", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("Game:x", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("game:a:b", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path("game:a\tb", vp), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(parse_virtual_path(nullptr, vp), SL_ERROR_INVALID_ARGUMENT);

    std::string longest = "game:" + std::string(SL_FS_PATH_SIZE - 1, 'a');
    CHECK_EQ(parse_virtual_path(longest.c_str(), vp), SL_OK);
    longest += "a";
    CHECK_EQ(parse_virtual_path(longest.c_str(), vp), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("mounts resolve virtual paths and reject escapes") {
    TempDir tmp("mount_resolution");
    write_host_file(tmp / "game/stage/forest.pak", "forest");
    write_host_file(tmp / "outside.txt", "secret");
    FileSystem fs;
    const sl_fs_desc desc = local_desc();
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "game", tmp / "game", 0);

    CHECK_EQ(read_all(fs, "game:stage/forest.pak"), "forest");
    CHECK_EQ(read_all(fs, "game:/stage/../stage/forest.pak"), "forest");
    CHECK_EQ(read_all(fs, "game:stage\\forest.pak"), "forest");

    sl_file file{};
    CHECK_EQ(fs.open("game:../outside.txt", 0, &file), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.open("game:stage/../../outside.txt", 0, &file), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.open("game:stage/missing.pak", 0, &file), SL_ERROR_NOT_FOUND);
    CHECK_EQ(fs.open("disc:stage/forest.pak", 0, &file), SL_ERROR_NOT_FOUND);
    CHECK_EQ(fs.open("game:stage", 0, &file), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.open("game:", 0, &file), SL_ERROR_INVALID_ARGUMENT);
    // Read-only mounts refuse every write.
    CHECK_EQ(fs.open("game:new.txt", SL_FS_OPEN_WRITE, &file), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(fs.write_atomic("game:new.txt", "x", 1), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(fs.remove("game:stage/forest.pak"), SL_ERROR_UNSUPPORTED);
    CHECK(sonar::test::host_exists(tmp / "game/stage/forest.pak"));

    sl_file_info info{};
    REQUIRE_EQ(fs.stat("game:stage", &info), SL_OK);
    CHECK_EQ(info.is_directory, 1);
    REQUIRE_EQ(fs.stat("game:stage/forest.pak", &info), SL_OK);
    CHECK_EQ(info.size, uint64_t{6});
    CHECK_EQ(info.is_directory, 0);

    // Bad mounts.
    sl_mount m{};
    const std::string nope = tmp / "nope";
    const sl_mount_desc missing{
        .name = "x", .host_path = nope.c_str(), .flags = 0, .importer = nullptr, .importer_version = 0};
    CHECK_EQ(fs.mount(&missing, &m), SL_ERROR_NOT_FOUND);
    const std::string game_dir = tmp / "game";
    const sl_mount_desc bad_name{
        .name = "Game", .host_path = game_dir.c_str(), .flags = 0, .importer = nullptr, .importer_version = 0};
    CHECK_EQ(fs.mount(&bad_name, &m), SL_ERROR_INVALID_ARGUMENT);
    const std::string created = tmp / "made/here";
    const sl_mount_desc create{.name = "made",
                               .host_path = created.c_str(),
                               .flags = SL_MOUNT_CREATE,
                               .importer = nullptr,
                               .importer_version = 0};
    CHECK_EQ(fs.mount(&create, &m), SL_OK);
    CHECK(sonar::test::host_exists(created));
    fs.stop();
}

TEST_CASE("layers search newest first and writes go to the newest writable layer") {
    TempDir tmp("layers");
    write_host_file(tmp / "base/a.txt", "base a");
    write_host_file(tmp / "base/b.txt", "base b");
    write_host_file(tmp / "base/dir/x.txt", "x");
    write_host_file(tmp / "mod/b.txt", "mod b");
    write_host_file(tmp / "mod/c.txt", "mod c");
    FileSystem fs;
    const sl_fs_desc desc = local_desc();
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    const sl_mount base = mount_dir(fs, "game", tmp / "base", 0);
    const sl_mount mod = mount_dir(fs, "game", tmp / "mod", SL_MOUNT_WRITABLE);

    CHECK_EQ(read_all(fs, "game:a.txt"), "base a");
    CHECK_EQ(read_all(fs, "game:b.txt"), "mod b");
    CHECK_EQ(read_all(fs, "game:c.txt"), "mod c");

    Names names;
    REQUIRE_EQ(fs.list("game:", &Names::add, &names), SL_OK);
    REQUIRE_EQ(names.names.size(), size_t{4});
    CHECK_EQ(names.names[0].c_str(), "a.txt");
    CHECK_EQ(names.names[1].c_str(), "b.txt");
    CHECK_EQ(names.names[2].c_str(), "c.txt");
    CHECK_EQ(names.names[3].c_str(), "dir");
    Names missing;
    CHECK_EQ(fs.list("game:nope", &Names::add, &missing), SL_ERROR_NOT_FOUND);

    // Writes land in the writable mod layer, never in the base.
    REQUIRE_EQ(fs.write_atomic("game:a.txt", "new a", 5), SL_OK);
    CHECK_EQ(read_all(fs, "game:a.txt"), "new a");
    CHECK_EQ(read_host_file(tmp / "base/a.txt"), "base a");
    CHECK_EQ(read_host_file(tmp / "mod/a.txt"), "new a");
    CHECK(!sonar::test::host_exists(tmp / "mod/a.txt.tmp"));

    sl_file file{};
    REQUIRE_EQ(fs.open("game:a.txt", 0, &file), SL_OK);
    CHECK_EQ(fs.unmount(mod), SL_ERROR_BUSY);
    CHECK_EQ(fs.close(file), SL_OK);
    CHECK_EQ(fs.close(file), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.unmount(mod), SL_OK);
    CHECK_EQ(read_all(fs, "game:a.txt"), "base a");
    CHECK_EQ(read_all(fs, "game:c.txt"), "<missing>");
    CHECK_EQ(fs.unmount(mod), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.unmount(base), SL_OK);
    fs.stop();
}

TEST_CASE("writable mounts create, write, read back and remove files") {
    TempDir tmp("writable");
    FileSystem fs;
    const sl_fs_desc desc = local_desc();
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "user", tmp / "user", SL_MOUNT_WRITABLE | SL_MOUNT_CREATE);

    REQUIRE_EQ(fs.create_directory("user:config/deep"), SL_OK);
    sl_file file{};
    REQUIRE_EQ(fs.open("user:config/deep/log.txt", SL_FS_OPEN_WRITE, &file), SL_OK);
    CHECK_EQ(fs.write(file, 0, "hello world", 11), SL_OK);
    CHECK_EQ(fs.write(file, 6, "there", 5), SL_OK);
    char buffer[32] = {};
    size_t read = 0;
    CHECK_EQ(fs.read(file, 0, buffer, sizeof buffer, &read), SL_OK);
    CHECK_EQ(read, size_t{11});
    CHECK_EQ(std::string(buffer, read).c_str(), "hello there");
    CHECK_EQ(fs.read(file, 6, buffer, 3, &read), SL_OK);
    CHECK_EQ(std::string(buffer, read).c_str(), "the");
    CHECK_EQ(fs.read(file, 100, buffer, 3, &read), SL_OK);
    CHECK_EQ(read, size_t{0});
    CHECK_EQ(fs.close(file), SL_OK);
    CHECK_EQ(read_host_file(tmp / "user/config/deep/log.txt"), "hello there");

    // Opening for writing does not create a missing parent directory.
    CHECK(fs.open("user:nodir/file.txt", SL_FS_OPEN_WRITE, &file) != SL_OK);

    REQUIRE_EQ(fs.write_atomic("user:settings.toml", "a = 1\n", 6), SL_OK);
    REQUIRE_EQ(fs.write_atomic("user:settings.toml", "a = 2\n", 6), SL_OK);
    CHECK_EQ(read_all(fs, "user:settings.toml"), "a = 2\n");
    CHECK(!sonar::test::host_exists(tmp / "user/settings.toml.tmp"));

    CHECK_EQ(fs.remove("user:settings.toml"), SL_OK);
    CHECK_EQ(fs.remove("user:settings.toml"), SL_ERROR_NOT_FOUND);
    sl_file_info info{};
    CHECK_EQ(fs.stat("user:settings.toml", &info), SL_ERROR_NOT_FOUND);
    fs.stop();
}

TEST_CASE("case-insensitive mounts find names in any ASCII case") {
    TempDir tmp("case");
    write_host_file(tmp / "disc/Stage/Forest.PAK", "forest");
    write_host_file(tmp / "disc/Stage/river.pak", "river");
    FileSystem fs;
    const sl_fs_desc desc = local_desc();
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "disc", tmp / "disc", SL_MOUNT_CASE_INSENSITIVE | SL_MOUNT_WRITABLE);
    mount_dir(fs, "exact", tmp / "disc", 0);

    CHECK_EQ(read_all(fs, "disc:stage/forest.pak"), "forest");
    CHECK_EQ(read_all(fs, "disc:STAGE/FOREST.PAK"), "forest");
    CHECK_EQ(read_all(fs, "disc:Stage/Forest.PAK"), "forest");
    CHECK_EQ(read_all(fs, "disc:stage/RIVER.pak"), "river");
    CHECK_EQ(read_all(fs, "disc:stage/missing.pak"), "<missing>");
    CHECK_EQ(read_all(fs, "exact:Stage/Forest.PAK"), "forest");
    sl_file_info info{};
    CHECK_EQ(fs.stat("disc:STAGE", &info), SL_OK);
    CHECK_EQ(info.is_directory, 1);

    // A cached match that the host renamed is found again under its new name.
    CHECK_EQ(read_all(fs, "disc:stage/forest.pak"), "forest");
    std::error_code ec;
    std::filesystem::rename(tmp / "disc/Stage/Forest.PAK", tmp / "disc/Stage/FOREST.pak", ec);
    REQUIRE(!ec);
    CHECK_EQ(read_all(fs, "disc:stage/forest.pak"), "forest");

    // New files keep the case of an existing directory and the written case of new components.
    REQUIRE_EQ(fs.write_atomic("disc:STAGE/New.bin", "n", 1), SL_OK);
    CHECK_EQ(read_host_file(tmp / "disc/Stage/New.bin"), "n");

    // On a case-sensitive host, two names equal under folding resolve to the byte-wise smallest.
    write_host_file(tmp / "disc/twin/ab.txt", "lower");
    write_host_file(tmp / "disc/twin/AB.txt", "upper");
    if (read_host_file(tmp / "disc/twin/ab.txt") == "lower")
        CHECK_EQ(read_all(fs, "disc:twin/Ab.txt"), "upper");
    fs.stop();
}

TEST_CASE("a directory listing is sorted and stops when asked") {
    TempDir tmp("listing");
    for (const char* name : {"b", "a", "c", "D", "aa"})
        write_host_file(tmp / (std::string("dir/") + name).c_str(), name);
    FileSystem fs;
    const sl_fs_desc desc = local_desc();
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "game", tmp / "dir", 0);
    Names names;
    REQUIRE_EQ(fs.list("game:", &Names::add, &names), SL_OK);
    REQUIRE_EQ(names.names.size(), size_t{5});
    CHECK_EQ(names.names[0].c_str(), "D");
    CHECK_EQ(names.names[1].c_str(), "a");
    CHECK_EQ(names.names[2].c_str(), "aa");
    CHECK_EQ(names.names[3].c_str(), "b");
    CHECK_EQ(names.names[4].c_str(), "c");
    int calls = 0;
    REQUIRE_EQ(fs.list(
                   "game:",
                   [](void* user, const char*, int) {
                       ++*static_cast<int*>(user);
                       return 1;
                   },
                   &calls),
               SL_OK);
    CHECK_EQ(calls, 1);
    fs.stop();
}

namespace {

struct Delivery {
    std::mutex mutex;
    std::vector<uint32_t> order;
    std::vector<sl_read_result> results;

    static void record(void* user, const sl_read_result* result) {
        auto* self = static_cast<Delivery*>(user);
        std::lock_guard lock(self->mutex);
        self->results.push_back(*result);
    }
};

// A pattern file: byte i is (i * 7 + i / 251) mod 256.
std::string pattern(size_t size) {
    std::string data(size, '\0');
    for (size_t i = 0; i < size; ++i)
        data[i] = static_cast<char>((i * 7 + i / 251) & 0xff);
    return data;
}

} // namespace

TEST_CASE("many concurrent asynchronous reads deliver correct data in submission order") {
    TempDir tmp("async_many");
    const std::string data = pattern(256 * 1024);
    write_host_file(tmp / "game/big.bin", data);
    FileSystem fs;
    const sl_fs_desc desc = local_desc(4);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "game", tmp / "game", 0);
    sl_file file{};
    REQUIRE_EQ(fs.open("game:big.bin", 0, &file), SL_OK);

    constexpr size_t count = 300;
    std::vector<std::vector<char>> buffers(count);
    Delivery delivery;
    std::vector<sl_read_request> polled;
    for (size_t i = 0; i < count; ++i) {
        // Sizes and offsets vary so reads finish out of order; some run past the end of the file.
        const size_t size = 1 + (i * 977) % 9000;
        const uint64_t offset = (i * 7919u) % (data.size() + 2000);
        buffers[i].assign(size, '\0');
        sl_read_desc read{};
        read.file = file;
        read.offset = offset;
        read.buffer = buffers[i].data();
        read.size = size;
        read.user = &delivery;
        read.callback = i % 3 == 0 ? nullptr : &Delivery::record;
        read.context = i % 5 == 0 ? SL_READ_COMPLETE_INTERRUPT : SL_READ_COMPLETE_TICK;
        sl_read_request handle{};
        REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
        if (!read.callback)
            polled.push_back(handle);
    }

    // Nothing is delivered before a tick boundary; then everything is, in order, within a generous time.
    sl_read_result result{};
    CHECK_EQ(fs.read_poll(polled[0], &result), SL_ERROR_BUSY);
    CHECK_EQ(fs.read_release(polled[0]), SL_ERROR_BUSY);
    size_t delivered = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (delivered < count && std::chrono::steady_clock::now() < deadline) {
        delivered += fs.dispatch();
        std::this_thread::yield();
    }
    REQUIRE_EQ(delivered, count);
    CHECK_EQ(fs.dispatch(), 0u);

    // Callbacks ran in submission order with the right data.
    REQUIRE_EQ(delivery.results.size(), count - polled.size());
    for (size_t i = 1; i < delivery.results.size(); ++i)
        CHECK(delivery.results[i - 1].read.id != delivery.results[i].read.id);
    std::vector<sl_read_result> all;
    size_t next_callback = 0;
    size_t next_polled = 0;
    for (size_t i = 0; i < count; ++i) {
        sl_read_result r{};
        if (i % 3 == 0) {
            REQUIRE_EQ(fs.read_poll(polled[next_polled], &r), SL_OK);
            CHECK_EQ(fs.read_release(polled[next_polled]), SL_OK);
            CHECK_EQ(fs.read_poll(polled[next_polled], &r), SL_ERROR_INVALID_ARGUMENT);
            ++next_polled;
        } else {
            r = delivery.results[next_callback++];
        }
        const size_t size = buffers[i].size();
        const uint64_t offset = (i * 7919u) % (data.size() + 2000);
        const size_t expected = offset >= data.size() ? 0 : std::min(size, data.size() - static_cast<size_t>(offset));
        CHECK_EQ(r.result, SL_OK);
        CHECK_EQ(r.bytes_read, expected);
        if (expected)
            CHECK(std::memcmp(buffers[i].data(), data.data() + offset, expected) == 0);
        CHECK(r.complete_time_ns >= r.submit_time_ns);
        if (!all.empty())
            CHECK(all.back().complete_time_ns <= r.complete_time_ns);
        all.push_back(r);
    }
    CHECK_EQ(fs.close(file), SL_OK);
    fs.stop();
}

namespace {

// A backend with one file whose reads wait until the test opens the gate, so a read is pending for certain.
struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool open = false;
    bool reading = false;

    void wait_reading() {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return reading; });
    }
    void release() {
        {
            std::lock_guard lock(mutex);
            open = true;
        }
        cv.notify_all();
    }
};

struct GateFile final : BackendFile {
    Gate* gate;
    explicit GateFile(Gate* g) : gate(g) {}
    sl_result read_at(uint64_t, void* buffer, size_t size, size_t* bytes_read) override {
        std::unique_lock lock(gate->mutex);
        gate->reading = true;
        gate->cv.notify_all();
        gate->cv.wait(lock, [&] { return gate->open; });
        std::memset(buffer, 'g', size);
        *bytes_read = size;
        return SL_OK;
    }
    sl_result write_at(uint64_t, const void*, size_t) override { return SL_ERROR_UNSUPPORTED; }
    sl_result size(uint64_t* out) override {
        *out = 1024;
        return SL_OK;
    }
    void destroy() override { delete this; }
};

struct GateBackend final : MountBackend {
    Gate* gate;
    explicit GateBackend(Gate* g) : gate(g) {}
    sl_result open(const char* path, uint32_t flags, BackendFile** out) override {
        if (std::strcmp(path, "gate.bin") != 0 || flags)
            return SL_ERROR_NOT_FOUND;
        *out = new GateFile(gate);
        return SL_OK;
    }
    sl_result stat(const char*, sl_file_info*) override { return SL_ERROR_UNSUPPORTED; }
    sl_result list(const char*, BackendListFn, void*) override { return SL_ERROR_UNSUPPORTED; }
    sl_result remove(const char*) override { return SL_ERROR_UNSUPPORTED; }
    sl_result create_directory(const char*) override { return SL_ERROR_UNSUPPORTED; }
    sl_result write_atomic(const char*, const void*, size_t) override { return SL_ERROR_UNSUPPORTED; }
    sl_result host_path(const char*, PathBuf&) override { return SL_ERROR_UNSUPPORTED; }
    void destroy() override { delete this; }
};

} // namespace

TEST_CASE("a file with a read in progress cannot be closed or unmounted") {
    FileSystem fs;
    const sl_fs_desc desc = local_desc(1);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    Gate gate;
    sl_mount mount{};
    REQUIRE_EQ(fs.mount_backend("gate", new GateBackend(&gate), 0, &mount), SL_OK);
    sl_file file{};
    REQUIRE_EQ(fs.open("gate:gate.bin", 0, &file), SL_OK);
    char buffer[8] = {};
    sl_read_desc read{};
    read.file = file;
    read.buffer = buffer;
    read.size = sizeof buffer;
    sl_read_request handle{};
    REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
    gate.wait_reading();
    CHECK_EQ(fs.close(file), SL_ERROR_BUSY);
    CHECK_EQ(fs.unmount(mount), SL_ERROR_BUSY);
    gate.release();

    sl_read_result result{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (fs.read_poll(handle, &result) == SL_ERROR_BUSY && std::chrono::steady_clock::now() < deadline) {
        (void)fs.dispatch();
        std::this_thread::yield();
    }
    CHECK_EQ(result.result, SL_OK);
    CHECK_EQ(result.bytes_read, sizeof buffer);
    CHECK(std::memcmp(buffer, "gggggggg", sizeof buffer) == 0);
    CHECK_EQ(fs.read_release(handle), SL_OK);
    CHECK_EQ(fs.close(file), SL_OK);
    CHECK_EQ(fs.unmount(mount), SL_OK);
    // mount_backend owns the backend even when it refuses it.
    CHECK_EQ(fs.mount_backend("bad name", new GateBackend(&gate), 0, &mount), SL_ERROR_INVALID_ARGUMENT);
    fs.stop();
}

namespace {

struct Order {
    std::vector<uintptr_t> seen;
    static void record(void* user, const sl_read_result*) {
        auto* self = *static_cast<Order**>(user);
        self->seen.push_back(reinterpret_cast<uintptr_t>(user));
    }
};

} // namespace

TEST_CASE("deterministic mode completes every read at the next tick boundary in virtual time") {
    TempDir tmp("async_deterministic");
    write_host_file(tmp / "game/data.bin", pattern(64 * 1024));
    FileSystem fs;
    const sl_fs_desc desc = local_desc(3);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    sonar::ManualTime time(1000);
    fs.set_time(time.source(), true);
    mount_dir(fs, "game", tmp / "game", 0);
    sl_file file{};
    REQUIRE_EQ(fs.open("game:data.bin", 0, &file), SL_OK);

    Order order;
    constexpr size_t count = 40;
    Order* users[count];
    char buffers[count][512];
    for (int round = 0; round < 3; ++round) {
        order.seen.clear();
        for (size_t i = 0; i < count; ++i) {
            users[i] = &order;
            sl_read_desc read{};
            read.file = file;
            read.offset = (count - i) * 1500; // later submissions read earlier offsets
            read.buffer = buffers[i];
            read.size = sizeof buffers[i];
            read.callback = &Order::record;
            read.user = &users[i];
            read.context = i % 2 ? SL_READ_COMPLETE_INTERRUPT : SL_READ_COMPLETE_TICK;
            sl_read_request handle{};
            REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
        }
        time.advance(16'666'667);
        // One boundary delivers all of them, in submission order, at the boundary's virtual time.
        CHECK_EQ(fs.dispatch(), static_cast<uint32_t>(count));
        REQUIRE_EQ(order.seen.size(), count);
        for (size_t i = 0; i < count; ++i)
            CHECK_EQ(order.seen[i], reinterpret_cast<uintptr_t>(&users[i]));
        CHECK_EQ(fs.dispatch(), 0u);
    }

    // Polled reads carry the virtual submission and completion times.
    sl_read_desc read{};
    read.file = file;
    read.buffer = buffers[0];
    read.size = 16;
    sl_read_request handle{};
    time.set(5'000);
    REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
    time.set(9'000);
    CHECK_EQ(fs.dispatch(), 1u);
    sl_read_result result{};
    REQUIRE_EQ(fs.read_poll(handle, &result), SL_OK);
    CHECK_EQ(result.submit_time_ns, uint64_t{5'000});
    CHECK_EQ(result.complete_time_ns, uint64_t{9'000});
    CHECK_EQ(result.bytes_read, size_t{16});
    CHECK_EQ(fs.read_release(handle), SL_OK);
    CHECK_EQ(fs.close(file), SL_OK);
    fs.stop();
}

TEST_CASE("a deterministic runtime puts the file system in deterministic mode") {
    TempDir tmp("runtime_deterministic");
    write_host_file(tmp / "game/data.bin", pattern(4096));
    sl_init_desc init{};
    init.log_level = SL_LOG_OFF;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    const sl_fs_desc fs_desc = local_desc(1);
    REQUIRE_EQ(sl_fs_init(&fs_desc), SL_OK);
    const std::string host = tmp / "game";
    const sl_mount_desc mount{
        .name = "game", .host_path = host.c_str(), .flags = 0, .importer = nullptr, .importer_version = 0};
    sl_mount mounted{};
    REQUIRE_EQ(sl_fs_mount(&mount, &mounted), SL_OK);
    sl_runtime_desc desc{};
    desc.deterministic = 1;
    REQUIRE_EQ(sl_runtime_start(&desc), SL_OK);
    sl_file file{};
    REQUIRE_EQ(sl_fs_open("game:data.bin", 0, &file), SL_OK);

    // Each tick's boundary waits for the reads submitted before it and completes them at its virtual time.
    for (int tick = 0; tick < 3; ++tick) {
        const uint64_t submitted = sl_runtime_time_ns();
        char buffer[512];
        sl_read_desc read{};
        read.file = file;
        read.offset = 1024;
        read.buffer = buffer;
        read.size = sizeof buffer;
        read.context = SL_READ_COMPLETE_TICK;
        sl_read_request handle{};
        REQUIRE_EQ(sl_fs_read_async(&read, &handle), SL_OK);
        REQUIRE_EQ(sl_tick_wait(nullptr), SL_OK);
        sl_read_result result{};
        REQUIRE_EQ(sl_fs_read_poll(handle, &result), SL_OK);
        CHECK_EQ(result.bytes_read, sizeof buffer);
        CHECK_EQ(result.submit_time_ns, submitted);
        CHECK_EQ(result.complete_time_ns, sl_runtime_time_ns());
        CHECK_EQ(sl_fs_read_release(handle), SL_OK);
    }
    CHECK_EQ(sl_fs_close(file), SL_OK);
    sl_shutdown();
}

namespace {

// Runs interrupt completions when the test says so, standing in for the os module's CPU model.
struct TestRunner {
    std::mutex mutex;
    std::vector<std::pair<void (*)(void*), void*>> posted;

    static void post(void* self, void (*run)(void*), void* arg) {
        auto* runner = static_cast<TestRunner*>(self);
        std::lock_guard lock(runner->mutex);
        runner->posted.emplace_back(run, arg);
    }
    size_t run_all() {
        std::vector<std::pair<void (*)(void*), void*>> calls;
        {
            std::lock_guard lock(mutex);
            calls.swap(posted);
        }
        for (auto& [run, arg] : calls)
            run(arg);
        return calls.size();
    }
};

} // namespace

TEST_CASE("interrupt reads go to the interrupt runner in order, tick reads wait for dispatch") {
    TempDir tmp("async_interrupt");
    write_host_file(tmp / "game/data.bin", pattern(32 * 1024));
    FileSystem fs;
    const sl_fs_desc desc = local_desc(4);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    TestRunner runner;
    fs.set_interrupt_runner({&TestRunner::post, &runner});
    mount_dir(fs, "game", tmp / "game", 0);
    sl_file file{};
    REQUIRE_EQ(fs.open("game:data.bin", 0, &file), SL_OK);

    Order order;
    constexpr size_t count = 64;
    Order* users[count];
    char buffers[count][256];
    size_t interrupt_reads = 0;
    for (size_t i = 0; i < count; ++i) {
        users[i] = &order;
        sl_read_desc read{};
        read.file = file;
        read.offset = i * 300;
        read.buffer = buffers[i];
        read.size = sizeof buffers[i];
        read.callback = &Order::record;
        read.user = &users[i];
        read.context = i % 4 ? SL_READ_COMPLETE_INTERRUPT : SL_READ_COMPLETE_TICK;
        interrupt_reads += read.context == SL_READ_COMPLETE_INTERRUPT;
        sl_read_request handle{};
        REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
    }
    size_t ran = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (ran < interrupt_reads && std::chrono::steady_clock::now() < deadline) {
        ran += runner.run_all();
        std::this_thread::yield();
    }
    REQUIRE_EQ(ran, interrupt_reads);
    // Every interrupt read was delivered by the runner, in submission order, and no tick read was.
    REQUIRE_EQ(order.seen.size(), interrupt_reads);
    for (size_t i = 1; i < order.seen.size(); ++i)
        CHECK(order.seen[i - 1] < order.seen[i]);
    for (uintptr_t seen : order.seen)
        CHECK((seen - reinterpret_cast<uintptr_t>(&users[0])) / sizeof(Order*) % 4 != 0);
    size_t delivered = 0;
    while (delivered < count - interrupt_reads && std::chrono::steady_clock::now() < deadline)
        delivered += fs.dispatch();
    CHECK_EQ(delivered, count - interrupt_reads);
    CHECK_EQ(order.seen.size(), count);
    fs.set_interrupt_runner({});
    CHECK_EQ(fs.close(file), SL_OK);
    fs.stop();
}

TEST_CASE("reads of a bad file fail and calls before start are refused") {
    FileSystem fs;
    sl_file file{};
    sl_mount m{};
    const sl_mount_desc mount{.name = "game", .host_path = ".", .flags = 0, .importer = nullptr, .importer_version = 0};
    CHECK_EQ(fs.open("game:x", 0, &file), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(fs.mount(&mount, &m), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(fs.dispatch(), 0u);
    const sl_fs_desc desc = local_desc(1);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    CHECK_EQ(fs.start(&desc), SL_ERROR_ALREADY_INITIALIZED);
    char byte;
    CHECK_EQ(fs.read(sl_file{12345}, 0, &byte, 1, nullptr), SL_ERROR_INVALID_ARGUMENT);
    sl_read_desc read{};
    read.file = sl_file{12345};
    read.buffer = &byte;
    read.size = 1;
    sl_read_request handle{};
    CHECK_EQ(fs.read_async(&read, &handle), SL_ERROR_INVALID_ARGUMENT);
    fs.stop();
    fs.stop();
}

TEST_CASE("user directories follow the platform's conventions") {
    UserDirs dirs;
    REQUIRE_EQ(compute_user_dirs("org", "game", "/portable", dirs), SL_OK);
    CHECK_EQ(dirs.data.c_str(), "/portable");
    CHECK_EQ(dirs.saves.c_str(), "/portable/saves");
    CHECK_EQ(dirs.config.c_str(), "/portable/config");
    CHECK_EQ(dirs.cache.c_str(), "/portable/cache");
    CHECK_EQ(compute_user_dirs("a/b", "game", nullptr, dirs), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(compute_user_dirs(nullptr, "..", nullptr, dirs), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(compute_user_dirs(nullptr, "a:b", nullptr, dirs), SL_ERROR_INVALID_ARGUMENT);

#if defined(SL_PLATFORM_LINUX)
    struct Saved {
        const char* name;
        std::string value;
        bool set;
    } saved[] = {{"XDG_DATA_HOME", {}, false},
                 {"XDG_CONFIG_HOME", {}, false},
                 {"XDG_CACHE_HOME", {}, false},
                 {"HOME", {}, false}};
    for (Saved& s : saved) {
        if (const char* v = std::getenv(s.name)) {
            s.value = v;
            s.set = true;
        }
    }
    setenv("XDG_DATA_HOME", "/xdg/data", 1);
    setenv("XDG_CONFIG_HOME", "/xdg/config", 1);
    setenv("XDG_CACHE_HOME", "relative/ignored", 1);
    setenv("HOME", "/h", 1);
    REQUIRE_EQ(compute_user_dirs("org", "game", nullptr, dirs), SL_OK);
    CHECK_EQ(dirs.data.c_str(), "/xdg/data/org/game");
    CHECK_EQ(dirs.saves.c_str(), "/xdg/data/org/game/saves");
    CHECK_EQ(dirs.config.c_str(), "/xdg/config/org/game");
    CHECK_EQ(dirs.cache.c_str(), "/h/.cache/org/game");
    unsetenv("XDG_DATA_HOME");
    REQUIRE_EQ(compute_user_dirs(nullptr, "game", nullptr, dirs), SL_OK);
    CHECK_EQ(dirs.data.c_str(), "/h/.local/share/game");
    for (const Saved& s : saved) {
        if (s.set)
            setenv(s.name, s.value.c_str(), 1);
        else
            unsetenv(s.name);
    }
#else
    REQUIRE_EQ(compute_user_dirs("org", "game", nullptr, dirs), SL_OK);
    CHECK(!dirs.data.empty());
    CHECK(!dirs.cache.empty());
#endif
}

TEST_CASE("start creates the user directories and mounts user:") {
    TempDir tmp("user_mount");
    const std::string root = tmp / "profile";
    FileSystem fs;
    sl_fs_desc desc{};
    desc.app_name = "test";
    desc.user_root = root.c_str();
    desc.io_threads = 1;
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    CHECK_EQ(fs.user_dirs().data.c_str(), root.c_str());
    CHECK(sonar::test::host_exists(root + "/saves"));
    REQUIRE_EQ(fs.write_atomic("user:settings.toml", "x", 1), SL_OK);
    CHECK_EQ(read_host_file(root + "/settings.toml"), "x");
    sl_file_info info{};
    CHECK_EQ(fs.stat("user:saves", &info), SL_OK);
    CHECK_EQ(info.is_directory, 1);
    fs.stop();
}

namespace {

// A port's own backend (sl_mount_backend) over files in memory, counting what the file system calls.
struct MemFiles {
    std::map<std::string, std::string> files; // directories are the prefixes of the paths
    std::string last_path;
    int opens = 0;
    int closes = 0;
    int destroys = 0;
    size_t extra_read = 0; // a read reports this many bytes more than it read

    struct Open {
        std::string path;
    };

    static MemFiles& of(void* user) { return *static_cast<MemFiles*>(user); }
    static std::string& data(void* user, void* file) { return of(user).files.at(static_cast<Open*>(file)->path); }

    bool is_directory(const std::string& path) const {
        if (path.empty())
            return true;
        const std::string prefix = path + "/";
        for (const auto& entry : files)
            if (entry.first.compare(0, prefix.size(), prefix) == 0)
                return true;
        return false;
    }

    static sl_result open_file(void* user, const char* path, uint32_t flags, void** file) {
        MemFiles& m = of(user);
        m.last_path = path;
        if (m.is_directory(path))
            return SL_ERROR_INVALID_ARGUMENT;
        if (flags & SL_FS_OPEN_WRITE)
            m.files[path].clear();
        else if (!m.files.count(path))
            return SL_ERROR_NOT_FOUND;
        ++m.opens;
        *file = new Open{path};
        return SL_OK;
    }
    static sl_result read_file(void* user, void* file, uint64_t offset, void* buffer, size_t size, size_t* bytes_read) {
        const std::string& d = data(user, file);
        const size_t from = offset < d.size() ? static_cast<size_t>(offset) : d.size();
        const size_t count = std::min(size, d.size() - from);
        std::memcpy(buffer, d.data() + from, count);
        *bytes_read = count + of(user).extra_read;
        return SL_OK;
    }
    static sl_result write_file(void* user, void* file, uint64_t offset, const void* bytes, size_t size) {
        std::string& d = data(user, file);
        if (d.size() < offset + size)
            d.resize(static_cast<size_t>(offset + size));
        std::memcpy(&d[static_cast<size_t>(offset)], bytes, size);
        return SL_OK;
    }
    static sl_result file_size(void* user, void* file, uint64_t* size) {
        *size = data(user, file).size();
        return SL_OK;
    }
    static void close_file(void* user, void* file) {
        ++of(user).closes;
        delete static_cast<Open*>(file);
    }
    static sl_result stat_path(void* user, const char* path, sl_file_info* info) {
        MemFiles& m = of(user);
        m.last_path = path;
        const auto found = m.files.find(path);
        if (found != m.files.end()) {
            info->size = found->second.size();
            info->is_directory = 0;
            return SL_OK;
        }
        if (!m.is_directory(path))
            return SL_ERROR_NOT_FOUND;
        info->size = 0;
        info->is_directory = 1;
        return SL_OK;
    }
    static sl_result list_directory(void* user, const char* path, sl_fs_list_fn fn, void* fn_user) {
        const MemFiles& m = of(user);
        if (!m.is_directory(path))
            return SL_ERROR_NOT_FOUND;
        const std::string prefix = path[0] ? std::string(path) + "/" : std::string();
        std::set<std::pair<std::string, bool>> entries;
        for (const auto& entry : m.files) {
            if (entry.first.compare(0, prefix.size(), prefix) != 0)
                continue;
            const std::string rest = entry.first.substr(prefix.size());
            const size_t slash = rest.find('/');
            entries.emplace(rest.substr(0, slash), slash != std::string::npos);
        }
        // Backwards, so the order the caller sees is the file system's.
        for (auto it = entries.rbegin(); it != entries.rend(); ++it)
            if (fn(fn_user, it->first.c_str(), it->second ? 1 : 0))
                break;
        return SL_OK;
    }
    static sl_result replace_file(void* user, const char* path, const void* bytes, size_t size) {
        of(user).files[path].assign(static_cast<const char*>(bytes), size);
        return SL_OK;
    }
    static void destroy(void* user) { ++of(user).destroys; }

    // remove and create_directory stay NULL.
    sl_mount_backend calls(bool writes) {
        sl_mount_backend b{};
        b.user = this;
        b.open = open_file;
        b.read = read_file;
        b.write = writes ? write_file : nullptr;
        b.size = file_size;
        b.close = close_file;
        b.stat = stat_path;
        b.list = list_directory;
        b.write_atomic = writes ? replace_file : nullptr;
        b.destroy = destroy;
        return b;
    }
};

} // namespace

TEST_CASE("a port's own backend serves files and layers over a host directory") {
    TempDir tmp("user_backend");
    write_host_file(tmp / "game/a.txt", "host a");
    write_host_file(tmp / "game/b.txt", "host b");
    FileSystem fs;
    const sl_fs_desc desc = local_desc(1);
    REQUIRE_EQ(fs.start(&desc), SL_OK);
    mount_dir(fs, "game", tmp / "game", 0);
    MemFiles mem;
    mem.files = {{"a.txt", "mem a"}, {"stage/forest.bin", "trees"}};
    const sl_mount_backend calls = mem.calls(false);
    sl_mount mount{};
    REQUIRE_EQ(fs.mount_user_backend("game", &calls, 0, &mount), SL_OK);

    CHECK_EQ(read_all(fs, "game:a.txt"), "mem a");  // the newest layer has it
    CHECK_EQ(read_all(fs, "game:b.txt"), "host b"); // its SL_ERROR_NOT_FOUND hands the open down
    CHECK_EQ(read_all(fs, "game:stage//./forest.bin"), "trees");
    CHECK_EQ(mem.last_path, "stage/forest.bin");
    sl_file_info info{};
    REQUIRE_EQ(fs.stat("game:stage", &info), SL_OK);
    CHECK_EQ(info.is_directory, 1);
    REQUIRE_EQ(fs.stat("game:stage/forest.bin", &info), SL_OK);
    CHECK_EQ(info.size, uint64_t{5});
    CHECK_EQ(info.is_directory, 0);
    REQUIRE_EQ(fs.stat("game:b.txt", &info), SL_OK);
    CHECK_EQ(info.size, uint64_t{6});
    Names names;
    REQUIRE_EQ(fs.list("game:", &Names::add, &names), SL_OK);
    REQUIRE_EQ(names.names.size(), size_t{3});
    CHECK_EQ(names.names[0].c_str(), "a.txt");
    CHECK_EQ(names.names[1].c_str(), "b.txt");
    CHECK_EQ(names.names[2].c_str(), "stage");

    sl_file file{};
    CHECK_EQ(fs.open("game:stage", 0, &file), SL_ERROR_INVALID_ARGUMENT);
    // Without SL_MOUNT_WRITABLE the backend takes no writes, and the host layer is read only too.
    CHECK_EQ(fs.open("game:new.txt", SL_FS_OPEN_WRITE, &file), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(fs.write_atomic("game:new.txt", "x", 1), SL_ERROR_UNSUPPORTED);

    // An asynchronous read runs the backend's read on an I/O thread.
    REQUIRE_EQ(fs.open("game:stage/forest.bin", 0, &file), SL_OK);
    char buffer[5] = {};
    sl_read_desc read{};
    read.file = file;
    read.buffer = buffer;
    read.size = sizeof buffer;
    sl_read_request handle{};
    REQUIRE_EQ(fs.read_async(&read, &handle), SL_OK);
    sl_read_result result{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (fs.read_poll(handle, &result) == SL_ERROR_BUSY && std::chrono::steady_clock::now() < deadline) {
        (void)fs.dispatch();
        std::this_thread::yield();
    }
    CHECK_EQ(result.result, SL_OK);
    CHECK_EQ(result.bytes_read, sizeof buffer);
    CHECK(std::memcmp(buffer, "trees", sizeof buffer) == 0);
    CHECK_EQ(fs.read_release(handle), SL_OK);

    CHECK_EQ(fs.unmount(mount), SL_ERROR_BUSY);
    CHECK_EQ(fs.close(file), SL_OK);
    CHECK_EQ(mem.closes, mem.opens);
    CHECK_EQ(mem.destroys, 0);
    CHECK_EQ(fs.unmount(mount), SL_OK);
    CHECK_EQ(mem.destroys, 1);
    CHECK_EQ(read_all(fs, "game:a.txt"), "host a");
    fs.stop();
    CHECK_EQ(mem.destroys, 1);
}

TEST_CASE("a writable backend takes writes, and the file system checks what a port gives it") {
    FileSystem fs;
    MemFiles mem;
    mem.files = {{"save.dat", "old"}};
    const sl_mount_backend calls = mem.calls(true);
    sl_mount mount{};
    CHECK_EQ(fs.mount_user_backend("mem", &calls, 0, &mount), SL_ERROR_NOT_INITIALIZED);
    const sl_fs_desc desc = local_desc(1);
    REQUIRE_EQ(fs.start(&desc), SL_OK);

    // A refused mount calls nothing.
    CHECK_EQ(fs.mount_user_backend("mem", nullptr, 0, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.mount_user_backend("bad name", &calls, SL_MOUNT_WRITABLE, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.mount_user_backend("mem", &calls, SL_MOUNT_CREATE, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.mount_user_backend("mem", &calls, SL_MOUNT_PACKAGE, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.mount_user_backend("mem", &calls, 0x10u, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(fs.mount_user_backend("mem", &calls, 0, nullptr), SL_ERROR_INVALID_ARGUMENT);
    sl_mount_backend missing = calls;
    missing.list = nullptr;
    CHECK_EQ(fs.mount_user_backend("mem", &missing, 0, &mount), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(mem.destroys, 0);

    REQUIRE_EQ(fs.mount_user_backend("mem", &calls, SL_MOUNT_WRITABLE | SL_MOUNT_CASE_INSENSITIVE, &mount), SL_OK);
    sl_file file{};
    REQUIRE_EQ(fs.open("mem:save.dat", SL_FS_OPEN_WRITE, &file), SL_OK);
    CHECK_EQ(fs.write(file, 0, "new", 3), SL_OK);
    CHECK_EQ(fs.close(file), SL_OK);
    CHECK_EQ(mem.files["save.dat"], "new");
    CHECK_EQ(fs.write_atomic("mem:settings.toml", "a = 1", 5), SL_OK);
    CHECK_EQ(mem.files["settings.toml"], "a = 1");
    // Calls left NULL are unsupported.
    CHECK_EQ(fs.remove("mem:save.dat"), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(fs.create_directory("mem:dir"), SL_ERROR_UNSUPPORTED);

    // A file opened for reading takes no writes, and a read that reports more bytes than were asked for fails.
    REQUIRE_EQ(fs.open("mem:save.dat", 0, &file), SL_OK);
    CHECK_EQ(fs.write(file, 0, "x", 1), SL_ERROR_UNSUPPORTED);
    mem.extra_read = 1;
    char bytes[3] = {};
    size_t got = 99;
    CHECK_EQ(fs.read(file, 0, bytes, sizeof bytes, &got), SL_ERROR_IO);
    CHECK_EQ(got, size_t{0});
    mem.extra_read = 0;
    CHECK_EQ(fs.read(file, 0, bytes, sizeof bytes, &got), SL_OK);
    CHECK_EQ(got, size_t{3});
    CHECK_EQ(fs.close(file), SL_OK);

    // A case-insensitive layer merges names that differ only in case; the newest layer's spelling shows.
    MemFiles upper;
    upper.files = {{"SAVE.DAT", "upper"}};
    const sl_mount_backend upper_calls = upper.calls(false);
    sl_mount upper_mount{};
    REQUIRE_EQ(fs.mount_user_backend("mem", &upper_calls, 0, &upper_mount), SL_OK);
    Names names;
    REQUIRE_EQ(fs.list("mem:", &Names::add, &names), SL_OK);
    REQUIRE_EQ(names.names.size(), size_t{2});
    CHECK_EQ(names.names[0].c_str(), "SAVE.DAT");
    CHECK_EQ(names.names[1].c_str(), "settings.toml");
    // Writes pass the read-only layer by.
    CHECK_EQ(fs.write_atomic("mem:other.txt", "o", 1), SL_OK);
    CHECK_EQ(mem.files["other.txt"], "o");
    CHECK_EQ(fs.unmount(upper_mount), SL_OK);
    CHECK_EQ(upper.destroys, 1);

    // Stopping the file system destroys the backends still mounted.
    fs.stop();
    CHECK_EQ(mem.destroys, 1);
    CHECK_EQ(mem.closes, mem.opens);
}

TEST_CASE("fs.h compiles and works as C") {
    TempDir tmp("c_api");
    CHECK_EQ(sl_test_fs_c(tmp.str().c_str()), 0);
}

TEST_CASE("mods: discover user:mods and external folders, parse mod.toml, and layer files by priority") {
    TempDir user_root("mods_user");
    TempDir base_game("mods_base");
    TempDir ext_mod("mods_ext");

    write_host_file(base_game / "stage.txt", "base");
    write_host_file(user_root / "mods/mod_a/mod.toml",
                    "name = \"Mod Alpha\"\nversion = \"1.2.0\"\nauthor = \"Hero\"\n");
    write_host_file(user_root / "mods/mod_a/files/stage.txt", "from_alpha");
    write_host_file(user_root / "mods/mod_a/textures/tex1_a.png", "png");
    write_host_file(ext_mod / "mod.toml", "name = \"Ext Beta\"\nversion = \"2.0\"\n");
    write_host_file(ext_mod / "files/stage.txt", "from_beta");

    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    const std::string user_root_path = user_root.str();
    sl_fs_desc fsd{};
    fsd.user_root = user_root_path.c_str();
    REQUIRE_EQ(sl_fs_init(&fsd), SL_OK);

    const std::string base_path = base_game.str();
    sl_mount_desc gm{};
    gm.name = "game";
    gm.host_path = base_path.c_str();
    sl_mount gm_handle{0};
    REQUIRE_EQ(sl_fs_mount(&gm, &gm_handle), SL_OK);

    auto read_game_stage = []() -> std::string {
        sl_file f{0};
        if (sl_fs_open("game:stage.txt", 0, &f) != SL_OK)
            return "";
        char buf[64] = {};
        size_t got = 0;
        (void)sl_fs_read(f, 0, buf, sizeof buf - 1, &got);
        (void)sl_fs_close(f);
        return std::string(buf, got);
    };

    REQUIRE_EQ(sl_mods_scan(), SL_OK);
    sl_mod_info mods[8]{};
    REQUIRE_EQ(sl_mods_list(mods, 8), 1u);
    CHECK_EQ(std::string(mods[0].id), "mod_a");
    CHECK_EQ(std::string(mods[0].name), "Mod Alpha");
    CHECK_EQ(std::string(mods[0].version), "1.2.0");
    CHECK_EQ(std::string(mods[0].author), "Hero");
    CHECK_EQ(mods[0].has_files, 1);
    CHECK_EQ(mods[0].has_textures, 1);
    CHECK_EQ(read_game_stage(), "from_alpha");

    // Add external mod at top priority (index 0): it overrides mod_a on game:stage.txt.
    REQUIRE_EQ(sl_mods_add(ext_mod.str().c_str()), SL_OK);
    REQUIRE_EQ(sl_mods_list(mods, 8), 2u);
    CHECK_EQ(std::string(mods[0].name), "Ext Beta");
    CHECK_EQ(read_game_stage(), "from_beta");

    // Move external mod down below mod_a: mod_a now wins.
    const std::string beta_id = mods[0].id;
    REQUIRE_EQ(sl_mods_move(beta_id.c_str(), 1), SL_OK);
    CHECK_EQ(read_game_stage(), "from_alpha");

    // Disable mod_a: beta wins again; disable beta too: falls back to base game.
    REQUIRE_EQ(sl_mods_set_enabled("mod_a", 0), SL_OK);
    CHECK_EQ(read_game_stage(), "from_beta");
    REQUIRE_EQ(sl_mods_set_enabled(beta_id.c_str(), 0), SL_OK);
    CHECK_EQ(read_game_stage(), "base");

    // Remove external mod.
    REQUIRE_EQ(sl_mods_remove(beta_id.c_str()), SL_OK);
    CHECK_EQ(sl_mods_list(mods, 8), 1u);

    sl_shutdown();
}
