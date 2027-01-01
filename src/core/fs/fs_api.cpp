// SPDX-License-Identifier: GPL-3.0-or-later
// The C API of fs.h and save.h over the global file system and the save registries.
#include "fs/dispatch.h"
#include "fs/file_system.hpp"
#include "fs/save_store.hpp"
#include "log/log.hpp"

#include <sonar/fs.h>
#include <sonar/base/sized.h>
#include <sonar/save.h>

#include <atomic>
#include <shared_mutex>

using namespace sonar;
using namespace sonar::fs;

namespace sonar {
namespace {

// Open stores and loaded saves. Calls hold the registry's lock shared for their whole length, so close and
// release (exclusive) never free an object another thread is using.
struct SaveRegistry {
    std::shared_mutex stores_mutex;
    HandlePool<SaveStore*> stores;
    std::shared_mutex saves_mutex;
    HandlePool<LoadedSave*> saves;

    ~SaveRegistry() {
        stores.for_each([](uint32_t, SaveStore*& store) { store->destroy(); });
        saves.for_each([](uint32_t, LoadedSave*& save) { mem_delete(save); });
    }
};

std::atomic<uint64_t> opens{0}; // sl_fs_open's calls

SaveRegistry& registry() {
    static SaveRegistry instance;
    return instance;
}

template <class Fn>
sl_result with_store(sl_save_store handle, Fn&& fn) {
    SaveRegistry& r = registry();
    std::shared_lock lock(r.stores_mutex);
    SaveStore** store = r.stores.get(handle);
    return store ? fn(**store) : SL_ERROR_INVALID_ARGUMENT;
}

template <class Fn>
sl_result with_save(sl_save handle, Fn&& fn) {
    SaveRegistry& r = registry();
    std::shared_lock lock(r.saves_mutex);
    LoadedSave** save = r.saves.get(handle);
    return save ? fn(**save) : SL_ERROR_INVALID_ARGUMENT;
}

} // namespace

uint64_t fs::open_count() { return opens.load(std::memory_order_relaxed); }

} // namespace sonar

extern "C" {

sl_result sl_fs_init(const sl_fs_desc* desc) {
    sl_fs_desc scratch;
    if (desc && !(desc = SL_SIZED_READ(sl_fs_desc, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    FileSystem& fs = global_file_system();
    const sl_result result = fs.start(desc);
    if (result == SL_OK && !(desc && (desc->flags & SL_FS_INIT_NO_USER_MOUNT)))
        log_user_dirs(fs.user_dirs().data.c_str());
    return result;
}

void sl_fs_shutdown(void) {
    log_user_dirs(nullptr);
    global_file_system().stop();
}

sl_result sl_fs_user_dir(sl_user_dir_kind which, char* buffer, size_t capacity, size_t* length) {
    FileSystem& fs = global_file_system();
    if (!fs.running())
        return SL_ERROR_NOT_INITIALIZED;
    const PathBuf* dir = fs.user_dirs().get(which);
    if (!dir)
        return SL_ERROR_INVALID_ARGUMENT;
    if (length)
        *length = dir->size();
    if (!buffer || capacity <= dir->size())
        return SL_ERROR_INVALID_ARGUMENT;
    std::memcpy(buffer, dir->c_str(), dir->size() + 1);
    return SL_OK;
}

sl_result sl_fs_mount(const sl_mount_desc* desc, sl_mount* out) {
    sl_mount_desc scratch;
    if (desc && !(desc = SL_SIZED_READ(sl_mount_desc, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return global_file_system().mount(desc, out);
}
sl_result sl_fs_mount_backend(const char* name, const sl_mount_backend* backend, uint32_t flags, sl_mount* out) {
    sl_mount_backend scratch;
    if (backend && !(backend = SL_SIZED_READ(sl_mount_backend, backend, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return global_file_system().mount_user_backend(name, backend, flags, out);
}
sl_result sl_fs_unmount(sl_mount mount) { return global_file_system().unmount(mount); }

sl_result sl_fs_open(const char* path, uint32_t flags, sl_file* out) {
    opens.fetch_add(1, std::memory_order_relaxed);
    return global_file_system().open(path, flags, out);
}
sl_result sl_fs_close(sl_file file) { return global_file_system().close(file); }
sl_result sl_fs_read(sl_file file, uint64_t offset, void* buffer, size_t size, size_t* bytes_read) {
    return global_file_system().read(file, offset, buffer, size, bytes_read);
}
sl_result sl_fs_write(sl_file file, uint64_t offset, const void* data, size_t size) {
    return global_file_system().write(file, offset, data, size);
}
sl_result sl_fs_size(sl_file file, uint64_t* size) { return global_file_system().size(file, size); }
sl_result sl_fs_stat(const char* path, sl_file_info* info) {
    if (!info || !SL_SIZED_CHECK(sl_file_info, info))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_file_info value{};
    const sl_result result = global_file_system().stat(path, &value);
    if (result == SL_OK)
        SL_SIZED_WRITE(sl_file_info, info, value);
    return result;
}
sl_result sl_fs_remove(const char* path) { return global_file_system().remove(path); }
sl_result sl_fs_create_directory(const char* path) { return global_file_system().create_directory(path); }
sl_result sl_fs_write_atomic(const char* path, const void* data, size_t size) {
    return global_file_system().write_atomic(path, data, size);
}
sl_result sl_fs_list(const char* path, sl_fs_list_fn fn, void* user) {
    return global_file_system().list(path, fn, user);
}
sl_result sl_fs_left_out(const char* path, sl_fs_left_info* info) {
    if (!info || !SL_SIZED_CHECK(sl_fs_left_info, info))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_fs_left_info value{};
    const sl_result result = global_file_system().left_out(path, &value);
    if (result == SL_OK)
        SL_SIZED_WRITE(sl_fs_left_info, info, value);
    return result;
}

sl_result sl_fs_read_async(const sl_read_desc* desc, sl_read_request* out) {
    sl_read_desc scratch;
    if (desc && !(desc = SL_SIZED_READ(sl_read_desc, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return global_file_system().read_async(desc, out);
}
sl_result sl_fs_read_poll(sl_read_request read, sl_read_result* result) {
    if (!result || !SL_SIZED_CHECK(sl_read_result, result))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_read_result value{};
    const sl_result polled = global_file_system().read_poll(read, &value);
    if (polled == SL_OK)
        SL_SIZED_WRITE(sl_read_result, result, value);
    return polled;
}
sl_result sl_fs_read_release(sl_read_request read) { return global_file_system().read_release(read); }
uint32_t sl_fs_dispatch(void) { return global_file_system().dispatch(); }

// ---- Save store ----

sl_result sl_save_store_open(const sl_save_store_desc* desc, sl_save_store* out) {
    sl_save_store_desc scratch;
    if (!out || (desc && !(desc = SL_SIZED_READ(sl_save_store_desc, desc, &scratch))))
        return SL_ERROR_INVALID_ARGUMENT;
    SaveStore* store = nullptr;
    const sl_result result = SaveStore::open(global_file_system(), desc, &store);
    if (result != SL_OK)
        return result;
    SaveRegistry& r = registry();
    std::unique_lock lock(r.stores_mutex);
    const uint32_t id = r.stores.create(store);
    if (!id) {
        lock.unlock();
        store->destroy();
        return SL_ERROR_OUT_OF_MEMORY;
    }
    out->id = id;
    return SL_OK;
}

void sl_save_store_close(sl_save_store handle) {
    SaveRegistry& r = registry();
    SaveStore* store = nullptr;
    {
        std::unique_lock lock(r.stores_mutex);
        SaveStore** found = r.stores.get(handle);
        if (!found)
            return;
        store = *found;
        r.stores.destroy(handle);
    }
    store->destroy();
}

sl_result sl_save_write(sl_save_store store, const sl_save_write_desc* desc) {
    sl_save_write_desc scratch;
    if (!desc || !(desc = SL_SIZED_READ_GROWN(sl_save_write_desc, flags, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_save_write_desc write = *desc;
    sl_save_metadata metadata_scratch;
    if (write.metadata && !(write.metadata = SL_SIZED_READ(sl_save_metadata, write.metadata, &metadata_scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return with_store(store, [&](SaveStore& s) { return s.write(write); });
}

sl_result sl_save_load(sl_save_store store, const char* name, sl_save* out, sl_save_info* info) {
    if (!out || (info && !SL_SIZED_CHECK(sl_save_info, info)))
        return SL_ERROR_INVALID_ARGUMENT;
    LoadedSave* save = nullptr;
    sl_save_info value{};
    const sl_result result = with_store(store, [&](SaveStore& s) {
        const sl_result loaded = s.load(name, &save, info ? &value : nullptr);
        if (info)
            SL_SIZED_WRITE(sl_save_info, info, value);
        return loaded;
    });
    if (result != SL_OK)
        return result;
    SaveRegistry& r = registry();
    std::unique_lock lock(r.saves_mutex);
    const uint32_t id = r.saves.create(save);
    if (!id) {
        lock.unlock();
        mem_delete(save);
        return SL_ERROR_OUT_OF_MEMORY;
    }
    out->id = id;
    return SL_OK;
}

sl_result sl_save_remove(sl_save_store store, const char* name) {
    return with_store(store, [&](SaveStore& s) { return s.remove(name); });
}

sl_result sl_save_list(sl_save_store store, sl_save_list_fn fn, void* user) {
    return with_store(store, [&](SaveStore& s) { return s.list(fn, user); });
}

sl_result sl_save_export(sl_save_store store, const char* name, void* buffer, size_t capacity, size_t* size) {
    return with_store(store, [&](SaveStore& s) { return s.export_save(name, buffer, capacity, size); });
}

sl_result sl_save_import(sl_save_store store, const char* name, const void* data, size_t size) {
    return with_store(store, [&](SaveStore& s) { return s.import(name, data, size); });
}

sl_result sl_save_list_backups(sl_save_store store, const char* name, sl_save_backups_fn fn, void* user) {
    return with_store(store, [&](SaveStore& s) { return s.list_backups(name, fn, user); });
}

sl_result sl_save_restore_backup(sl_save_store store, const char* name, uint32_t copy) {
    return with_store(store, [&](SaveStore& s) { return s.restore_backup(name, copy); });
}

sl_result sl_save_get_metadata(sl_save save, sl_save_metadata* out) {
    if (!out || !SL_SIZED_CHECK(sl_save_metadata, out))
        return SL_ERROR_INVALID_ARGUMENT;
    return with_save(save, [&](LoadedSave& s) {
        SL_SIZED_WRITE(sl_save_metadata, out, s.decoded.metadata);
        return SL_OK;
    });
}

uint32_t sl_save_section_count(sl_save save) {
    uint32_t count = 0;
    (void)with_save(save, [&](LoadedSave& s) {
        count = static_cast<uint32_t>(s.sections.size());
        return SL_OK;
    });
    return count;
}

sl_result sl_save_section_at(sl_save save, uint32_t index, sl_save_section* out) {
    if (!out)
        return SL_ERROR_INVALID_ARGUMENT;
    return with_save(save, [&](LoadedSave& s) {
        if (index >= s.sections.size())
            return SL_ERROR_INVALID_ARGUMENT;
        *out = s.sections[index];
        return SL_OK;
    });
}

sl_result sl_save_find_section(sl_save save, const char* id, sl_save_section* out) {
    if (!id || !out)
        return SL_ERROR_INVALID_ARGUMENT;
    return with_save(save, [&](LoadedSave& s) {
        for (const sl_save_section& section : s.sections) {
            if (std::strcmp(section.id, id) == 0) {
                *out = section;
                return SL_OK;
            }
        }
        return SL_ERROR_NOT_FOUND;
    });
}

void sl_save_release(sl_save handle) {
    SaveRegistry& r = registry();
    LoadedSave* save = nullptr;
    {
        std::unique_lock lock(r.saves_mutex);
        LoadedSave** found = r.saves.get(handle);
        if (!found)
            return;
        save = *found;
        r.saves.destroy(handle);
    }
    mem_delete(save);
}

void* sl_save_buffer_resize(sl_save_buffer* buffer, size_t size) {
    if (!buffer || !buffer->bytes.resize(size))
        return nullptr;
    // A zero-size buffer may have no block yet; callers still get a usable pointer.
    return size ? buffer->bytes.data() : static_cast<void*>(buffer);
}

} // extern "C"
