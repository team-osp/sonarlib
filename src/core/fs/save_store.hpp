// SPDX-License-Identifier: GPL-3.0-or-later
// The save store behind save.h: files, backups, recovery and migrations. One SaveStore holds its saves either in a host
// directory or in memory; both run the same steps through a SaveStorage, so a memory store behaves exactly like a file
// store.
//
// A write, for save "s" with backups enabled:
//   1. Encode the save. Its sequence is one more than the newest good copy's (1 when there is none).
//   2. Write "s.slsave.tmp" and flush it to the disk.
//   3. When "s.slsave" is good: move "s.slsave.<n>" to "s.slsave.<n+1>" from the oldest kept backup down, then
//      write the good bytes to "s.slsave.1" and flush. A damaged save is never kept as a backup;
//      one from a newer build is.
//   4. Rename "s.slsave.tmp" over "s.slsave" and flush the directory.
// "s.slsave" is a good save at every point, so a crash loses at most the write in progress; a leftover
// ".slsave.tmp" is ignored and replaced by the next write.
#pragma once

#include "fs/file_system.hpp"
#include "fs/save_format.hpp"

#include <sonar/save.h>

#include <mutex>

struct sl_save_buffer {
    sonar::ByteBuffer bytes;
};

namespace sonar::fs {

// Where a store's files live. Names are file names inside the store ("s.slsave.1").
class SaveStorage {
  public:
    // SL_ERROR_NOT_FOUND when the file does not exist.
    virtual sl_result read(const char* name, ByteBuffer& out) = 0;
    // Creates or replaces the file and flushes it to the disk.
    virtual sl_result write_synced(const char* name, const void* data, size_t size) = 0;
    // Renames a file, replacing `to`. SL_ERROR_NOT_FOUND when `from` does not exist.
    virtual sl_result rename(const char* from, const char* to) = 0;
    // SL_ERROR_NOT_FOUND when the file does not exist.
    virtual sl_result remove(const char* name) = 0;
    // Calls fn for each file, in no particular order.
    virtual sl_result list(bool (*fn)(void* user, const char* name), void* user) = 0;
    // Optional low-RAM streaming hooks for console block storage: read only a save's header prefix or stream a save
    // from two contiguous pieces without allocating a full duplicate buffer on the heap.
    virtual sl_result read_prefix(const char*, void*, size_t, size_t*) { return SL_ERROR_UNSUPPORTED; }
    virtual sl_result write_two_parts(const char*, const void*, size_t, const void*, size_t) {
        return SL_ERROR_UNSUPPORTED;
    }
    // Makes renames and removals durable.
    virtual sl_result sync() = 0;
    virtual void destroy() = 0;

  protected:
    ~SaveStorage() = default;
};

// A loaded save (sl_save).
struct LoadedSave {
    ByteBuffer file;
    save::Decoded decoded;
    // Game sections (not "sonar."), with migrated data where a migration ran.
    Vector<sl_save_section> sections;
    Vector<sl_save_buffer> migrated;
};

class SaveStore {
  public:
    // For tests: stop a write as a crash would, after the given step (see above).
    enum class CrashPoint { none, after_temp, after_backup };

    // Opens a store. A file store needs `fs` running and resolves its directory now.
    static sl_result open(FileSystem& fs, const sl_save_store_desc* desc, SaveStore** out);
    // Use open() and destroy().
    SaveStore() = default;
    ~SaveStore();
    SaveStore(const SaveStore&) = delete;
    SaveStore& operator=(const SaveStore&) = delete;
    void destroy();

    sl_result write(const sl_save_write_desc& desc);
    sl_result import(const char* name, const void* data, size_t size);
    sl_result load(const char* name, LoadedSave** out, sl_save_info* info);
    sl_result remove(const char* name);
    sl_result list(sl_save_list_fn fn, void* user);
    sl_result export_save(const char* name, void* buffer, size_t capacity, size_t* size);
    sl_result list_backups(const char* name, sl_save_backups_fn fn, void* user);
    sl_result restore_backup(const char* name, uint32_t copy);

    // For tests: the store's files, to damage them.
    SaveStorage& storage() { return *storage_; }
    void set_crash_point(CrashPoint point) {
        std::lock_guard lock(mutex_);
        crash_ = point;
    }

  private:
    struct Schema {
        char section[SL_SAVE_SECTION_MAX_LEN + 1];
        uint32_t version;
    };
    struct Migration {
        char section[SL_SAVE_SECTION_MAX_LEN + 1];
        uint32_t from_version;
        sl_save_migrate_fn migrate;
        void* user;
    };
    // The newest good copy of a save.
    struct Copy {
        uint32_t source = 0;
        uint32_t damaged = 0;
    };

    // Under mutex_.
    sl_result read_newest(const char* name, ByteBuffer& bytes, save::Decoded& decoded, Copy& copy);
    // Writes bytes as the save, keeping the copy they replace as a backup unless keep_backups.
    sl_result commit(const char* name, const ByteBuffer& bytes, bool keep_backups = false);
    sl_result migrate(LoadedSave& save, uint32_t* migrated);

    std::mutex mutex_;
    SaveStorage* storage_ = nullptr;
    uint32_t backups_ = 0;
    Vector<Schema> schemas_;
    Vector<Migration> migrations_;
    CrashPoint crash_ = CrashPoint::none;
};

// The file names of a save: "<name>.slsave", ".slsave.tmp", ".slsave.<copy>" (copy 0 is the save itself).
bool save_file_name(const char* name, uint32_t copy, PathBuf& out);
bool save_temp_name(const char* name, PathBuf& out);

} // namespace sonar::fs
