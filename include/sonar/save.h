// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   The save store: a game's saves, each a set of named sections with metadata, kept on a writable mount (sonar/fs.h)
   or in memory.

   Each save is one file, "<name>.slsave", in the store's directory, holding the save's sections and metadata in
   sonarlib's save container. A write goes to "<name>.slsave.tmp", is flushed to the disk and renamed over the save;
   the save it replaces becomes "<name>.slsave.1" and older backups move up to "<name>.slsave.<backups>". A write
   that continues the save the last one began (SL_SAVE_WRITE_KEEP_BACKUPS) replaces the save alone, so a save made in
   several writes keeps the backups of the saves before it. Loading takes the newest copy whose checksums hold, so a
   damaged save falls back to its newest good backup. A memory store keeps the same files in memory (deterministic
   mode and tests) and behaves the same way.

   Errors. A function that returns sl_result returns SL_ERROR_INVALID_ARGUMENT for a zero or stale store or save
   handle, and for a save name that breaks the rule of SL_SAVE_NAME_MAX_LEN. A store on the disk returns the host's
   failures as sonar/fs.h maps them. */
#ifndef SONAR_SAVE_H
#define SONAR_SAVE_H

#include <sonar/fs.h>

SL_EXTERN_C_BEGIN

/** A save store, made by sl_save_store_open and freed by sl_save_store_close. A zero id is no store. */
typedef struct sl_save_store {
    uint32_t id; /**< the store's id; 0 is none */
} sl_save_store;
/** A loaded save, made by sl_save_load and freed by sl_save_release. A zero id is no save. */
typedef struct sl_save {
    uint32_t id; /**< the save's id; 0 is none */
} sl_save;

/** A section's data being migrated; see sl_save_buffer_resize. */
typedef struct sl_save_buffer sl_save_buffer;

/** Upgrades one section from version `from_version` to from_version + 1: reads `data` and writes the new data
    through sl_save_buffer_resize(out, ...). `data` holds `size` bytes and stays valid during the call. Returns
    SL_OK, or an error that fails the load. It runs on the thread calling sl_save_load, which holds a lock that
    opening or closing a store also takes, so it must not open or close a store. */
typedef sl_result (*sl_save_migrate_fn)(void* user, const void* data, size_t size, sl_save_buffer* out);

/** One step of a section's migration, from from_version to from_version + 1, for sl_save_store_desc. A step runs
    only for a section that has a schema, while the section is older than the schema's version. */
typedef struct sl_save_migration {
    const char* section;        /**< the section's id; copied */
    uint32_t from_version;      /**< the version the step upgrades; UINT32_MAX is SL_ERROR_INVALID_ARGUMENT */
    sl_save_migrate_fn migrate; /**< required: the step */
    void* user;                 /**< passed to migrate */
} sl_save_migration;

/** The version of a section the running build writes. Loading migrates older sections step by step and refuses
    newer ones (SL_ERROR_VERSION_MISMATCH). Sections without a schema load as stored. */
typedef struct sl_save_schema {
    const char* section; /**< the section's id; copied */
    uint32_t version;    /**< the version the running build writes */
} sl_save_schema;

/** @name sl_save_store_desc.flags */
/** @{ */
#define SL_SAVE_STORE_MEMORY 0x1u     /**< keep saves in memory, never on the disk */
#define SL_SAVE_STORE_NO_BACKUPS 0x2u /**< keep no backups */
/** @} */

/** @name sl_save_write_desc.flags */
/** @{ */
/** The write continues the save the last write of its name began: it replaces that copy and keeps the backups as they
    are, so the copy it replaces, a step of the same save, becomes no backup. A copy from a newer build is still kept
    as a backup. */
#define SL_SAVE_WRITE_KEEP_BACKUPS 0x1u
/** @} */

/** Most backups a store keeps per save (sl_save_store_desc.backups). */
#define SL_SAVE_MAX_BACKUPS 16
#define SL_SAVE_NAME_MAX_LEN 64    /**< save names: 1 to 64 characters of a-z, 0-9, '_' and '-' */
#define SL_SAVE_SECTION_MAX_LEN 63 /**< section ids: 1 to 63 characters of a-z, 0-9, '_', '-' and '.' */
/** Most sections one sl_save_write takes (sl_save_write_desc.section_count). */
#define SL_SAVE_MAX_SECTIONS 1024

/** Describes a store for sl_save_store_open. */
typedef struct sl_save_store_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_save_store_desc); /**< in C: SL_SIZE(sl_save_store_desc) */
    /** A directory on a writable mount of a host directory; NULL means "user:saves". Created if missing. One whose
        newest writable layer is a port's own backend (sl_fs_mount_backend) is SL_ERROR_UNSUPPORTED. Unused by
        memory stores. */
    const char* path;
    /** SL_SAVE_STORE_* */
    uint32_t flags;
    /** Backups kept per save; 0 means 2, at most SL_SAVE_MAX_BACKUPS. */
    uint32_t backups;
    /** The sections' versions; NULL when schema_count is 0. Copied; the strings need not outlive the call. */
    const sl_save_schema* schemas;
    uint32_t schema_count; /**< entries in schemas */
    /** The migration steps; NULL when migration_count is 0. Copied, as schemas are. */
    const sl_save_migration* migrations;
    uint32_t migration_count; /**< entries in migrations */
} sl_save_store_desc;

/** One section of a save: given to sl_save_write, or read from a loaded save. */
typedef struct sl_save_section {
    /** "game" for the game's data, "port" for the port's additions, "mod.<id>" for a mod's. Ids starting with
        "sonar." are reserved. */
    const char* id;
    uint32_t version; /**< the section's version; sl_save_write stores it as given, without checking the schema */
    const void* data; /**< the section's bytes; NULL only when size is 0 */
    size_t size;      /**< bytes in data */
} sl_save_section;

/** A save's metadata: given to sl_save_write through sl_save_write_desc, or filled by sl_save_get_metadata. */
typedef struct sl_save_metadata {
    uint32_t struct_size SL_SIZE_INIT(sl_save_metadata); /**< in C: SL_SIZE(sl_save_metadata) */
    const char* port_id;                                 /**< NULL means "" */
    const char* build;                                   /**< NULL means "" */
    /** The ids of the mods in use, mod_count strings, none of them NULL; NULL when mod_count is 0. */
    const char* const* mods;
    uint32_t mod_count;    /**< entries in mods */
    uint64_t play_time_ms; /**< the player's play time, in milliseconds */
    /** Wall-clock time of the save, chosen by the caller (virtual time in deterministic mode). */
    int64_t saved_at_unix_ms;
    /** An RGBA8 image for the save manager, rows top first; NULL or zero size means none. */
    const void* image_rgba8;
    uint32_t image_width;  /**< the image's width in pixels; 0 when there is none */
    uint32_t image_height; /**< the image's height in pixels; 0 when there is none */
} sl_save_metadata;

/** Describes a save for sl_save_write. */
typedef struct sl_save_write_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_save_write_desc); /**< in C: SL_SIZE(sl_save_write_desc) */
    const char* name;                                      /**< required: the save's name (SL_SAVE_NAME_MAX_LEN) */
    const sl_save_metadata* metadata;                      /**< copied by sl_save_write; NULL: none, as a zeroed one */
    const sl_save_section* sections;                       /**< the sections, copied; NULL when section_count is 0 */
    uint32_t section_count;                                /**< entries in sections, at most SL_SAVE_MAX_SECTIONS */
    /** SL_SAVE_WRITE_* bits; 0, as a desc of the size before this field, keeps a backup of the copy replaced. 64 bits
        wide, so that the field grows the struct on 64-bit builds too. */
    uint64_t flags;
} sl_save_write_desc;

/** How a save loaded, filled by sl_save_load. */
typedef struct sl_save_info {
    uint32_t struct_size SL_SIZE_INIT(sl_save_info); /**< in C: SL_SIZE(sl_save_info) */
    /** 0 when the save itself loaded, n when its n-th backup did because newer copies were damaged. */
    uint32_t source;
    /** Damaged copies skipped. */
    uint32_t damaged_copies;
    /** Sections that ran at least one migration. */
    uint32_t migrated_sections;
    /** Counts the save's writes, 1 for the first; 0 when the load failed. */
    uint64_t sequence;
} sl_save_info;

/** Summary of one backup copy of a save, passed to sl_save_list_backups' callback. */
typedef struct sl_save_backup_info {
    uint32_t struct_size SL_SIZE_INIT(sl_save_backup_info); /**< in C: SL_SIZE(sl_save_backup_info) */
    uint32_t copy;            /**< backup copy index: 1 is the newest backup, 2 older, up to SL_SAVE_MAX_BACKUPS */
    uint32_t valid;           /**< nonzero when the backup's checksums hold and this build can read it */
    uint64_t sequence;        /**< write sequence number of this backup, or 0 when not valid */
    int64_t saved_at_unix_ms; /**< wall-clock save time from metadata, or 0 when not valid */
    uint64_t play_time_ms;    /**< play time from metadata, or 0 when not valid */
} sl_save_backup_info;

/** Receives one backup copy's summary, valid only during the call; returns nonzero to stop the listing. */
typedef int (*sl_save_backups_fn)(void* user, const sl_save_backup_info* info);

/** Opens a store. NULL desc means every default: saves on the disk at "user:saves", two backups each. A store on
    the disk needs sl_fs_init and creates its directory; a memory store needs neither. Returns
    SL_ERROR_INVALID_ARGUMENT when out is NULL, flags hold other bits, backups is above SL_SAVE_MAX_BACKUPS,
    schemas or migrations is NULL with a nonzero count, a section id breaks the rule of SL_SAVE_SECTION_MAX_LEN or
    starts with "sonar.", two schemas name one section, or a migration's migrate is NULL or its from_version is
    UINT32_MAX; SL_ERROR_OUT_OF_MEMORY; and for a store on the disk, what sl_fs_create_directory returns for path,
    or SL_ERROR_UNSUPPORTED when path's newest writable layer is not a host directory's mount. Any thread. */
SL_API sl_result sl_save_store_open(const sl_save_store_desc* desc, sl_save_store* out);
/** Closes a store; saves loaded from it stay valid. Calls on stores in progress on other threads finish first. A
    zero or stale handle does nothing. Any thread. */
SL_API void sl_save_store_close(sl_save_store store);

/** Writes a save atomically, keeping the copy it replaces as a backup when that copy is good, unless desc's flags
    hold SL_SAVE_WRITE_KEEP_BACKUPS. Calls on one store are serialized. A copy from a newer build counts as good and is
    kept, with that flag too; a damaged one is not. The new copy's sequence (sl_save_info.sequence) is one more than
    the newest good copy's, or 1 when no copy loads, so a write replaces a damaged save and one from a newer build
    alike. Returns SL_ERROR_INVALID_ARGUMENT when desc is NULL, its flags hold other bits, section_count is above
    SL_SAVE_MAX_SECTIONS, sections or the metadata's mods is NULL with a nonzero count, a mod
    id is NULL, a section id breaks the rule of SL_SAVE_SECTION_MAX_LEN, starts with "sonar." or repeats, a
    section's data is NULL with a nonzero size, or the save is too large to address; SL_ERROR_OUT_OF_MEMORY. Any
    thread. */
SL_API sl_result sl_save_write(sl_save_store store, const sl_save_write_desc* desc);
/** Loads the newest good copy of a save and migrates its sections. SL_ERROR_NOT_FOUND when there is none,
    SL_ERROR_IO when every copy is damaged, SL_ERROR_VERSION_MISMATCH when the save is from a newer build. info
    may be NULL. A copy the host fails to read counts as damaged. A copy from a newer build ends the search, so an
    older backup is not loaded in its place. SL_ERROR_VERSION_MISMATCH also when a section is newer than its schema
    or no chain of migrations leads to the schema's version; a migration's own error fails the load as well.
    SL_ERROR_INVALID_ARGUMENT when out is NULL, SL_ERROR_OUT_OF_MEMORY. Unless out is NULL or the store handle is
    zero or stale, info is filled also when the load fails. Migrations run on the calling thread, outside the
    store's lock. Any thread. */
SL_API sl_result sl_save_load(sl_save_store store, const char* name, sl_save* out, sl_save_info* info);
/** Removes a save with its backups and its temporary file: every copy a store with SL_SAVE_MAX_BACKUPS backups
    could leave, whatever this store keeps. SL_ERROR_NOT_FOUND when neither the save nor a backup exists. Any
    thread. */
SL_API sl_result sl_save_remove(sl_save_store store, const char* name);
/** Receives one save's name, valid only during the call; returns nonzero to stop the listing. */
typedef int (*sl_save_list_fn)(void* user, const char* name);

/** Calls fn for each save name in byte-wise order. SL_ERROR_INVALID_ARGUMENT when fn is NULL,
    SL_ERROR_OUT_OF_MEMORY. Any thread; fn must not call into the same store, and runs under a lock that opening or
    closing a store also takes, so it must not open or close a store. */
SL_API sl_result sl_save_list(sl_save_store store, sl_save_list_fn fn, void* user);

/** The container bytes of a save's newest good copy, for replays and copying between stores. Writes at most
    `capacity` bytes; *size receives the full size. SL_ERROR_INVALID_ARGUMENT when the buffer is too small (a NULL
    buffer asks for the size) or size is NULL. SL_ERROR_NOT_FOUND, SL_ERROR_IO and SL_ERROR_VERSION_MISMATCH as
    sl_save_load finds the copies; SL_ERROR_OUT_OF_MEMORY. Any thread. */
SL_API sl_result sl_save_export(sl_save_store store, const char* name, void* buffer, size_t capacity, size_t* size);
/** Checks container bytes and writes them as a save, atomically and with a backup like sl_save_write. Seeds the
    memory store of a replay from the save recorded with it. The bytes keep their own sequence, and their sections
    are not checked against the schemas. SL_ERROR_INVALID_ARGUMENT when data is NULL with a nonzero size or the
    bytes are not a whole, undamaged container; SL_ERROR_VERSION_MISMATCH for a container from a newer build;
    SL_ERROR_OUT_OF_MEMORY. Any thread. */
SL_API sl_result sl_save_import(sl_save_store store, const char* name, const void* data, size_t size);

/** Lists existing backup copies of `name` (copies 1 through SL_SAVE_MAX_BACKUPS) in ascending copy order, calling
    `fn` for each copy present. SL_ERROR_INVALID_ARGUMENT when `fn` is NULL or `name` is invalid. Any thread. */
SL_API sl_result sl_save_list_backups(sl_save_store store, const char* name, sl_save_backups_fn fn, void* user);
/** Restores backup copy `copy` (1 through SL_SAVE_MAX_BACKUPS) of `name` as the active save, atomically rotating
    the previous active save into backup 1 when backups are enabled so the restore is reversible.
    SL_ERROR_INVALID_ARGUMENT for an invalid name or copy outside 1..SL_SAVE_MAX_BACKUPS, SL_ERROR_NOT_FOUND when
    that backup does not exist, SL_ERROR_IO when it is damaged, SL_ERROR_VERSION_MISMATCH when it is from a newer
    build. Any thread. */
SL_API sl_result sl_save_restore_backup(sl_save_store store, const char* name, uint32_t copy);

/** A loaded save's metadata. Strings and the image point into the save and live as long as it. port_id and build
    are never NULL; mods is NULL when mod_count is 0, and image_rgba8 when the save has no image.
    SL_ERROR_INVALID_ARGUMENT when out is NULL. Any thread. */
SL_API sl_result sl_save_get_metadata(sl_save save, sl_save_metadata* out);
/** The number of sections in a loaded save, other than the reserved "sonar." ones; 0 for a zero or stale handle.
    Any thread. */
SL_API uint32_t sl_save_section_count(sl_save save);
/** Fills out with a loaded save's section at `index`, from 0 to sl_save_section_count - 1 in stored order. The id
    and data point into the save and live as long as it; data is 16-byte aligned. A migrated section has its new
    version and data. SL_ERROR_INVALID_ARGUMENT when out is NULL or index is out of range. Any thread. */
SL_API sl_result sl_save_section_at(sl_save save, uint32_t index, sl_save_section* out);
/** Fills out with a loaded save's section whose id is `id`, as sl_save_section_at does. SL_ERROR_NOT_FOUND when
    the save has no such section, SL_ERROR_INVALID_ARGUMENT when id or out is NULL. Any thread. */
SL_API sl_result sl_save_find_section(sl_save save, const char* id, sl_save_section* out);
/** Frees a loaded save, with the strings and data it handed out. A zero or stale handle does nothing. Any
    thread. */
SL_API void sl_save_release(sl_save save);

/** Resizes the migration output to `size` bytes, keeping its first bytes, and returns it (16-byte aligned), or
    NULL when out of memory or buffer is NULL. A size of 0 returns a pointer that is not NULL. Inside a migration,
    on the thread running it. */
SL_API void* sl_save_buffer_resize(sl_save_buffer* buffer, size_t size);

SL_EXTERN_C_END

#endif
