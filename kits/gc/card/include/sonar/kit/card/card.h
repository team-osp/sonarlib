// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   A virtual GameCube memory card with the console card library's semantics, for ports that keep the game's card code.
   The Dolphin SDK kit (sonar/kit/dolphin_sdk) defines the SDK's CARD functions on it.

   - Two slots, 0 and 1. A card is inserted into a slot, mounted before use, and unmounted; ejecting a mounted
     card calls the detach callback given at mount.
   - Files are found by name among the game's own files: the game and maker codes given at init and the name,
     compared byte for byte; sl_memcard_set_owner gives a slot another game's codes, as CARDSetDiskID did.
     A file of another game is reached only by directory slot, and only for reading and its status, and only when
     it is public (SL_CARD_PERM_PUBLIC).
   - Results are the card library's codes, values included, so glue passes them through.
   - Every call does its work before it returns. A call without a callback returns its result. A call given one returns
     SL_MEMCARD_READY once it has started, or the error that kept it from starting without calling the callback, as the
     card library's did; the callback then gets the result in interrupt context, raised through core os as the call ends
     and delivered at the next sl_os_irq_dispatch in deterministic mode. Until it runs the slot is busy: SL_MEMCARD_BUSY
     from sl_memcard_get_result and from any other call on the slot. In deterministic mode a call on a game thread,
     outside interrupt context, that finds its slot busy is itself a dispatch point: it delivers os's pending interrupts
     first, as normal mode delivered them at the raise, so a game that polls the result until it is no longer busy sees
     the callback run. With interrupts disabled the slot stays busy, as on the console.
   - The slot errors. A call on the slot's mounted card (sl_memcard_check, sl_memcard_format, sl_memcard_get_serial,
     sl_memcard_free_space and the file and directory entry calls) first returns SL_MEMCARD_FATAL_ERROR before init
     or for a slot past the last, SL_MEMCARD_NO_CARD when the slot holds no mounted card, and SL_MEMCARD_BUSY while
     the slot's callback is pending: without calling the callback, and leaving the slot's result as it was. Any other
     error that keeps an operation from starting becomes the slot's result, as does the result of a call without a
     callback, and the result a callback gets, when it runs.
   - Every change reaches the save store before the call returns, one save per card file, written atomically: the
     file's directory entry and blocks in the GCI layout (sonar/fmt/card/card.h), so exporting a file is a copy.
     A card interrupted mid-save keeps every completed write, as the console's card did.
   - The store's backups of a file (sl_save_store_desc.backups) are the game's earlier saves, whole. A game writes a
     save in several steps; writes of a file's blocks less than 5 seconds apart, up to a minute after the first, count
     as one save, from the file's creation on. The first keeps the copy it replaces as a backup; the rest, and a change
     to the file's entry alone (status, permissions, name), replace the newest copy and keep the backups as they are
     (SL_SAVE_WRITE_KEEP_BACKUPS). Deleting a file removes its backups too, as the console's delete was final.

   Saves in the store: "<card name>" holds the card's header (its size, encoding and serial) in a section
   "card.header", and "<card name>-f<slot>" (three digits) each file in a section "card.gci". No other saves of the
   store may start with "<card name>-f".

   Calls come from game threads under the CPU token or from interrupt context, as the card library's did; a
   callback may start the slot's next operation. */
#ifndef SONAR_KIT_CARD_CARD_H
#define SONAR_KIT_CARD_CARD_H

#include <sonar/fmt/card/card.h>
#include <sonar/save.h>

SL_EXTERN_C_BEGIN

/** The slots, numbered 0 and 1. */
#define SL_MEMCARD_SLOTS 2u
#define SL_MEMCARD_READ_SIZE 512u /**< reads start and end on multiples of this */

/** The card library's result codes. */
typedef enum sl_memcard_result {
    SL_MEMCARD_READY = 0,               /**< done; what a call given a callback returns once it has started */
    SL_MEMCARD_BUSY = -1,               /**< the slot's callback is still pending */
    SL_MEMCARD_WRONG_DEVICE = -2,       /**< not a memory card: the card library's value, which the kit never returns */
    SL_MEMCARD_NO_CARD = -3,            /**< no card in the slot, or none mounted */
    SL_MEMCARD_NO_FILE = -4,            /**< no such file, or a free directory slot */
    SL_MEMCARD_IO_ERROR = -5,           /**< the save store could not take a change, or a view's host copy could not be
                                             allocated: the card is as it was, but a format that fails may have removed
                                             files */
    SL_MEMCARD_BROKEN = -6,             /**< the card's header save is damaged: format it */
    SL_MEMCARD_EXIST = -7,              /**< another file of that name and those codes is on the card */
    SL_MEMCARD_NO_ENTRY = -8,           /**< all 127 directory slots are in use */
    SL_MEMCARD_INSUFFICIENT_SPACE = -9, /**< the card has too few free blocks */
    SL_MEMCARD_NO_PERMISSION = -10,     /**< another game's file: one that is not public, or any for a change; or a
                                             permission bit that cannot be set */
    SL_MEMCARD_LIMIT = -11,             /**< past the file's end */
    SL_MEMCARD_NAME_TOO_LONG = -12,     /**< the name is NULL or longer than 32 bytes */
    SL_MEMCARD_ENCODING = -13,          /**< mounted, but the card's encoding is not the console's */
    SL_MEMCARD_CANCELED = -14,          /**< canceled: the card library's value, which the kit never returns */
    SL_MEMCARD_FATAL_ERROR = -128       /**< a bad argument (a size or offset off its unit, a slot out of range), the
                                             kit not started, or memory a create or a write could not allocate */
} sl_memcard_result;

/** A short English description of a card library result: static text, and "unknown result" for a value
    sl_memcard_result does not name. Any thread. */
SL_API const char* sl_memcard_result_string(sl_memcard_result result);

/** An operation's completion, in interrupt context: `user` as the call was given it, the slot, and the operation's
    result. */
typedef void (*sl_memcard_callback)(void* user, uint32_t slot, sl_memcard_result result);

/** The most views a desc may give. */
#define SL_MEMCARD_MAX_VIEWS 16u
/** A view's host copy starts on a multiple of this, as the card library's buffers did. */
#define SL_MEMCARD_HOST_ALIGN 32u

/** A view of the game's files whose names start with `prefix`: they stay in the console's bytes on the card, in the
    store and in what is exported, and the game reads and writes them in the host's layout, whole or a part at a time.
    Where two views' prefixes start a name, the longer one covers it. Another game's file, and a file no view covers,
    is read and written as its bytes.

    The kit keeps a copy of each covered file in the host's layout, made at its first read or write: zeroed, then
    to_host from the file's console bytes. A read copies from it. A write copies into it, then to_console converts the
    whole host copy over the file's console bytes from before the write, and the result is committed as one change. A
    change to the file's entry that keeps it in its view (set_graphics, set_entry, set_permissions, rename) calls
    to_console again with the new entry and commits the entry and the bytes together. The copy is dropped when the
    file is deleted, the card formatted or ejected, the kit shut down, or a rename (set_entry changing the name or the
    codes) moves the file to another view or to none. A refused change leaves the entry, the console bytes and the
    host copy as they were; a host copy that cannot be allocated fails the call with SL_MEMCARD_IO_ERROR.

    The view's contract:
    - Both functions convert the whole file, `length` bytes: its blocks times SL_CARD_BLOCK_SIZE. They must not call
      the kit, and run under its lock on the caller's thread: a game thread, or interrupt context.
    - `host` starts on a multiple of SL_MEMCARD_HOST_ALIGN, so a view may convert a structure of that alignment in
      place.
    - `entry` is the file's directory entry as it is at the call, valid only during it: its name (file_name, 32 bytes,
      not NUL-terminated), and where its banner, icons and comment are. A game that keeps its data after its graphics
      finds it at sl_card_graphics_layout's `data`, as the card library's offsetData.
    - to_console keeps every console byte it does not convert, so the bytes no field names stay as the console wrote
      them.
    - Converting a file to the host and back gives its console bytes again, so a file read and never written exports
      as it came.
    - A checksum the game keeps over the file is the view's to carry: valid in the console's bytes exactly when it is
      valid in the host's.
    - A view converts any bytes, damaged ones included: a value it does not know stays as it is. */
typedef struct sl_memcard_view {
    const char* prefix; /**< the game's files whose names start with this: 1 to 32 bytes */
    /** Converts the file's `console` bytes into `host`, the host's layout, which the kit zeroed first. */
    void (*to_host)(void* user, const sl_card_dir_entry* entry, const void* console, void* host, uint32_t length);
    /** Converts `host`, the file's host copy, over `console`, which holds its console bytes from before the change. */
    void (*to_console)(void* user, const sl_card_dir_entry* entry, const void* host, void* console, uint32_t length);
    void* user; /**< handed to both functions */
} sl_memcard_view;

/** Optional lossless storage codec that transforms raw block bytes when persisting files to the save store and
    restores them on load, leaving GCI bytes in memory and exports bit-exact. Useful on space-constrained targets
    (e.g. Dreamcast VMU) when a game stores encrypted incompressible blocks.

    - `encode` returns nonzero when it wrote `*out_size` bytes (`<= out_cap`) into `out`, or 0 to store raw bytes
      unchanged.
    - `decode` returns nonzero when it reconstructed exact `raw_size` bytes into `out`, or 0 on failure. */
typedef struct sl_memcard_storage_codec {
    void* user; /**< caller context pointer handed to `encode` and `decode` */
    /** Converts `raw_size` unencrypted/raw card block bytes into compressible `out` bytes (`*out_size <= out_cap`). */
    int (*encode)(void* user, const sl_card_dir_entry* entry, const uint8_t* raw_blocks, size_t raw_size, uint8_t* out,
                  size_t out_cap, size_t* out_size);
    /** Reconstructs exact `raw_size` raw card block bytes into `out` from `stored` (`stored_size` bytes). */
    int (*decode)(void* user, const sl_card_dir_entry* entry, const uint8_t* stored, size_t stored_size, uint8_t* out,
                  size_t raw_size);
} sl_memcard_storage_codec;

/** Registers or clears (`codec == NULL`) the process-wide storage codec used by the card kit and store API. Any
    thread. */
SL_API void sl_memcard_set_storage_codec(const sl_memcard_storage_codec* codec);

/** The card library's setup (sl_memcard_init): where cards persist, the running game, the console's encoding and the
    views of the game's files. */
typedef struct sl_memcard_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_memcard_desc); /**< in C: SL_SIZE(sl_memcard_desc) */
    /** Where cards persist; an id of 0 keeps them in memory only, lost at shutdown or eject. */
    sl_save_store store;
    /** The running game, as its disc header names it: the owner of the files it creates and finds by name. */
    uint8_t game_code[4];
    uint8_t maker_code[2]; /**< its maker, as the disc header names it */
    /** The console's character encoding, 0 ANSI or 1 Shift JIS: what format writes and mount expects. */
    uint16_t encoding;
    /** The views of the game's files, at most SL_MEMCARD_MAX_VIEWS, copied with their prefixes at init. */
    const sl_memcard_view* views;
    uint32_t view_count; /**< how many views there are; views may be NULL when it is 0 */
} sl_memcard_desc;

/** Starts the virtual card library, with the cards the slots' settings name as they are in effect
    (sl_memcard_settings_bind), and both slots empty without them. A name the kit refuses leaves its slot empty and is
    logged, and init still succeeds. SL_ERROR_INVALID_ARGUMENT for a NULL desc (the game's codes have no default), more
    than SL_MEMCARD_MAX_VIEWS views, NULL views with a view_count, or a view whose prefix is NULL, empty, longer than 32
    bytes or another view's, or that lacks a function; SL_ERROR_NOT_INITIALIZED before core os starts;
    SL_ERROR_ALREADY_INITIALIZED while started; SL_ERROR_OUT_OF_MEMORY when the kit's interrupt cannot be created or a
    setting's value cannot be held. Game thread. */
SL_API sl_result sl_memcard_init(const sl_memcard_desc* desc);
/** Takes both cards out, without calling their detach callbacks, drops callbacks not yet delivered and setting changes
    not yet taken, and stops. It does nothing while the kit is stopped. Game thread. */
SL_API void sl_memcard_shutdown(void);

/** The longest card name: a card's saves add "-f<slot>" to it within SL_SAVE_NAME_MAX_LEN. */
#define SL_MEMCARD_CARD_NAME_MAX_LEN 59u

/** A card to insert (sl_memcard_insert). */
typedef struct sl_memcard_card_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_memcard_card_desc); /**< in C: SL_SIZE(sl_memcard_card_desc) */
    /** The card's save name in the store: 1 to SL_MEMCARD_CARD_NAME_MAX_LEN characters of a-z, 0-9, '_' and '-', not
        ending in "-f" and three digits, which name a card's file saves. */
    const char* name;
    /** For a card the store does not hold yet, which is formatted: 4, 8, 16, 32, 64 or 128; 0 means 16. */
    uint16_t size_mbits;
} sl_memcard_card_desc;

/** Inserts a card into an empty slot: the one the store holds under the name, or a newly formatted one written to it,
    with the file saves the store holds under the name. File saves that are damaged or do not fit the card are left in
    the store, logged and not shown. A card whose header save is damaged goes in broken, showing no files until it is
    formatted. SL_ERROR_INVALID_ARGUMENT for a slot past the last, a NULL desc, a name that is not a card name or a
    size_mbits that is not a card size (sl_memcard_card_desc); SL_ERROR_NOT_INITIALIZED before sl_memcard_init;
    SL_ERROR_BUSY when the slot holds a card or the other slot holds this one; SL_ERROR_IO when the store cannot be read
    or written. Game thread. */
SL_API sl_result sl_memcard_insert(uint32_t slot, const sl_memcard_card_desc* desc);
/** Ejects the slot's card. When it was mounted, its detach callback runs with SL_MEMCARD_NO_CARD in interrupt context;
    a callback of an operation not yet delivered still runs, with the operation's result. It does nothing before init,
    for a slot past the last or for an empty slot. Game thread. */
SL_API void sl_memcard_eject(uint32_t slot);
/** Reloads the card currently in `slot` from the save store, dropping any cached host copies and detaching a mounted
    card cleanly through the completion interrupt so the game re-mounts and reads the updated files. Safe from any
    thread (including the UI/main thread). SL_ERROR_NOT_INITIALIZED before init, SL_ERROR_INVALID_ARGUMENT for a slot
    past the last, SL_ERROR_NOT_FOUND when the slot is empty, SL_ERROR_IO when the store fails. */
SL_API sl_result sl_memcard_reload(uint32_t slot);

/** The name of the card in the slot, mounted or not, copied to `name` with its NUL: SL_MEMCARD_READY. With no card, for
    a slot past the last and before init, it writes "" and returns SL_MEMCARD_NO_CARD. SL_MEMCARD_FATAL_ERROR for a
    NULL `name` or a `capacity` under SL_MEMCARD_CARD_NAME_MAX_LEN + 1, which every name fits; it writes "" when
    `capacity` is not 0. Any thread. */
SL_API sl_memcard_result sl_memcard_get_card(uint32_t slot, char* name, size_t capacity);

/** Registers the card in each slot as a library setting (settings.h), on the first call, so a player picks it, keeps
    it across runs and changes it in the overlay:
      kit.card.slot_a  string "Memory card in slot A", default default_a, applied at the tick boundary
      kit.card.slot_b  string "Memory card in slot B", default default_b, applied at the tick boundary
    A value is a card's name in the store, and empty, as a NULL default is, for no card. Bind before
    sl_memcard_init, which takes the cards the settings name and puts them in. While the kit is stopped a change only
    sets the value. A bind while it runs changes no slot; since init took neither name, the next change of either
    setting puts in the cards both name.

    While the kit runs, a change of either setting compares both with the names the kit last took, and each slot whose
    setting differs has its card pulled and the one named put in, as a hand at the console did. The setting's watch,
    on the thread that applies the change, raises the kit's interrupt: under a virtual clock it runs at the CPU's next
    dispatch, and under a host clock it may run inside the watch. There, after the completions it delivers, every
    changed slot's card is ejected as sl_memcard_eject does before any goes in as sl_memcard_insert does, a new card
    at 16 Mbit. A tick boundary applies every pending change before any watch runs, so both settings changed at one
    boundary exchange the two cards, under either clock. Each detach callback the ejects call for then runs with
    SL_MEMCARD_NO_CARD, in slot order, in the same interrupt.

    A name that is not a card name (sl_memcard_card_desc), that the other slot holds, or whose card cannot be read
    leaves its slot empty and is logged as a warning, a longer name than a card's by its first
    SL_MEMCARD_CARD_NAME_MAX_LEN characters and "...", and the setting keeps it; it is not tried again until it changes.
    A card whose header save is damaged goes in broken, as sl_memcard_insert puts it in.

    The settings stay registered until sl_shutdown. A call after one that failed finishes what it left, and the
    watch is never installed twice. SL_ERROR_NOT_INITIALIZED before sl_init, or the registration's or the watch's
    error (sl_settings_add_watch). Main thread. */
SL_API sl_result sl_memcard_settings_bind(const char* default_a, const char* default_b);

/** The slot's last result: SL_MEMCARD_BUSY while an operation's callback is pending, SL_MEMCARD_NO_CARD with no card,
    else the last operation's result (SL_MEMCARD_READY for a card just inserted). SL_MEMCARD_FATAL_ERROR before init or
    for a slot past the last. Like every call that finds its slot busy, it is a dispatch point in deterministic mode.
    Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_get_result(uint32_t slot);

/** Whether the slot holds a card, mounted or not, and its size in megabits and its sector size (SL_CARD_BLOCK_SIZE):
    SL_MEMCARD_READY. SL_MEMCARD_NO_CARD without one; SL_MEMCARD_FATAL_ERROR before init or for a slot past the last. A
    pending callback does not matter. size_mbits and sector_size may be NULL. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_probe(uint32_t slot, uint32_t* size_mbits, uint32_t* sector_size);

/** Mounts the slot's card, which then takes the calls on a mounted card: SL_MEMCARD_BROKEN when its header save is
    damaged, SL_MEMCARD_ENCODING when its encoding is not the desc's, else SL_MEMCARD_READY, the card mounted in each
    case. detach, NULL for none, runs with detach_user and SL_MEMCARD_NO_CARD when the card is ejected while mounted; a
    second mount replaces it. SL_MEMCARD_FATAL_ERROR before init or for a slot past the last, SL_MEMCARD_NO_CARD without
    a card and SL_MEMCARD_BUSY while the slot's callback is pending, without calling the callback and leaving the slot's
    result as it was. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_mount(uint32_t slot, sl_memcard_callback detach, void* detach_user,
                                          sl_memcard_callback callback, void* user);
/** Unmounts the slot's card, at once and without a callback, forgetting its detach callback: SL_MEMCARD_READY, which
    becomes the slot's result. SL_MEMCARD_FATAL_ERROR before init or for a slot past the last, SL_MEMCARD_NO_CARD
    without a card, mounted or not, SL_MEMCARD_BUSY while the slot's callback is pending. Game thread or interrupt
    context. */
SL_API sl_memcard_result sl_memcard_unmount(uint32_t slot);
/** Checks the mounted card: SL_MEMCARD_BROKEN when its header save is damaged, else SL_MEMCARD_READY; and the slot
    errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_check(uint32_t slot, sl_memcard_callback callback, void* user);
/** Formats the mounted card with the console's encoding (the desc's) and a new serial, removing every file save the
    store holds under the card's name; a card whose header save was damaged is whole again. SL_MEMCARD_IO_ERROR when
    the store fails, the file saves removed before it staying removed; and the slot errors. Game thread or interrupt
    context. */
SL_API sl_memcard_result sl_memcard_format(uint32_t slot, sl_memcard_callback callback, void* user);
/** The game and maker codes whose files the slot's calls find by name, create, change and delete, as the card library's
    CARDSetDiskID set them: the init desc's, until this call, through ejects and mounts. It needs no card. NULL
    game_code or maker_code takes the desc's back. Views cover only the desc's game's files, and other games' public
    files stay readable by directory slot. SL_MEMCARD_READY; SL_MEMCARD_FATAL_ERROR before init or for a slot past the
    last, SL_MEMCARD_BUSY while the slot's callback is pending. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_set_owner(uint32_t slot, const uint8_t game_code[4], const uint8_t maker_code[2]);
/** The mounted card's serial, as its header keeps it (sl_memcard_store_new_serial), copied to `serial` when it is not
    NULL: SL_MEMCARD_READY, or the slot errors, SL_MEMCARD_NO_CARD without a mounted card among them. Game thread or
    interrupt context. */
SL_API sl_memcard_result sl_memcard_get_serial(uint32_t slot, uint8_t serial[32]);

/** The mounted card's free bytes (free blocks times SL_CARD_BLOCK_SIZE) and free directory slots. Either may be NULL.
    SL_MEMCARD_READY, or the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_free_space(uint32_t slot, uint32_t* bytes, uint32_t* files);

/* ---- Files ---- */

/** A file found or created, as sl_memcard_read and sl_memcard_write take it: its directory slot, and its length in
    bytes. They reach whatever file the directory slot holds at the call. */
typedef struct sl_memcard_file {
    uint32_t slot;    /**< the card's slot */
    uint32_t file_no; /**< its directory slot, 0 to 126 */
    uint32_t length;  /**< its bytes: its blocks times SL_CARD_BLOCK_SIZE */
} sl_memcard_file;

/** Finds the game's file of that name. SL_MEMCARD_NO_FILE when it has none, also for a NULL name or one longer than 32
    bytes; and the slot errors. out may be NULL. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_open(uint32_t slot, const char* name, sl_memcard_file* out);
/** Opens directory slot file_no: the game's file, or a public file of another game, for reading. SL_MEMCARD_FATAL_ERROR
    for a file_no past 126, SL_MEMCARD_NO_FILE for a free slot, SL_MEMCARD_NO_PERMISSION for another game's file that is
    not public, and the slot errors. out may be NULL. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_open_slot(uint32_t slot, uint32_t file_no, sl_memcard_file* out);
/** Closes a file opened by sl_memcard_open, sl_memcard_open_slot or sl_memcard_create, flushing any buffered writes on
    slow console storage and releasing its temporary read/write cache. Safe to omit on host targets where every write
    commits immediately. SL_MEMCARD_FATAL_ERROR for a NULL file or a file_no past 126, SL_MEMCARD_IO_ERROR if a buffered
    write fails to flush, and the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_close(const sl_memcard_file* file);
/** Releases any clean cached file buffers held for fast console reads (safe to call anytime; no-op on hosts). */
SL_API void sl_memcard_trim_cache(void);

/** Creates a file of `size` bytes, a multiple of SL_CARD_BLOCK_SIZE, its blocks filled with 0xFF as a formatted card's
    are, in the first free directory slot: public, dated now, without icons or a comment, as the card library creates
    one. SL_MEMCARD_NAME_TOO_LONG for a NULL name or one of more than 32 bytes, SL_MEMCARD_FATAL_ERROR for a size of 0
    or off the block size, SL_MEMCARD_EXIST when the game has a file of that name, SL_MEMCARD_NO_ENTRY,
    SL_MEMCARD_INSUFFICIENT_SPACE, and SL_MEMCARD_FATAL_ERROR when the file's memory cannot be allocated: these keep it
    from starting. SL_MEMCARD_IO_ERROR when the store refuses the file, and the slot errors. out may be NULL. Game
    thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_create(uint32_t slot, const char* name, uint32_t size, sl_memcard_file* out,
                                           sl_memcard_callback callback, void* user);
/** Deletes the game's file of that name. SL_MEMCARD_NO_FILE when it has none, also for a NULL name or one longer than
    32 bytes; SL_MEMCARD_IO_ERROR when the store cannot remove the file's save; and the slot errors. Game thread or
    interrupt context. */
SL_API sl_memcard_result sl_memcard_delete(uint32_t slot, const char* name, sl_memcard_callback callback, void* user);
/** Deletes the game's file in directory slot file_no. SL_MEMCARD_FATAL_ERROR for a file_no past 126, SL_MEMCARD_NO_FILE
    for a free slot, SL_MEMCARD_NO_PERMISSION for another game's file, public or not; SL_MEMCARD_IO_ERROR when the store
    cannot remove the file's save; and the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_delete_slot(uint32_t slot, uint32_t file_no, sl_memcard_callback callback,
                                                void* user);
/** Renames the game's file; its time becomes now. SL_MEMCARD_NAME_TOO_LONG for a NULL new_name or one of more than 32
    bytes, SL_MEMCARD_NO_FILE when the game has no file of old_name (or it is NULL or longer than 32 bytes),
    SL_MEMCARD_EXIST when the game has another file of the new name; SL_MEMCARD_IO_ERROR when the store refuses the
    change or a view's host copy cannot be allocated; and the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_rename(uint32_t slot, const char* old_name, const char* new_name,
                                           sl_memcard_callback callback, void* user);

/** Reads `length` bytes at `offset` of an open file; both multiples of SL_MEMCARD_READ_SIZE, else
    SL_MEMCARD_FATAL_ERROR, and within the file, else SL_MEMCARD_LIMIT. The data is in `buffer` when the call returns; a
    length of 0 reads nothing. SL_MEMCARD_FATAL_ERROR also for a NULL file or a NULL buffer with a length, before any
    other check, and for a file_no past 126; SL_MEMCARD_NO_FILE when the directory slot is free;
    SL_MEMCARD_NO_PERMISSION for another game's file that is not public; SL_MEMCARD_IO_ERROR when a view's host copy
    cannot be allocated; and the slot errors of the file's slot. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_read(const sl_memcard_file* file, void* buffer, uint32_t length, uint32_t offset,
                                         sl_memcard_callback callback, void* user);
/** Writes `length` bytes from `buffer` at `offset` of the game's file: both multiples of SL_CARD_BLOCK_SIZE, else
    SL_MEMCARD_FATAL_ERROR, and within the file, else SL_MEMCARD_LIMIT. The file's time becomes now; a length of 0
    changes nothing. SL_MEMCARD_FATAL_ERROR also for a NULL file or a NULL buffer with a length, before any other check,
    for a file_no past 126, and when the copy of the bytes the write replaces cannot be allocated; SL_MEMCARD_NO_FILE
    when the directory slot is free; SL_MEMCARD_NO_PERMISSION for another game's file, public or not;
    SL_MEMCARD_IO_ERROR when the store refuses the change or a view's host copy cannot be allocated; and the slot errors
    of the file's slot. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_write(const sl_memcard_file* file, const void* buffer, uint32_t length,
                                          uint32_t offset, sl_memcard_callback callback, void* user);

/* ---- Directory entries ---- */

/** A file's entry, the game's or a public one, copied to `out` when it is not NULL. The virtual card keeps no block
    table, so first_block is as the file's GCI had it when it came from another card, and 0 for a file created here.
    SL_MEMCARD_FATAL_ERROR for a file_no past 126, SL_MEMCARD_NO_FILE for a free slot, SL_MEMCARD_NO_PERMISSION for
    another game's file that is not public, and the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_get_entry(uint32_t slot, uint32_t file_no, sl_card_dir_entry* out);

/** Sets where the game's file keeps its banner, icons and comment, from those fields of `graphics` (banner_format,
    icon_address, icon_formats, icon_speeds, comment_address); the time becomes now. SL_MEMCARD_FATAL_ERROR for a NULL
    graphics or a file_no past 126, SL_MEMCARD_NO_FILE for a free slot and SL_MEMCARD_NO_PERMISSION for another game's
    file; then SL_MEMCARD_FATAL_ERROR when the icon address is not in the file's first SL_MEMCARD_READ_SIZE bytes or the
    comment's 64 bytes cross a block, SL_CARD_ADDRESS_NONE allowed for either; SL_MEMCARD_IO_ERROR when the store
    refuses the change or a view's host copy cannot be allocated; and the slot errors. Game thread or interrupt
    context. */
SL_API sl_memcard_result sl_memcard_set_graphics(uint32_t slot, uint32_t file_no, const sl_card_dir_entry* graphics,
                                                 sl_memcard_callback callback, void* user);
/** Replaces the game's file's entry but for where its blocks are (first_block and block_count), as the card library's
    raw entry access does: it may change the name and the codes, but not to another file's. The time is the entry's.
    SL_MEMCARD_FATAL_ERROR for a NULL entry, a free one (sl_card_dir_entry_is_free) or a file_no past 126,
    SL_MEMCARD_NO_FILE for a free slot, SL_MEMCARD_NO_PERMISSION for another game's file, SL_MEMCARD_EXIST when the
    entry names another file on the card; SL_MEMCARD_IO_ERROR when the store refuses the change or a view's host copy
    cannot be allocated; and the slot errors. Game thread or interrupt context. */
SL_API sl_memcard_result sl_memcard_set_entry(uint32_t slot, uint32_t file_no, const sl_card_dir_entry* entry,
                                              sl_memcard_callback callback, void* user);
/** Sets the game's file's permissions: SL_CARD_PERM_PUBLIC, NO_COPY and NO_MOVE; the entry's other bits stay as they
    are. SL_MEMCARD_NO_PERMISSION for other bits, checked before the file, and for another game's file;
    SL_MEMCARD_FATAL_ERROR for a file_no past 126, SL_MEMCARD_NO_FILE for a free slot; SL_MEMCARD_IO_ERROR when the
    store refuses the change or a view's host copy cannot be allocated; and the slot errors. Game thread or interrupt
    context. */
SL_API sl_memcard_result sl_memcard_set_permissions(uint32_t slot, uint32_t file_no, uint8_t permissions,
                                                    sl_memcard_callback callback, void* user);

SL_EXTERN_C_END

#endif
