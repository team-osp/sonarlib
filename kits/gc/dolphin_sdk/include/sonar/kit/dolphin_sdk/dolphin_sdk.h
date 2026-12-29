// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   The Dolphin SDK's glue: the GameCube SDK's functions under their own names, with C linkage, for any GameCube port. OS
   stands on kits/dolphin_os, VI and PAD on their kits, CARD on kits/card, DVD on the disc's mount, AR and AI on
   core's memory and audio, and the matrices are C.

   The SDK's names are the SDK's interface, not sonarlib's API: no sonarlib header declares them. A port's game
   code declares them through its decompilation's SDK headers, and checks those headers' layouts against the glue's
   with sonar/kit/dolphin_sdk/layout_check.h. This header is the kit's set-up; with render_mode.h's render modes, the
   only sl_ API it adds.

   The kit is a static library in every build, the shared one too, so its functions carry no SL_API.

   The SDK's own init functions start the kits they stand on: OSInit creates main memory, VIInit starts the video
   kit, PADInit the pad kit and CARDInit the card kit. sl_dolphin_sdk_shutdown stops what they started. A port sets
   the pad kit up through the desc, not with its own sl_pad_init, which PADInit's would replace, and gives CARDInit
   the save store of its cards through the desc too (card_store), when the player's default one is not the run's:
   a test's, or a replay's, which must never touch the player's saves. */
#ifndef SONAR_KIT_DOLPHIN_SDK_DOLPHIN_SDK_H
#define SONAR_KIT_DOLPHIN_SDK_DOLPHIN_SDK_H

#include <sonar/kit/card/card.h>
#include <sonar/save.h>
#include <sonar/sonar.h>

SL_EXTERN_C_BEGIN

/** The Dolphin SDK kit's set-up: the console's memory sizes, the disc, the TV format and the pad view the SDK's init
    functions use. */
typedef struct sl_dolphin_sdk_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_dolphin_sdk_desc); /**< in C: SL_SIZE(sl_dolphin_sdk_desc) */
    uint32_t main_memory_size;                              /**< 0: the console's 24 MB */
    uint32_t aram_size;                                     /**< 0: the console's 16 MB */
    const char* disc;      /**< the disc's mount, a package or a directory, such as "game:"; NULL: "game:" */
    uint32_t tv_format;    /**< the SDK's VI_NTSC to VI_EURGB60 (SL_VI_TV_*) */
    int32_t pad_tick_view; /**< PADInit's pad kit: nonzero reads SL_INPUT_VIEW_TICK, 0 SL_INPUT_VIEW_RETRACE */
    /** The save store CARDInit's card kit keeps the cards in, which stays the port's to close, after
        sl_dolphin_sdk_shutdown. Id 0: CARDInit opens the default store, user:saves, or one in memory when that cannot
        be opened, and the shutdown closes it. */
    sl_save_store card_store;
    /** ARAM storage mode: 0 selects flat host memory on desktop and tiered ARAM (hardware auxiliary RAM + VFS file
        windows + lazy 16 KiB pages) on memory-constrained consoles; >0 forces tiered ARAM on any host; <0 forces flat
        host memory. */
    int32_t aram_tiered;
    /** Optional memory card file views passed to sl_memcard_init by CARDInit so card files keep console big-endian
        bytes in the save store and exports while the game reads and writes host layout. NULL when card_view_count is 0.
     */
    const sl_memcard_view* card_views;
    uint32_t card_view_count; /**< entries in card_views */
} sl_dolphin_sdk_desc;

/** A DSP microcode a kit runs on the host for the middleware that drove it. The glue's DSP library hands it the tasks
    the game adds and the mail the game sends, and polls it for mail back. Every callback runs on the thread of the SDK
    call that caused it. */
typedef struct sl_dolphin_sdk_dsp {
    uint32_t struct_size SL_SIZE_INIT(sl_dolphin_sdk_dsp); /**< in C: SL_SIZE(sl_dolphin_sdk_dsp) */
    void* user;                                            /**< passed to each callback as its first argument */
    /** DSPAddTask: the task's microcode, as its iram_mmem_addr and iram_length, and its DRAM init. NULL: the task
        is not handed on. */
    void (*add_task)(void* user, const void* iram, uint32_t iram_length, const void* dram, uint32_t dram_length);
    /** DSPSendMailToDSP: one mail from the CPU. NULL: the mail is dropped. */
    void (*mail_to_dsp)(void* user, uint32_t mail);
    /** DSPCheckMailFromDSP and DSPReadMailFromDSP: nonzero with a mail the DSP sent, which *mail then holds. NULL:
        the DSP sends no mail. */
    int (*mail_from_dsp)(void* user, uint32_t* mail);
} sl_dolphin_sdk_dsp;

/** A GameCube ASCII keyboard attached to an SI channel (0 to 3). When attached to a channel with no controller,
    SIProbe and SIGetTypeAsync report 0x08200000 | (layout << 16), SITransfer answers command 0xFF with the device
    identification bytes, SIGetStatus returns 0, SIGetResponse builds the hardware's 8-byte checksummed response from
    up to three GameCube scan codes read_keys returns, and SIRegisterPollingHandler callbacks fire on each retrace
    while polling is enabled. */
typedef struct sl_dolphin_sdk_keyboard {
    uint32_t struct_size SL_SIZE_INIT(sl_dolphin_sdk_keyboard); /**< in C: SL_SIZE(sl_dolphin_sdk_keyboard) */
    void* user;                                                 /**< passed to read_keys */
    uint8_t layout;                                             /**< 1 US, 2 JP; 0 defaults to 1 (US) */
    uint8_t reserved[3];                                        /**< 0 */
    /** Reads up to three currently held GC keyboard scan codes into keys[0..2] (0 for unused slots). Returns nonzero
        while the keyboard is connected, 0 to report no device. Called in interrupt context or on the game thread. */
    int (*read_keys)(void* user, uint8_t keys[3]);
} sl_dolphin_sdk_keyboard;

/** Keeps the desc for the SDK's init functions; NULL takes every default, and so does a zero or NULL field. Call it
    once before the game's OSInit; without it the init functions use the defaults. The disc string is kept by
    pointer and copied by DVDInit, so it must stay valid until then. SL_ERROR_ALREADY_INITIALIZED when called twice
    without a shutdown, SL_ERROR_INVALID_ARGUMENT for a size the console could not have (main memory under 24 MB or
    past 64 MB, ARAM past 16 MB) or a TV format past SL_VI_TV_EURGB60. Main thread, before the game's first SDK
    call. */
sl_result sl_dolphin_sdk_init(const sl_dolphin_sdk_desc* desc);
/** Stops the kits the SDK's init functions started and forgets every SDK object the glue holds, the desc and the
    DSP microcode too. Main thread, once game code no longer calls the SDK; with os, attached as a game thread where
    CARDInit started the card kit, since sl_memcard_shutdown is a game thread call. */
void sl_dolphin_sdk_shutdown(void);
/** The microcode the DSP library runs; NULL takes it away, and the DSP then takes no task and sends no mail. The
    table is copied; user and the functions must stay valid until the microcode is replaced or the kit shuts down.
    Returns SL_OK. Main thread, while game code is not calling the DSP library. */
sl_result sl_dolphin_sdk_set_dsp(const sl_dolphin_sdk_dsp* microcode);
/** ARAM's host memory, which AR's and ARQ's addresses index from 0: *data its first byte and *size its bytes, the
    desc's aram_size. Allocated here when ARInit has not run yet, so a kit for audio middleware, such as kits/musyx,
    can play from the same memory the game's ARAlloc and ARQ requests use, as on the console. It stays valid until
    sl_dolphin_sdk_shutdown. Returns SL_OK, SL_ERROR_INVALID_ARGUMENT when data or size is NULL, or
    SL_ERROR_OUT_OF_MEMORY, with *data NULL and *size 0, when the host had no memory for it. Any thread the game calls
    the SDK from, after sl_dolphin_sdk_init, if the port calls it. */
sl_result sl_dolphin_sdk_get_aram(void** data, uint32_t* size);
/** Reads `size` bytes from ARAM offset `ar_addr` into `dst`. Works identically on flat host ARAM and on tiered
    console ARAM (AICA SPU RAM, VFS-backed read-only windows, and demand-paged main RAM). */
void sl_dolphin_sdk_aram_read(uint32_t ar_addr, void* dst, uint32_t size);
/** Writes `size` bytes from `src` to ARAM offset `ar_addr`. */
void sl_dolphin_sdk_aram_write(uint32_t ar_addr, const void* src, uint32_t size);
/** Zeroes `size` bytes of ARAM starting at `ar_addr`. */
void sl_dolphin_sdk_aram_zero(uint32_t ar_addr, uint32_t size);
/** Maps a read-only slice `[file_offset, file_offset + size)` of VFS file `vfs_path` onto ARAM `[ar_addr, ar_addr +
    size)` so reads stream on demand without consuming main RAM. On flat host ARAM, loads the slice directly. */
sl_result sl_dolphin_sdk_aram_map_file(uint32_t ar_addr, uint32_t size, const char* vfs_path, uint64_t file_offset);
/** Unmaps any VFS file window overlapping `[ar_addr, ar_addr + size)` and releases any demand-paged backing. */
void sl_dolphin_sdk_aram_unmap_range(uint32_t ar_addr, uint32_t size);
/** Size in bytes of the low ARAM region backed by dedicated hardware sound RAM (e.g. Dreamcast AICA SPU RAM), or 0. */
uint32_t sl_dolphin_sdk_aram_spu_size(void);
/** The type EXIGetType gives for device dev, 0 to 2, on channel chan, 0 to 2, for a device a kit stands in for, such
    as the broadband adapter kits/avetcp's network replaces: with a type, EXIGetType on that device succeeds and gives
    *type; with NULL, it finds no device there again, as by default. Transfers still fail, since no device answers
    them. A port with kits/avetcp running sets channel 0, device 2 to 0x04020200, the broadband adapter; one without
    the network can set 0xFFFFFFFF, the type a game reads as no adapter. Kept until replaced or sl_dolphin_sdk_shutdown.
    Returns SL_OK, or SL_ERROR_INVALID_ARGUMENT for a channel or device past 2. Main thread, before the game's first
    EXIGetType, or a game thread. */
sl_result sl_dolphin_sdk_set_exi_type(int32_t chan, uint32_t dev, const uint32_t* type);
/** Attaches a GameCube ASCII keyboard to SI channel chan (0 to 3), or removes it when keyboard is NULL. The table is
    copied; user and read_keys must stay valid until replaced or sl_dolphin_sdk_shutdown. Returns SL_OK, or
    SL_ERROR_INVALID_ARGUMENT for a channel past 3, an unsized struct, or a NULL read_keys callback. Main thread before
    the game starts, or a game thread. */
sl_result sl_dolphin_sdk_set_keyboard(int32_t chan, const sl_dolphin_sdk_keyboard* keyboard);
/** The start of another program of the disc at path, such as a game's launcher or browser, which the game's own code
    made by reading the program's image and jumping into it. A port is the one program it was built from and runs no
    image of the disc, so this logs a warning that names the program and boots the disc again, as the console did when
    that program ended: OSResetSystem's restart, which runs the reset functions and launches the port again at the
    game's start. It never returns. A port calls it from the seam that stands in for the game's code that started the
    program. Game thread, after the game's OSInit. */
void sl_dolphin_sdk_start_program(const char* path);
/** Nonzero when ptr is an active allocation returned by OSAllocFromHeap (whether backed by the static arena or by the
    host unified heap on memory-constrained console targets). */
int sl_dolphin_sdk_owns_alloc(const void* ptr);
/** Registers an optional memory-pressure reclaim callback invoked by OSAllocFromHeap on memory-constrained consoles
    before failing an allocation. The callback returns nonzero when it freed memory and the allocation should be
    retried. Passing NULL clears the callback (also cleared by sl_dolphin_sdk_shutdown). */
void sl_dolphin_sdk_set_oom_reclaim(int (*fn)(void* user), void* user);

SL_EXTERN_C_END

#endif
