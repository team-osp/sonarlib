// SPDX-License-Identifier: GPL-3.0-or-later
/* The SDK library card, under its own names, on kits/card's virtual memory card: two slots whose cards keep each file
   in the save store, with the SDK's results, values included.

   CARDInit starts the kit for the disc's game, its game and maker codes from DVDGetCurrentDiskID, in the console's
   font encoding, on the save store at user:saves, or on a store in memory when that cannot be opened. When the port
   started the kit itself, with its store and views, CARDInit uses it as it is and the glue's shutdown leaves it
   running. A call ending in Async returns once it has started and calls back with (chan, result) in interrupt
   context; until then CARDGetResultCode gives BUSY. The other calls return their result. The SDK's callbacks ride in
   the kit's user pointer, the mount's and the detach's in the slot's state, which also records whether the card is
   mounted.

   The serial number is the XOR of the four big-endian words of the card's serial, which the kit keeps in the card's
   header. The unique code, which the SDK took from the console's record of the card's flash ID, is the FNV-1a hash
   of the card's name, the part of the kit's serial that stands for the flash ID. The disk ID a slot is set to is
   kept per slot and handed back, and its game and maker codes become the slot's owner in the kit
   (sl_memcard_set_owner): the files its calls find by name, create and change, as the SDK's diskID was. */
#include "internal.h"

#include <sonar/log.h>
#include <sonar/kit/card/card.h>
#include <sonar/kit/card/store.h>
#include <sonar/kit/dolphin_os/dolphin_os.h>
#include <sonar/save.h>
#include <sonar/os.h>

#include <stdint.h>
#include <string.h>

/* void (*CARDCallback)(s32 chan, s32 result); */
typedef void (*card_callback)(int32_t chan, int32_t result);

/* void CARDInit(void); */
void CARDInit(void);
/* s32 CARDGetResultCode(s32 chan); */
int32_t CARDGetResultCode(int32_t chan);
/* BOOL CARDProbe(s32 chan); */
int CARDProbe(int32_t chan);
/* s32 CARDProbeEx(s32 chan, s32* memSize, s32* sectorSize); */
int32_t CARDProbeEx(int32_t chan, int32_t* mem_size, int32_t* sector_size);
/* s32 CARDMountAsync(s32 chan, void* workArea, CARDCallback detachCallback, CARDCallback attachCallback); */
int32_t CARDMountAsync(int32_t chan, void* work_area, card_callback detach_callback, card_callback attach_callback);
/* s32 CARDUnmount(s32 chan); */
int32_t CARDUnmount(int32_t chan);
/* s32 CARDMount(s32 chan, void* workArea, CARDCallback detachCallback); */
int32_t CARDMount(int32_t chan, void* work_area, card_callback detach_callback);
/* s32 CARDCheck(s32 chan); */
int32_t CARDCheck(int32_t chan);
/* s32 CARDCheckAsync(s32 chan, CARDCallback callback); */
int32_t CARDCheckAsync(int32_t chan, card_callback callback);
/* s32 CARDFormat(s32 chan); */
int32_t CARDFormat(int32_t chan);
/* s32 CARDFormatAsync(s32 chan, CARDCallback callback); */
int32_t CARDFormatAsync(int32_t chan, card_callback callback);
/* s32 CARDFreeBlocks(s32 chan, s32* byteNotUsed, s32* filesNotUsed); */
int32_t CARDFreeBlocks(int32_t chan, int32_t* byte_not_used, int32_t* files_not_used);
/* s32 CARDGetSectorSize(s32 chan, u32* size); */
int32_t CARDGetSectorSize(int32_t chan, uint32_t* size);
/* s32 CARDGetSerialNo(s32 chan, u64* serialNo); */
int32_t CARDGetSerialNo(int32_t chan, uint64_t* serial_no);
/* s32 CARDGetUniqueCode(s32 chan, u64* uniqueCode); */
int32_t CARDGetUniqueCode(int32_t chan, uint64_t* unique_code);
/* s32 CARDSetDiskID(s32 chan, const DVDDiskID* diskID); */
int32_t CARDSetDiskID(int32_t chan, const sl_dolphin_sdk_dvd_disk_id* disk_id);
/* const DVDDiskID* CARDGetDiskID(s32 chan); */
const sl_dolphin_sdk_dvd_disk_id* CARDGetDiskID(int32_t chan);
/* s32 CARDOpen(s32 chan, const char* fileName, CARDFileInfo* fileInfo); */
int32_t CARDOpen(int32_t chan, const char* file_name, sl_dolphin_sdk_card_file_info* file_info);
/* s32 CARDClose(CARDFileInfo* fileInfo); */
int32_t CARDClose(sl_dolphin_sdk_card_file_info* file_info);
/* s32 CARDCreate(s32 chan, const char* fileName, u32 size, CARDFileInfo* fileInfo); */
int32_t CARDCreate(int32_t chan, const char* file_name, uint32_t size, sl_dolphin_sdk_card_file_info* file_info);
/* s32 CARDCreateAsync(s32 chan, const char* fileName, u32 size, CARDFileInfo* fileInfo, CARDCallback callback); */
int32_t CARDCreateAsync(int32_t chan, const char* file_name, uint32_t size, sl_dolphin_sdk_card_file_info* file_info,
                        card_callback callback);
/* s32 CARDDelete(s32 chan, const char* fileName); */
int32_t CARDDelete(int32_t chan, const char* file_name);
/* s32 CARDDeleteAsync(s32 chan, const char* fileName, CARDCallback callback); */
int32_t CARDDeleteAsync(int32_t chan, const char* file_name, card_callback callback);
/* s32 CARDRead(CARDFileInfo* fileInfo, void* buf, s32 length, s32 offset); */
int32_t CARDRead(sl_dolphin_sdk_card_file_info* file_info, void* buf, int32_t length, int32_t offset);
/* s32 CARDReadAsync(CARDFileInfo* fileInfo, void* buf, s32 length, s32 offset, CARDCallback callback); */
int32_t CARDReadAsync(sl_dolphin_sdk_card_file_info* file_info, void* buf, int32_t length, int32_t offset,
                      card_callback callback);
/* s32 CARDWrite(CARDFileInfo* fileInfo, const void* buf, s32 length, s32 offset); */
int32_t CARDWrite(sl_dolphin_sdk_card_file_info* file_info, const void* buf, int32_t length, int32_t offset);
/* s32 CARDWriteAsync(CARDFileInfo* fileInfo, const void* buf, s32 length, s32 offset, CARDCallback callback); */
int32_t CARDWriteAsync(sl_dolphin_sdk_card_file_info* file_info, const void* buf, int32_t length, int32_t offset,
                       card_callback callback);
/* s32 CARDRenameAsync(s32 chan, const char* oldName, const char* newName, CARDCallback callback); */
int32_t CARDRenameAsync(int32_t chan, const char* old_name, const char* new_name, card_callback callback);
/* s32 CARDGetStatus(s32 chan, s32 fileNo, CARDStat* stat); */
int32_t CARDGetStatus(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat);
/* s32 CARDSetStatus(s32 chan, s32 fileNo, CARDStat* stat); */
int32_t CARDSetStatus(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat);
/* s32 CARDSetStatusAsync(s32 chan, s32 fileNo, CARDStat* stat, CARDCallback callback); */
int32_t CARDSetStatusAsync(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat, card_callback callback);
/* s32 CARDSetAttributes(s32 chan, s32 fileNo, u8 attr); */
int32_t CARDSetAttributes(int32_t chan, int32_t file_no, uint8_t attr);
/* s32 CARDSetAttributesAsync(s32 chan, s32 fileNo, u8 attr, CARDCallback callback); */
int32_t CARDSetAttributesAsync(int32_t chan, int32_t file_no, uint8_t attr, card_callback callback);

/* DVDDiskID* DVDGetCurrentDiskID(void), dvd.c's. */
sl_dolphin_sdk_dvd_disk_id* DVDGetCurrentDiskID(void);

#define CHANNELS 2
#define RESULT_READY 0
#define RESULT_BUSY (-1)
#define RESULT_NOCARD (-3)
#define RESULT_BROKEN (-6)
#define RESULT_ENCODING (-13)
#define RESULT_FATAL (-128)
/* CARD_STAT_SPEED_MASK and CARD_STAT_SPEED_FAST: the first icon's speed. */
#define SPEED_MASK 3u
#define SPEED_FAST 3u

typedef struct channel {
    const sl_dolphin_sdk_dvd_disk_id* disk_id;
    card_callback attach;
    card_callback detach;
    int mounted;
    char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1]; /* the card mounted */
} channel;

static int initialized;
static int own_kit;   /* the glue started the kit */
static int own_store; /* the glue opened the store */
static sl_save_store store;
static uint8_t game_code[4];
static uint8_t maker_code[2];
static channel channels[CHANNELS];
static int warned_init;

static int bad(int32_t chan) { return !initialized || chan < 0 || chan >= CHANNELS; }

static void* as_user(card_callback callback) { return (void*)(uintptr_t)callback; }

static void forward(void* user, uint32_t slot, sl_memcard_result result) {
    const card_callback callback = (card_callback)(uintptr_t)user;
    if (callback != NULL)
        callback((int32_t)slot, result);
}

static void mounted(void* user, uint32_t slot, sl_memcard_result result) {
    channel* const c = &channels[slot];
    (void)user;
    c->mounted = result == RESULT_READY || result == RESULT_BROKEN || result == RESULT_ENCODING;
    if (c->attach != NULL)
        c->attach((int32_t)slot, result);
}

static void detached(void* user, uint32_t slot, sl_memcard_result result) {
    channel* const c = &channels[slot];
    (void)user;
    c->mounted = 0;
    if (c->detach != NULL)
        c->detach((int32_t)slot, result);
}

/* __CARDGetControlBlock's checks: the channel, the card mounted, and the slot not busy. */
static int32_t control(int32_t chan) {
    int32_t result;
    if (bad(chan))
        return RESULT_FATAL;
    result = sl_memcard_get_result((uint32_t)chan);
    if (result == RESULT_BUSY)
        return RESULT_BUSY;
    if (!channels[chan].mounted)
        return RESULT_NOCARD;
    return RESULT_READY;
}

static uint64_t name_hash(const char* name) {
    uint64_t hash = 0xcbf29ce484222325u;
    for (; *name != '\0'; name++)
        hash = (hash ^ (uint8_t)*name) * 0x100000001b3u;
    return hash;
}

void CARDInit(void) {
    const sl_dolphin_sdk_dvd_disk_id* const id = DVDGetCurrentDiskID();
    sl_memcard_desc desc = {SL_SIZE(sl_memcard_desc)};
    sl_result result;
    int chan;
    if (initialized)
        return;
    memcpy(game_code, id->game_name, sizeof game_code);
    memcpy(maker_code, id->company, sizeof maker_code);
    memcpy(desc.game_code, game_code, sizeof desc.game_code);
    memcpy(desc.maker_code, maker_code, sizeof desc.maker_code);
    desc.encoding = sl_dolphin_os_font_encode();
    store = sl_dsdk_desc()->card_store;
    own_store = 0;
    if (store.id != 0) {
        SL_INFO("card", "CARDInit: cards in the port's save store");
    } else {
        sl_save_store_desc store_desc = {SL_SIZE(sl_save_store_desc)};
        if (sl_save_store_open(&store_desc, &store) == SL_OK) {
            SL_INFO("card", "CARDInit: cards in the save store at user:saves");
        } else {
            store_desc.flags = SL_SAVE_STORE_MEMORY | SL_SAVE_STORE_NO_BACKUPS;
            if (sl_save_store_open(&store_desc, &store) != SL_OK)
                store.id = 0;
            SL_WARN("card", "CARDInit: user:saves cannot hold cards; they are kept in memory only");
        }
        own_store = store.id != 0;
    }
    desc.store = store;
    desc.views = sl_dsdk_desc()->card_views;
    desc.view_count = sl_dsdk_desc()->card_view_count;
    result = sl_memcard_init(&desc);
    if (result == SL_ERROR_ALREADY_INITIALIZED) {
        SL_INFO("card", "CARDInit: the port started the card kit; the glue uses it as it is");
        if (own_store)
            sl_save_store_close(store);
        store.id = 0;
        own_store = 0;
        own_kit = 0;
    } else if (result != SL_OK) {
        if (!warned_init) {
            SL_ERROR("card", "CARDInit: the card kit did not start: %s", sl_result_string(result));
            warned_init = 1;
        }
        if (own_store)
            sl_save_store_close(store);
        store.id = 0;
        own_store = 0;
        return;
    } else {
        own_kit = 1;
    }
    initialized = 1;
    for (chan = 0; chan < CHANNELS; chan++) {
        memset(&channels[chan], 0, sizeof channels[chan]);
        channels[chan].disk_id = id;
    }
}

int32_t CARDGetResultCode(int32_t chan) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_get_result((uint32_t)chan);
}

int32_t CARDProbeEx(int32_t chan, int32_t* mem_size, int32_t* sector_size) {
    uint32_t mbits = 0;
    uint32_t sector = 0;
    int32_t result;
    if (bad(chan))
        return RESULT_FATAL;
    result = sl_memcard_probe((uint32_t)chan, &mbits, &sector);
    if (result == RESULT_READY) {
        if (mem_size != NULL)
            *mem_size = (int32_t)mbits;
        if (sector_size != NULL)
            *sector_size = (int32_t)sector;
    }
    return result;
}

int CARDProbe(int32_t chan) { return !bad(chan) && sl_memcard_probe((uint32_t)chan, NULL, NULL) == RESULT_READY; }

/* The work area is the SDK's own; the kit needs none. */
int32_t CARDMountAsync(int32_t chan, void* work_area, card_callback detach_callback, card_callback attach_callback) {
    channel* c;
    int32_t result;
    (void)work_area;
    if (bad(chan))
        return RESULT_FATAL;
    c = &channels[chan];
    result = sl_memcard_get_result((uint32_t)chan);
    if (result == RESULT_BUSY)
        return RESULT_BUSY;
    c->attach = attach_callback;
    c->detach = detach_callback;
    if (sl_memcard_get_card((uint32_t)chan, c->name, sizeof c->name) != RESULT_READY)
        c->name[0] = '\0';
    return sl_memcard_mount((uint32_t)chan, detached, NULL, mounted, NULL);
}

int32_t CARDMount(int32_t chan, void* work_area, card_callback detach_callback) {
    channel* c;
    int32_t result;
    (void)work_area;
    if (bad(chan))
        return RESULT_FATAL;
    c = &channels[chan];
    result = sl_memcard_get_result((uint32_t)chan);
    if (result == RESULT_BUSY)
        return RESULT_BUSY;
    c->attach = NULL;
    c->detach = detach_callback;
    if (sl_memcard_get_card((uint32_t)chan, c->name, sizeof c->name) != RESULT_READY)
        c->name[0] = '\0';
    result = sl_memcard_mount((uint32_t)chan, detached, NULL, NULL, NULL);
    if (result == RESULT_READY || result == RESULT_BROKEN || result == RESULT_ENCODING)
        c->mounted = 1;
    return result;
}

int32_t CARDUnmount(int32_t chan) {
    int32_t result;
    if (bad(chan))
        return RESULT_FATAL;
    result = sl_memcard_unmount((uint32_t)chan);
    if (result != RESULT_BUSY)
        channels[chan].mounted = 0;
    return result;
}

int32_t CARDCheckAsync(int32_t chan, card_callback callback) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_check((uint32_t)chan, forward, as_user(callback));
}

int32_t CARDCheck(int32_t chan) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_check((uint32_t)chan, NULL, NULL);
}

int32_t CARDFormatAsync(int32_t chan, card_callback callback) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_format((uint32_t)chan, forward, as_user(callback));
}

int32_t CARDFormat(int32_t chan) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_format((uint32_t)chan, NULL, NULL);
}

int32_t CARDFreeBlocks(int32_t chan, int32_t* byte_not_used, int32_t* files_not_used) {
    uint32_t bytes = 0;
    uint32_t files = 0;
    int32_t result;
    if (bad(chan))
        return RESULT_FATAL;
    result = sl_memcard_free_space((uint32_t)chan, &bytes, &files);
    if (result == RESULT_READY) {
        if (byte_not_used != NULL)
            *byte_not_used = (int32_t)bytes;
        if (files_not_used != NULL)
            *files_not_used = (int32_t)files;
    }
    return result;
}

int32_t CARDGetSectorSize(int32_t chan, uint32_t* size) {
    uint32_t sector = 0;
    int32_t result = control(chan);
    if (result != RESULT_READY)
        return result;
    result = sl_memcard_probe((uint32_t)chan, NULL, &sector);
    if (result == RESULT_READY && size != NULL)
        *size = sector;
    return result;
}

static uint64_t load_be64(const uint8_t* bytes) {
    uint64_t value = 0;
    int i;
    for (i = 0; i < 8; i++)
        value = value << 8 | bytes[i];
    return value;
}

int32_t CARDGetSerialNo(int32_t chan, uint64_t* serial_no) {
    uint8_t serial[32];
    uint64_t code = 0;
    int i;
    int32_t result = control(chan);
    if (result != RESULT_READY)
        return result;
    result = sl_memcard_get_serial((uint32_t)chan, serial);
    if (result != RESULT_READY)
        return result;
    for (i = 0; i < 4; i++)
        code ^= load_be64(serial + 8 * i);
    if (serial_no != NULL)
        *serial_no = code;
    return RESULT_READY;
}

int32_t CARDGetUniqueCode(int32_t chan, uint64_t* unique_code) {
    const int32_t result = control(chan);
    if (result != RESULT_READY)
        return result;
    if (unique_code != NULL)
        *unique_code = name_hash(channels[chan].name);
    return RESULT_READY;
}

/* NULL is the disc's own ID, as the SDK's was the one at address 0. */
int32_t CARDSetDiskID(int32_t chan, const sl_dolphin_sdk_dvd_disk_id* disk_id) {
    const sl_dolphin_sdk_dvd_disk_id* id;
    int32_t result;
    if (bad(chan))
        return RESULT_FATAL;
    id = disk_id != NULL ? disk_id : DVDGetCurrentDiskID();
    result = sl_memcard_set_owner((uint32_t)chan, (const uint8_t*)id->game_name, (const uint8_t*)id->company);
    if (result == RESULT_READY)
        channels[chan].disk_id = id;
    return result;
}

const sl_dolphin_sdk_dvd_disk_id* CARDGetDiskID(int32_t chan) {
    if (bad(chan))
        return NULL;
    return channels[chan].disk_id;
}

/* ---- Files ---- */

/* An open file as the SDK keeps it: its slot, at offset 0 and the first block its entry names. */
static int32_t opened(int32_t result, const sl_memcard_file* file, sl_dolphin_sdk_card_file_info* file_info) {
    sl_card_dir_entry entry;
    if (result != RESULT_READY || file_info == NULL)
        return result;
    file_info->chan = (int32_t)file->slot;
    file_info->file_no = (int32_t)file->file_no;
    file_info->offset = 0;
    file_info->i_block =
        sl_memcard_get_entry(file->slot, file->file_no, &entry) == RESULT_READY ? entry.first_block : 0;
    return result;
}

static int bad_file(const sl_dolphin_sdk_card_file_info* file_info) {
    return file_info == NULL || bad(file_info->chan) || file_info->file_no < 0;
}

static sl_memcard_file kit_file(const sl_dolphin_sdk_card_file_info* file_info) {
    sl_memcard_file file;
    file.slot = (uint32_t)file_info->chan;
    file.file_no = (uint32_t)file_info->file_no;
    file.length = 0;
    return file;
}

int32_t CARDOpen(int32_t chan, const char* file_name, sl_dolphin_sdk_card_file_info* file_info) {
    sl_memcard_file file;
    if (bad(chan))
        return RESULT_FATAL;
    if (file_info != NULL)
        file_info->chan = -1;
    return opened(sl_memcard_open((uint32_t)chan, file_name, &file), &file, file_info);
}

/* Marks the file closed, as the SDK does, while its card is mounted, flushing any buffered console writes. */
int32_t CARDClose(sl_dolphin_sdk_card_file_info* file_info) {
    int32_t result;
    if (file_info == NULL)
        return RESULT_FATAL;
    result = control(file_info->chan);
    if (result != RESULT_READY)
        return result;
    if (file_info->file_no >= 0) {
        const sl_memcard_file file = kit_file(file_info);
        result = sl_memcard_close(&file);
    }
    file_info->chan = -1;
    return result;
}

int32_t CARDCreateAsync(int32_t chan, const char* file_name, uint32_t size, sl_dolphin_sdk_card_file_info* file_info,
                        card_callback callback) {
    sl_memcard_file file;
    if (bad(chan))
        return RESULT_FATAL;
    return opened(sl_memcard_create((uint32_t)chan, file_name, size, &file, forward, as_user(callback)), &file,
                  file_info);
}

int32_t CARDCreate(int32_t chan, const char* file_name, uint32_t size, sl_dolphin_sdk_card_file_info* file_info) {
    sl_memcard_file file;
    if (bad(chan))
        return RESULT_FATAL;
    return opened(sl_memcard_create((uint32_t)chan, file_name, size, &file, NULL, NULL), &file, file_info);
}

int32_t CARDDeleteAsync(int32_t chan, const char* file_name, card_callback callback) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_delete((uint32_t)chan, file_name, forward, as_user(callback));
}

int32_t CARDDelete(int32_t chan, const char* file_name) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_delete((uint32_t)chan, file_name, NULL, NULL);
}

int32_t CARDRenameAsync(int32_t chan, const char* old_name, const char* new_name, card_callback callback) {
    if (bad(chan))
        return RESULT_FATAL;
    return sl_memcard_rename((uint32_t)chan, old_name, new_name, forward, as_user(callback));
}

int32_t CARDRead(sl_dolphin_sdk_card_file_info* file_info, void* buf, int32_t length, int32_t offset) {
    sl_memcard_file file;
    if (bad_file(file_info))
        return RESULT_FATAL;
    file = kit_file(file_info);
    return sl_memcard_read(&file, buf, (uint32_t)length, (uint32_t)offset, NULL, NULL);
}

int32_t CARDReadAsync(sl_dolphin_sdk_card_file_info* file_info, void* buf, int32_t length, int32_t offset,
                      card_callback callback) {
    sl_memcard_file file;
    if (bad_file(file_info))
        return RESULT_FATAL;
    file = kit_file(file_info);
    return sl_memcard_read(&file, buf, (uint32_t)length, (uint32_t)offset, forward, as_user(callback));
}

int32_t CARDWrite(sl_dolphin_sdk_card_file_info* file_info, const void* buf, int32_t length, int32_t offset) {
    sl_memcard_file file;
    if (bad_file(file_info))
        return RESULT_FATAL;
    file = kit_file(file_info);
    return sl_memcard_write(&file, buf, (uint32_t)length, (uint32_t)offset, NULL, NULL);
}

int32_t CARDWriteAsync(sl_dolphin_sdk_card_file_info* file_info, const void* buf, int32_t length, int32_t offset,
                       card_callback callback) {
    sl_memcard_file file;
    if (bad_file(file_info))
        return RESULT_FATAL;
    file = kit_file(file_info);
    return sl_memcard_write(&file, buf, (uint32_t)length, (uint32_t)offset, forward, as_user(callback));
}

/* ---- Directory entries ---- */

/* UpdateIconOffsets: where the file keeps its banner, icons and data, from the entry's formats; without an icon
   address, at the file's start with no formats. */
static void icon_offsets(const sl_card_dir_entry* entry, sl_dolphin_sdk_card_stat* stat) {
    sl_card_graphics graphics;
    unsigned i;
    if (entry->icon_address == SL_CARD_ADDRESS_NONE) {
        stat->banner_format = 0;
        stat->icon_format = 0;
        stat->icon_speed = 0;
    }
    sl_card_graphics_layout(entry, &graphics);
    stat->offset_banner = graphics.banner;
    stat->offset_banner_tlut = graphics.banner_palette;
    for (i = 0; i < SL_CARD_ICON_MAX; i++)
        stat->offset_icon[i] = graphics.icons[i];
    stat->offset_icon_tlut = graphics.icon_palette;
    stat->offset_data = graphics.data;
}

int32_t CARDGetStatus(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat) {
    sl_card_dir_entry entry;
    int32_t result;
    if (bad(chan) || file_no < 0 || stat == NULL)
        return RESULT_FATAL;
    result = sl_memcard_get_entry((uint32_t)chan, (uint32_t)file_no, &entry);
    if (result != RESULT_READY)
        return result;
    memcpy(stat->game_name, entry.game_code, sizeof stat->game_name);
    memcpy(stat->company, entry.maker_code, sizeof stat->company);
    stat->length = (uint32_t)entry.block_count * SL_CARD_BLOCK_SIZE;
    memcpy(stat->file_name, entry.file_name, SL_CARD_NAME_MAX_LEN);
    stat->time = entry.time;
    stat->banner_format = entry.banner_format;
    stat->icon_addr = entry.icon_address;
    stat->icon_format = entry.icon_formats;
    stat->icon_speed = entry.icon_speeds;
    stat->comment_addr = entry.comment_address;
    icon_offsets(&entry, stat);
    return result;
}

static sl_card_dir_entry graphics_of(const sl_dolphin_sdk_card_stat* stat) {
    sl_card_dir_entry graphics;
    memset(&graphics, 0, sizeof graphics);
    graphics.banner_format = stat->banner_format;
    graphics.icon_address = stat->icon_addr;
    graphics.icon_formats = stat->icon_format;
    graphics.icon_speeds = stat->icon_speed;
    graphics.comment_address = stat->comment_addr;
    /* A file without icons animates at the fast speed, as the SDK sets it. */
    if (graphics.icon_address == SL_CARD_ADDRESS_NONE)
        graphics.icon_speeds = (uint16_t)((graphics.icon_speeds & ~SPEED_MASK) | SPEED_FAST);
    return graphics;
}

int32_t CARDSetStatusAsync(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat, card_callback callback) {
    sl_card_dir_entry graphics;
    int32_t result;
    if (bad(chan) || file_no < 0 || stat == NULL)
        return RESULT_FATAL;
    graphics = graphics_of(stat);
    result = sl_memcard_set_graphics((uint32_t)chan, (uint32_t)file_no, &graphics, forward, as_user(callback));
    if (result == RESULT_READY)
        icon_offsets(&graphics, stat);
    return result;
}

int32_t CARDSetStatus(int32_t chan, int32_t file_no, sl_dolphin_sdk_card_stat* stat) {
    sl_card_dir_entry graphics;
    int32_t result;
    if (bad(chan) || file_no < 0 || stat == NULL)
        return RESULT_FATAL;
    graphics = graphics_of(stat);
    result = sl_memcard_set_graphics((uint32_t)chan, (uint32_t)file_no, &graphics, NULL, NULL);
    if (result == RESULT_READY)
        icon_offsets(&graphics, stat);
    return result;
}

int32_t CARDSetAttributesAsync(int32_t chan, int32_t file_no, uint8_t attr, card_callback callback) {
    if (bad(chan) || file_no < 0)
        return RESULT_FATAL;
    return sl_memcard_set_permissions((uint32_t)chan, (uint32_t)file_no, attr, forward, as_user(callback));
}

int32_t CARDSetAttributes(int32_t chan, int32_t file_no, uint8_t attr) {
    if (bad(chan) || file_no < 0)
        return RESULT_FATAL;
    return sl_memcard_set_permissions((uint32_t)chan, (uint32_t)file_no, attr, NULL, NULL);
}

void sl_dsdk_card_shutdown(void) {
    if (own_kit)
        sl_memcard_shutdown();
    if (own_store)
        sl_save_store_close(store);
    store.id = 0;
    own_kit = own_store = 0;
    memset(channels, 0, sizeof channels);
    memset(game_code, 0, sizeof game_code);
    memset(maker_code, 0, sizeof maker_code);
    warned_init = 0;
    initialized = 0;
}
