// SPDX-License-Identifier: GPL-3.0-or-later
// The virtual memory card (card.h): each slot's card in memory, every file as its GCI bytes, written through to
// the save store, and a file a view covers in the host's layout too, once read or written. One lock guards the
// slots; it is never held across a core os call or a callback, since raising the completion interrupt may deliver
// it at once and its callback may call back in. On a game thread reading the time is a dispatch point too, so a call
// that dates an entry or may format a card reads it before it takes the lock and passes it in. The store API
// (store.cpp) takes the same lock while it changes a card, so no slot puts in a card it is writing.
#include "card_store.hpp"

#include <sonar/alloc.h>
#include <sonar/base/alloc.h>
#include <sonar/base/config.h>
#include <sonar/log.h>
#include <sonar/base/sized.h>
#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/kit/card/card.h>
#include <sonar/kit/card/store.h>
#include <sonar/os.h>
#include <sonar/settings.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string_view>
#include <utility>
#if defined(SL_PLATFORM_CONSOLE)
#include <sonar/time.h>
#include <condition_variable>
#include <thread>
#endif

namespace {

using sonar::card::log_module;
using sonar::card::valid_card_name;
using sonar::card::valid_mbits;

constexpr uint8_t settable_permissions = SL_CARD_PERM_PUBLIC | SL_CARD_PERM_NO_COPY | SL_CARD_PERM_NO_MOVE;
constexpr uint32_t no_view = SL_MEMCARD_MAX_VIEWS;

// The slots' settings (sl_memcard_settings_bind), looked up by key on each use, as sl_shutdown forgets them.
constexpr const char* slot_keys[SL_MEMCARD_SLOTS] = {"kit.card.slot_a", "kit.card.slot_b"};
constexpr const char* slot_labels[SL_MEMCARD_SLOTS] = {"Memory card in slot A", "Memory card in slot B"};

// A covered file's blocks in its view's host layout: zeroed when made, starting on a multiple of
// SL_MEMCARD_HOST_ALIGN.
class HostCopy {
  public:
    HostCopy() = default;
    ~HostCopy() { reset(); }
    HostCopy(HostCopy&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    HostCopy& operator=(HostCopy&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }
    HostCopy(const HostCopy&) = delete;
    HostCopy& operator=(const HostCopy&) = delete;

    bool empty() const { return data_ == nullptr; }
    uint8_t* data() const { return data_; }

    // Makes an empty copy `size` bytes, zeroed. False when they cannot be allocated.
    [[nodiscard]] bool make(size_t size) {
        data_ = static_cast<uint8_t*>(sl_mem_alloc(size, SL_MEMCARD_HOST_ALIGN));
        if (!data_)
            return false;
        size_ = size;
        std::memset(data_, 0, size);
        return true;
    }
    void reset() {
        if (data_)
            sl_mem_free(data_, size_, SL_MEMCARD_HOST_ALIGN);
        data_ = nullptr;
        size_ = 0;
    }

  private:
    uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

struct File : sonar::card::StoredFile {
    uint32_t view = no_view; // the view covering the file, kept with `entry`, or no_view
    HostCopy host;           // the blocks in the view's host layout, once read or written; empty before
    // The save the file's latest writes of its blocks make (continues_save), since the card was put in: when its first
    // write and its latest were stored, in seconds from 2000.
    bool saving = false;
    uint32_t save_began = 0;
    uint32_t save_latest = 0;
#if defined(SL_PLATFORM_CONSOLE)
    bool open = false;
    bool has_block_writes = false;
    bool dirty = false;
    bool dirty_keep_backups = true;
    bool flush_failed = false;
    bool bg_flushing = false;
#endif
};

struct Delivery {
    bool pending = false;
    sl_memcard_callback fn = nullptr;
    void* user = nullptr;
    sl_memcard_result result = SL_MEMCARD_READY;
};

struct Slot {
    bool inserted = false;
    bool mounted = false;
    bool broken = false; // the header save is damaged
    bool busy = false;
    char name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1] = {};
    uint8_t owner_game[4] = {};  // whose files the slot's calls find by name and may change: the desc's game from
    uint8_t owner_maker[2] = {}; // init, until sl_memcard_set_owner
    sonar::card::Header header;
    uint32_t used_blocks = 0;
    sl_memcard_result result = SL_MEMCARD_NO_CARD;
    sl_memcard_callback detach = nullptr;
    void* detach_user = nullptr;
    File files[SL_CARD_MAX_FILES];
    Delivery op;
    Delivery detached;
    bool marked = false; // the slot's setting changed: the interrupt puts in `taken`
    sonar::String taken; // the slot's setting, whole, as the kit last took it
};

struct Kit {
    std::mutex m;
    bool started = false;
    sl_memcard_desc desc{}; // its views are `views`
    sl_os_irq irq{};
    sl_memcard_view views[SL_MEMCARD_MAX_VIEWS] = {}; // each prefix is its `prefixes` entry
    char prefixes[SL_MEMCARD_MAX_VIEWS][SL_CARD_NAME_MAX_LEN + 1] = {};
    Slot slots[SL_MEMCARD_SLOTS];
#if defined(SL_PLATFORM_CONSOLE)
    enum class JobKind : uint8_t { none = 0, flush = 1, read = 2, bg_flush = 3 };
    struct ConsoleJob {
        JobKind kind = JobKind::none;
        uint32_t slot = 0;
        uint32_t file_no = 0;
        sl_save_store store{};
        char card_name[SL_MEMCARD_CARD_NAME_MAX_LEN + 1] = {};
        sl_card_dir_entry entry{};
        const uint8_t* gci_data = nullptr;
        size_t gci_size = 0;
        bool keep_backups = true;
        bool evict_after = false;
        bool file_open = false;
        uint32_t view = no_view;
        sl_memcard_view view_desc{};
        uint32_t file_bytes = 0;
        void* read_buf = nullptr;
        uint32_t read_len = 0;
        uint32_t read_off = 0;
        sl_memcard_callback callback = nullptr;
        void* user = nullptr;
    };
    std::mutex worker_m;
    std::condition_variable worker_cv;
    std::thread worker;
    bool worker_started = false;
    bool worker_stop = false;
    ConsoleJob jobs[SL_MEMCARD_SLOTS]{};
    bool job_active[SL_MEMCARD_SLOTS]{};
#endif
};

Kit& kit() {
    static Kit k;
    return k;
}

bool has_store() { return kit().desc.store.id != 0; }

// The time that dates an entry, in seconds from 2000, read before the lock.
uint32_t now_seconds() { return static_cast<uint32_t>(sl_os_get_ticks() / sl_os_time_base_hz()); }

// A game writes a save in several steps, each a store write of the whole file. Writes of a file's blocks less than
// save_gap_seconds apart, up to save_span_seconds after the first, are one save: the first keeps the copy it replaces
// as a backup and the rest replace the save alone (SL_SAVE_WRITE_KEEP_BACKUPS), so the store's backups hold the
// saves before it whole, not its own steps.
constexpr uint32_t save_gap_seconds = 5;
constexpr uint32_t save_span_seconds = 60;

// Whether a write of the file's blocks at `time` continues the save its latest writes make.
bool continues_save(const File& f, uint32_t time) {
    return f.saving && time >= f.save_latest && time - f.save_latest < save_gap_seconds &&
           time - f.save_began <= save_span_seconds;
}

// Records a stored write of the file's blocks at `time`, `continued` as continues_save found it.
void saved(File& f, uint32_t time, bool continued) {
    if (!continued) {
        f.saving = true;
        f.save_began = time;
    }
    f.save_latest = time;
}

uint32_t data_blocks(const Slot& s) { return sonar::card::data_blocks(s.header.size_mbits); }

// ---- Who may reach a file ----

bool owned_by(const sl_card_dir_entry& e, const uint8_t game[4], const uint8_t maker[2]) {
    return std::memcmp(e.game_code, game, 4) == 0 && std::memcmp(e.maker_code, maker, 2) == 0;
}

// The running game's file, the only kind a view covers.
bool the_games(const sl_card_dir_entry& e) { return owned_by(e, kit().desc.game_code, kit().desc.maker_code); }

// A file of the slot's owner.
bool owns(const Slot& s, const sl_card_dir_entry& e) { return owned_by(e, s.owner_game, s.owner_maker); }

bool readable(const Slot& s, const sl_card_dir_entry& e) {
    return owns(s, e) || (e.permissions & SL_CARD_PERM_PUBLIC) != 0;
}

// The view covering a file: the game's, its name starting with the longest of the views' prefixes. no_view when no
// view does. Prefixes differ, so two of one length never both start a name.
uint32_t view_of(const sl_card_dir_entry& e) {
    const Kit& k = kit();
    if (!the_games(e))
        return no_view;
    uint32_t view = no_view;
    size_t longest = 0;
    for (uint32_t i = 0; i < k.desc.view_count; ++i) {
        const size_t n = std::strlen(k.prefixes[i]);
        if (n > longest && std::memcmp(e.file_name, k.prefixes[i], n) == 0) {
            view = i;
            longest = n;
        }
    }
    return view;
}

// The entry naming the slot's owner's file `name`, for comparing; false when the name is longer than a card's.
bool name_entry(const Slot& s, const char* name, sl_card_dir_entry* out) {
    if (!name || std::strlen(name) > SL_CARD_NAME_MAX_LEN)
        return false;
    std::memset(out, 0, sizeof *out);
    std::memcpy(out->game_code, s.owner_game, 4);
    std::memcpy(out->maker_code, s.owner_maker, 2);
    std::memcpy(out->file_name, name, std::strlen(name));
    return true;
}

// The slot holding a file the same as `key`, or SL_CARD_MAX_FILES.
uint32_t find_file(const Slot& s, const sl_card_dir_entry& key) {
    for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i)
        if (s.files[i].used && sl_card_dir_entry_same_file(&s.files[i].entry, &key))
            return i;
    return SL_CARD_MAX_FILES;
}

// ---- The save store (card_store.hpp) ----

bool write_header(const Slot& s) {
    if (!has_store())
        return true;
    return sonar::card::write_header(kit().desc.store, s.name, s.header);
}

// Writes a file's save from its entry and blocks, keeping the copy it replaces as a backup unless keep_backups.
bool write_file(const Slot& s, uint32_t file_no, File& f, bool keep_backups) {
    sl_card_dir_entry_encode(&f.entry, f.gci.data());
    if (!has_store())
        return true;
    return sonar::card::write_file(kit().desc.store, s.name, file_no, f.entry, f.gci.data(), f.gci.size(),
                                   keep_backups);
}

bool remove_file_save(const Slot& s, uint32_t file_no) {
    if (!has_store())
        return true;
    return sonar::card::remove_file_save(kit().desc.store, s.name, file_no);
}

// Writes an entry change through, keeping the old entry when the store refuses it, and the store's backups as they
// are when keep_backups.
sl_memcard_result commit_entry(const Slot& s, uint32_t file_no, File& f, const sl_card_dir_entry& changed,
                               bool keep_backups) {
#if defined(SL_PLATFORM_CONSOLE)
    // On slow console storage (e.g. Dreamcast Maple VMU), coalesce metadata + block writes while the file is open and
    // flush once on final block write / graphics completion / sl_memcard_close / unmount / shutdown instead of writing
    // the entire 80-90 KiB file 3-4 times.
    if (f.open && has_store()) {
        f.entry = changed;
        sl_card_dir_entry_encode(&f.entry, f.gci.data());
        f.dirty_keep_backups = f.dirty ? (f.dirty_keep_backups && keep_backups) : keep_backups;
        f.dirty = true;
        f.flush_failed = false;
        return SL_MEMCARD_READY;
    }
#endif
    const sl_card_dir_entry old = f.entry;
    f.entry = changed;
    if (!write_file(s, file_no, f, keep_backups)) {
        f.entry = old;
        sl_card_dir_entry_encode(&f.entry, f.gci.data());
        return SL_MEMCARD_IO_ERROR;
    }
    return SL_MEMCARD_READY;
}

// Gives the slot's card a new card's header: a serial of the format time `now`, in ticks, read before the lock.
void format_header(Slot& s, uint64_t now) {
    s.header.encoding = kit().desc.encoding;
    sl_memcard_store_new_serial(s.name, now, s.header.serial);
}

// Reads the slot's card's header from the store, or formats a new card there at `now`. False when the store fails.
bool load_header(Slot& s, uint16_t size_mbits, uint64_t now) {
    using sonar::card::HeaderRead;
    const HeaderRead r =
        has_store() ? sonar::card::read_header(kit().desc.store, s.name, &s.header) : HeaderRead::missing;
    if (r == HeaderRead::missing) {
        s.header.size_mbits = size_mbits;
        format_header(s, now);
        return write_header(s);
    }
    if (r == HeaderRead::failed)
        return false;
    if (r == HeaderRead::damaged) {
        s.header.size_mbits = size_mbits;
        s.header.encoding = kit().desc.encoding;
        s.broken = true;
    }
    return true;
}

#if defined(SL_PLATFORM_CONSOLE)
size_t clean_cache_bytes() {
    size_t total = 0;
    for (const Slot& s : kit().slots) {
        if (!s.inserted)
            continue;
        for (const File& f : s.files) {
            if (f.used && !f.dirty)
                total += f.gci.size();
        }
    }
    return total;
}

bool console_can_keep_clean_cache() {
    const size_t free_ram = sl_mem_platform_free_bytes();
    if (free_ram != 0 && free_ram <= (768u << 10))
        return false;
    return clean_cache_bytes() <= (256u << 10);
}

// On low-RAM consoles (e.g. 16 MB Dreamcast), a card's files are backed by the save store. Keep clean
// GCI bytes cached up to 256 KiB while RAM headroom remains (>768 KiB free), avoiding multi-second
// redundant Maple VMU reads across boot and frontend menus, and evict when RAM tightens or trim is needed.
bool ensure_gci(const Slot& s, uint32_t file_no, File& f) {
    if (!f.gci.empty() || !has_store())
        return true;
    char name[SL_SAVE_NAME_MAX_LEN + 1];
    sonar::card::file_save_name(s.name, file_no, name);
    sl_card_dir_entry entry;
    return sonar::card::read_file_gci(kit().desc.store, name, &entry, f.gci);
}

void evict_gci(File& f) {
    if (has_store() && !f.dirty && !f.bg_flushing)
        f.gci = sonar::Vector<uint8_t>();
}

void evict_other_clean(Slot& s, uint32_t keep_file_no) {
    if (!has_store() || console_can_keep_clean_cache())
        return;
    for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
        if (i == keep_file_no)
            continue;
        File& other = s.files[i];
        if (!other.dirty && !other.bg_flushing) {
            other.host.reset();
            other.gci = sonar::Vector<uint8_t>();
        }
    }
}

bool flush_dirty_file(const Slot& s, uint32_t file_no, File& f) {
    if (!f.dirty)
        return true;
    if (f.flush_failed)
        return false;
    const bool ok = write_file(s, file_no, f, f.dirty_keep_backups);
    if (ok) {
        f.dirty = false;
        f.dirty_keep_backups = true;
        f.has_block_writes = false;
        f.flush_failed = false;
    } else {
        f.flush_failed = true;
    }
    return ok;
}

void flush_all_dirty(Slot& s, bool evict_clean) {
    for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
        File& f = s.files[i];
        if (f.used && f.dirty)
            (void)flush_dirty_file(s, i, f);
        f.open = false;
        f.has_block_writes = false;
        f.dirty = false;
        f.dirty_keep_backups = true;
        f.flush_failed = false;
        f.bg_flushing = false;
        f.host.reset();
        if (evict_clean)
            evict_gci(f);
    }
}

void console_worker_main() {
    Kit& k = kit();
    for (;;) {
        Kit::ConsoleJob job{};
        uint32_t slot = SL_MEMCARD_SLOTS;
        {
            std::unique_lock<std::mutex> wl(k.worker_m);
            k.worker_cv.wait(wl, [&] {
                if (k.worker_stop)
                    return true;
                for (uint32_t i = 0; i < SL_MEMCARD_SLOTS; ++i)
                    if (k.jobs[i].kind != Kit::JobKind::none)
                        return true;
                return false;
            });
            for (uint32_t i = 0; i < SL_MEMCARD_SLOTS; ++i) {
                if (k.jobs[i].kind != Kit::JobKind::none) {
                    job = k.jobs[i];
                    k.jobs[i].kind = Kit::JobKind::none;
                    slot = i;
                    break;
                }
            }
            if (slot == SL_MEMCARD_SLOTS && k.worker_stop)
                return;
        }
        if (slot >= SL_MEMCARD_SLOTS)
            continue;

        sl_memcard_result res = SL_MEMCARD_READY;
        sonar::Vector<uint8_t> loaded_gci;
        bool loaded_ok = false;

        if (job.kind == Kit::JobKind::flush || job.kind == Kit::JobKind::bg_flush) {
            const bool ok = sonar::card::write_file(job.store, job.card_name, job.file_no, job.entry, job.gci_data,
                                                    job.gci_size, job.keep_backups);
            res = ok ? SL_MEMCARD_READY : SL_MEMCARD_IO_ERROR;
        } else if (job.kind == Kit::JobKind::read) {
            char save_name[SL_SAVE_NAME_MAX_LEN + 1];
            sonar::card::file_save_name(job.card_name, job.file_no, save_name);
            sl_card_dir_entry entry;
            if (!sonar::card::read_file_gci(job.store, save_name, &entry, loaded_gci) ||
                loaded_gci.size() < SL_CARD_GCI_HEADER_SIZE + size_t{job.read_off} + job.read_len) {
                loaded_gci.clear();
                res = SL_MEMCARD_IO_ERROR;
            } else {
                const auto* gci_blocks = loaded_gci.data() + SL_CARD_GCI_HEADER_SIZE;
                loaded_ok = job.file_open;
                if (job.view != no_view) {
                    const sl_memcard_view& v = job.view_desc;
                    if (job.read_off == 0 && job.read_len == job.file_bytes &&
                        (reinterpret_cast<uintptr_t>(job.read_buf) % SL_MEMCARD_HOST_ALIGN) == 0) {
                        std::memset(job.read_buf, 0, job.file_bytes);
                        v.to_host(v.user, &job.entry, gci_blocks, job.read_buf, job.file_bytes);
                    } else {
                        HostCopy tmp_host;
                        if (!tmp_host.make(job.file_bytes)) {
                            res = SL_MEMCARD_IO_ERROR;
                        } else {
                            v.to_host(v.user, &job.entry, gci_blocks, tmp_host.data(), job.file_bytes);
                            std::memcpy(job.read_buf, tmp_host.data() + job.read_off, job.read_len);
                        }
                    }
                } else {
                    std::memcpy(job.read_buf, gci_blocks + job.read_off, job.read_len);
                }
                if (!loaded_ok)
                    loaded_gci = sonar::Vector<uint8_t>();
            }
        }

        sl_os_irq irq{};
        {
            std::lock_guard<std::mutex> lock(k.m);
            if (k.started && slot < SL_MEMCARD_SLOTS) {
                Slot& s = k.slots[slot];
                if (s.inserted && job.file_no < SL_CARD_MAX_FILES) {
                    File& f = s.files[job.file_no];
                    if (job.kind == Kit::JobKind::flush || job.kind == Kit::JobKind::bg_flush) {
                        f.bg_flushing = false;
                        if (res == SL_MEMCARD_READY) {
                            f.dirty = false;
                            f.dirty_keep_backups = true;
                            f.has_block_writes = false;
                            f.flush_failed = false;
                            if (job.evict_after || !f.open) {
                                if (!console_can_keep_clean_cache())
                                    evict_gci(f);
                            }
                        } else {
                            f.flush_failed = true;
                            if (job.evict_after && !f.open && !f.dirty)
                                evict_gci(f);
                        }
                    } else if (job.kind == Kit::JobKind::read && res == SL_MEMCARD_READY && loaded_ok && f.open &&
                               f.gci.empty() && console_can_keep_clean_cache()) {
                        f.gci = std::move(loaded_gci);
                    }
                }
                if (job.kind != Kit::JobKind::bg_flush) {
                    s.op = Delivery{true, job.callback, job.user, res};
                    irq = k.irq;
                }
            }
        }
        {
            std::lock_guard<std::mutex> wl(k.worker_m);
            k.job_active[slot] = false;
        }
        k.worker_cv.notify_all();
        if (irq.id != 0)
            sl_os_irq_raise(irq);
    }
}

bool enqueue_console_job(uint32_t slot, const Kit::ConsoleJob& job) {
    Kit& k = kit();
    std::lock_guard<std::mutex> wl(k.worker_m);
    if (!k.worker_started) {
        k.worker_stop = false;
        k.worker = std::thread(console_worker_main);
        k.worker_started = true;
    }
    k.jobs[slot] = job;
    k.job_active[slot] = true;
    k.worker_cv.notify_one();
    return true;
}

void wait_console_slot(uint32_t slot) {
    Kit& k = kit();
    std::unique_lock<std::mutex> wl(k.worker_m);
    k.worker_cv.wait(wl, [&] { return !k.job_active[slot]; });
}

void wait_bg_flush_slot(uint32_t slot) {
    if (slot >= SL_MEMCARD_SLOTS)
        return;
    bool bg = false;
    {
        std::lock_guard<std::mutex> lock(kit().m);
        if (kit().started && !kit().slots[slot].busy) {
            for (const File& f : kit().slots[slot].files)
                bg = bg || f.bg_flushing;
        }
    }
    if (bg)
        wait_console_slot(slot);
}

void stop_console_worker() {
    Kit& k = kit();
    std::thread to_join;
    {
        std::lock_guard<std::mutex> wl(k.worker_m);
        if (!k.worker_started)
            return;
        k.worker_stop = true;
        k.worker_cv.notify_all();
        to_join = std::move(k.worker);
        k.worker_started = false;
    }
    if (to_join.joinable())
        to_join.join();
}
#endif

// Reads the slot's card from the store: its header, and the file saves under its name, which a new card shows too,
// each covered by its view.
bool load_card(Slot& s, uint16_t size_mbits, uint64_t now) {
    if (!load_header(s, size_mbits, now))
        return false;
    if (!has_store() || s.broken)
        return true;
    const sl_save_store store = kit().desc.store;
    sonar::Vector<uint32_t> file_slots;
    if (!sonar::card::list_file_saves(store, s.name, file_slots))
        return false;
    for (uint32_t file_no : file_slots) {
        if (sonar::card::load_file(store, s.name, file_no, data_blocks(s), s.files, s.used_blocks)) {
            s.files[file_no].view = view_of(s.files[file_no].entry);
#if defined(SL_PLATFORM_CONSOLE)
            if (!console_can_keep_clean_cache())
                evict_gci(s.files[file_no]);
#endif
        }
    }
    return true;
}

void clear_files(Slot& s) {
    for (File& f : s.files)
        f = File{};
    s.used_blocks = 0;
}

// ---- Views ----

uint32_t file_bytes(const File& f) { return uint32_t{f.entry.block_count} * SL_CARD_BLOCK_SIZE; }

// Makes a covered file's host copy, unless it has one: zeroed, then converted from its console bytes with its entry.
// False when it cannot be allocated.
bool make_host(File& f) {
    if (!f.host.empty())
        return true;
    if (!f.host.make(file_bytes(f)))
        return false;
    const sl_memcard_view& v = kit().views[f.view];
    v.to_host(v.user, &f.entry, f.gci.data() + SL_CARD_GCI_HEADER_SIZE, f.host.data(), file_bytes(f));
    return true;
}

// Commits an entry change to a covered file with its console bytes converted again, over a copy of them, from its
// host copy and the changed entry: one change, which leaves the entry and the bytes as they were when refused.
sl_memcard_result commit_converted(const Slot& s, uint32_t file_no, File& f, const sl_card_dir_entry& changed,
                                   bool keep_backups) {
#if defined(SL_PLATFORM_CONSOLE)
    // On low-RAM consoles (e.g. Dreamcast 16 MB), convert in-place into f.gci and drop f.host before calling
    // commit_entry() so SaveStore::write() never competes with three simultaneous 100 KiB copies of the file.
    const sl_memcard_view& v = kit().views[f.view];
    v.to_console(v.user, &changed, f.host.data(), f.gci.data() + SL_CARD_GCI_HEADER_SIZE, file_bytes(f));
    f.host.reset();
    return commit_entry(s, file_no, f, changed, keep_backups);
#else
    sonar::Vector<uint8_t> gci;
    if (!gci.assign(f.gci.data(), f.gci.size()))
        return SL_MEMCARD_IO_ERROR;
    const sl_memcard_view& v = kit().views[f.view];
    v.to_console(v.user, &changed, f.host.data(), gci.data() + SL_CARD_GCI_HEADER_SIZE, file_bytes(f));
    gci.swap(f.gci);
    const sl_memcard_result result = commit_entry(s, file_no, f, changed, keep_backups);
    if (result != SL_MEMCARD_READY)
        gci.swap(f.gci); // the old bytes, their entry still encoded
    return result;
#endif
}

// Commits a change to the game's file's entry. A covered file the change keeps in its view is converted again with
// the new entry, from a host copy made first from the old one when it has none. A file the change moves to another
// view or to none drops its host copy. A refusal leaves the entry, the bytes and the host copy as they were. The
// change writes no block of the game's, so it keeps the store's backups as they are: they hold its saves.
sl_memcard_result change_entry(const Slot& s, uint32_t file_no, File& f, const sl_card_dir_entry& changed) {
#if defined(SL_PLATFORM_CONSOLE)
    if (!ensure_gci(s, file_no, f))
        return SL_MEMCARD_IO_ERROR;
#endif
    const uint32_t view = view_of(changed);
    if (view == no_view || view != f.view) {
        const sl_memcard_result result = commit_entry(s, file_no, f, changed, true);
        if (result == SL_MEMCARD_READY) {
            f.view = view;
            f.host.reset();
        }
#if defined(SL_PLATFORM_CONSOLE)
        if (!f.open)
            evict_gci(f);
#endif
        return result;
    }
    const bool made = f.host.empty();
    if (!make_host(f)) {
#if defined(SL_PLATFORM_CONSOLE)
        if (!f.open)
            evict_gci(f);
#endif
        return SL_MEMCARD_IO_ERROR;
    }
    const sl_memcard_result result = commit_converted(s, file_no, f, changed, true);
#if defined(SL_PLATFORM_CONSOLE)
    (void)made;
    f.host.reset();
    if (!f.open)
        evict_gci(f);
#else
    if (result != SL_MEMCARD_READY && made)
        f.host.reset();
#endif
    return result;
}

// Writes a covered file, dated `time`: the bytes into its host copy, then the whole copy converted over its console
// bytes, as one change, keeping the store's backups as they are when keep_backups. A refusal leaves the host copy and
// the console bytes as they were.
sl_memcard_result write_covered(const Slot& s, uint32_t file_no, File& f, const void* buffer, uint32_t length,
                                uint32_t offset, uint32_t time, bool keep_backups) {
#if defined(SL_PLATFORM_CONSOLE)
    const uint32_t total = file_bytes(f);
    if (offset == 0 && length == total && f.host.empty() &&
        (reinterpret_cast<uintptr_t>(buffer) % SL_MEMCARD_HOST_ALIGN) == 0) {
        // Full-file write on a low-RAM console: convert directly from the caller's aligned buffer into f.gci without
        // loading the old file from storage or allocating a redundant f.host copy.
        if (!f.gci.resize(SL_CARD_GCI_HEADER_SIZE + size_t{total}))
            return SL_MEMCARD_IO_ERROR;
        sl_card_dir_entry changed = f.entry;
        changed.time = time;
        const sl_memcard_view& v = kit().views[f.view];
        v.to_console(v.user, &changed, buffer, f.gci.data() + SL_CARD_GCI_HEADER_SIZE, total);
        const sl_memcard_result result = commit_entry(s, file_no, f, changed, keep_backups);
        if (!f.open)
            evict_gci(f);
        return result;
    }
    if (!ensure_gci(s, file_no, f))
        return SL_MEMCARD_IO_ERROR;
    if (!make_host(f)) {
        if (!f.open)
            evict_gci(f);
        return SL_MEMCARD_IO_ERROR;
    }
    std::memcpy(f.host.data() + offset, buffer, length);
    sl_card_dir_entry changed = f.entry;
    changed.time = time;
    const sl_memcard_result result = commit_converted(s, file_no, f, changed, keep_backups);
    f.host.reset();
    if (!f.open)
        evict_gci(f);
    return result;
#else
    const bool made = f.host.empty();
    sonar::Vector<uint8_t> old;
    if (!make_host(f) || !old.assign(f.host.data() + offset, length)) {
        if (made)
            f.host.reset();
        return SL_MEMCARD_IO_ERROR;
    }
    std::memcpy(f.host.data() + offset, buffer, length);
    sl_card_dir_entry changed = f.entry;
    changed.time = time;
    const sl_memcard_result result = commit_converted(s, file_no, f, changed, keep_backups);
    if (result != SL_MEMCARD_READY) {
        if (made)
            f.host.reset();
        else
            std::memcpy(f.host.data() + offset, old.data(), length);
    }
    return result;
#endif
}

// ---- Operations ----

// A slot to work on: its card mounted and not busy. Sets *result to the error otherwise.
Slot* ready_slot(uint32_t slot, sl_memcard_result* result) {
    Kit& k = kit();
    if (!k.started || slot >= SL_MEMCARD_SLOTS) {
        *result = SL_MEMCARD_FATAL_ERROR;
        return nullptr;
    }
    Slot& s = k.slots[slot];
    if (!s.inserted || !s.mounted) {
        *result = SL_MEMCARD_NO_CARD;
        return nullptr;
    }
    if (s.busy) {
        *result = SL_MEMCARD_BUSY;
        return nullptr;
    }
    return &s;
}

// Ends an operation the lock still guards. With a callback the slot turns busy and the interrupt is to be raised
// (*raise) once the lock is released.
sl_memcard_result finish(Slot& s, sl_memcard_result result, sl_memcard_callback callback, void* user, bool* raise) {
    if (!callback) {
        s.result = result;
        return result;
    }
    s.busy = true;
    s.result = SL_MEMCARD_BUSY;
    s.op = Delivery{true, callback, user, result};
    *raise = true;
    return SL_MEMCARD_READY;
}

// Fails an operation before it starts: the callback is not called. A busy slot keeps its pending result.
sl_memcard_result refuse(Slot& s, sl_memcard_result result) {
    if (!s.busy)
        s.result = result;
    return result;
}

void raise_completion(bool raise) {
    if (raise)
        sl_os_irq_raise(kit().irq);
}

// A busy slot as a dispatch point (card.h): on a game thread in deterministic mode, outside interrupt context, a
// call that finds the slot busy first delivers os's pending interrupts, so its completion's callback runs where
// normal mode ran it, at the raise. With interrupts disabled the dispatch delivers nothing and the slot stays busy.
void deliver_if_busy(uint32_t slot) {
    if (sl_os_is_irq_active())
        return;
    const sl_os_thread cur = sl_os_thread_current();
    if (cur.id == 0)
        return;
#if defined(SL_PLATFORM_CONSOLE)
    bool op_pending = false;
    {
        Kit& k = kit();
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started || slot >= SL_MEMCARD_SLOTS || !k.slots[slot].busy)
            return;
        op_pending = k.slots[slot].op.pending;
    }
    if (sl_os_is_deterministic() || op_pending) {
        (void)sl_os_irq_dispatch();
        return;
    }
    // Background console store I/O is still in flight: deliver pending audio/retrace IRQs and briefly release the OS
    // CPU token so tight `while (CARDGetResultCode() == BUSY)` loops never starve audio or the store worker thread.
    (void)sl_os_irq_dispatch();
    sl_os_thread_info info{};
    info.struct_size = sizeof info;
    if (!sl_os_is_irq_active() && sl_os_thread_get_info(cur, &info) == SL_OK && info.state == SL_OS_THREAD_RUNNING &&
        info.interrupts_disabled == 0) {
        sl_os_token_release();
        sl_time_sleep_ns(1000000ull);
        sl_os_token_acquire();
    }
#else
    if (!sl_os_is_deterministic())
        return;
    {
        Kit& k = kit();
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started || slot >= SL_MEMCARD_SLOTS || !k.slots[slot].busy)
            return;
    }
    (void)sl_os_irq_dispatch();
#endif
}

// Runs an operation under the lock: `work` gets the ready slot and returns its result, or refuses.
template <class Work>
sl_memcard_result run(uint32_t slot, sl_memcard_callback callback, void* user, Work work) {
    deliver_if_busy(slot);
    bool raise = false;
    sl_memcard_result result;
    {
        std::lock_guard<std::mutex> lock(kit().m);
        Slot* s = ready_slot(slot, &result);
        if (!s)
            return result;
        bool started = true;
        result = work(*s, &started);
        result = started ? finish(*s, result, callback, user, &raise) : refuse(*s, result);
    }
    raise_completion(raise);
    return result;
}

// ---- Inserting and ejecting ----

// Takes the slot's card out, under the lock: the detach callback a mounted card was given is returned, to be called
// once the lock is released.
Delivery take_out(Slot& s) {
#if defined(SL_PLATFORM_CONSOLE)
    flush_all_dirty(s, true);
#endif
    Delivery detached;
    if (s.mounted && s.detach)
        detached = Delivery{true, s.detach, s.detach_user, SL_MEMCARD_NO_CARD};
    clear_files(s);
    s.inserted = s.mounted = s.broken = false;
    s.detach = nullptr;
    s.detach_user = nullptr;
    if (!s.busy)
        s.result = SL_MEMCARD_NO_CARD;
    return detached;
}

// Puts a card in the empty slot, under the lock, formatting at `now` one the store does not hold. SL_ERROR_BUSY when
// the other slot holds it, SL_ERROR_IO when the store cannot be read or written.
sl_result put_in(Slot& s, const char* name, uint16_t mbits, uint64_t now) {
    for (const Slot& other : kit().slots)
        if (other.inserted && std::strcmp(other.name, name) == 0)
            return SL_ERROR_BUSY; // one card cannot be in both slots
    std::memcpy(s.name, name, std::strlen(name) + 1);
    s.broken = false;
    if (!load_card(s, mbits, now)) {
        clear_files(s);
        return SL_ERROR_IO;
    }
    s.inserted = true;
    s.mounted = false;
    if (!s.busy)
        s.result = SL_MEMCARD_READY;
    return SL_OK;
}

// ---- The slots' settings ----

// Reads the slot's setting whole into `value`: by its length, then its value, again if it grew meanwhile. Without the
// setting the value is empty. False when the value cannot be held.
bool read_setting(uint32_t slot, sonar::String& value) {
    value.clear();
    const sl_setting setting = sl_settings_find(slot_keys[slot]);
    size_t length = 0;
    if (setting.id != 0)
        (void)sl_settings_get_string(setting, nullptr, 0, &length);
    sonar::Vector<char> text;
    while (length != 0) {
        if (!text.resize(length + 1))
            return false;
        if (sl_settings_get_string(setting, text.data(), text.size(), &length) == SL_OK)
            return value.assign(std::string_view(text.data(), length));
    }
    return true;
}

// Puts in the empty slot the card its setting names, under the lock, as put_in. A name that is not a card name, that
// the other slot holds, or whose card cannot be read leaves the slot empty, logged; a name longer than a card's is
// logged by its first SL_MEMCARD_CARD_NAME_MAX_LEN characters. An empty name is no card.
void put_wanted(uint32_t slot, const sonar::String& name, uint64_t now) {
    if (name.empty())
        return;
    char why[64];
    if (!valid_card_name(name.view())) {
        std::snprintf(why, sizeof why, "is not a card name");
    } else if (const sl_result r = put_in(kit().slots[slot], name.c_str(), 16, now); r == SL_ERROR_BUSY) {
        std::snprintf(why, sizeof why, "is in the other slot");
    } else if (r != SL_OK) {
        std::snprintf(why, sizeof why, "cannot be read: %s", sl_result_string(r));
    } else {
        return;
    }
    const bool cut = name.size() > SL_MEMCARD_CARD_NAME_MAX_LEN;
    SL_WARN(log_module, "slot %c: \"%.*s%s\" %s; the slot is left empty", 'A' + static_cast<int>(slot),
            static_cast<int>(cut ? SL_MEMCARD_CARD_NAME_MAX_LEN : name.size()), name.c_str(), cut ? "..." : "", why);
}

// A change of either slot's setting reads both whole, before the lock, and marks each slot whose setting differs
// from the name the kit last took for it, for the interrupt to put in. A tick boundary applies every pending setting
// before it runs any watch, so the first watch of a change naming both slots marks both, under either clock. While
// the kit is stopped, a change only sets the value.
void slot_watch(void*, sl_setting setting) {
    bool own = false;
    for (const char* key : slot_keys)
        own = own || (setting.id != 0 && sl_settings_find(key).id == setting.id);
    if (!own)
        return;
    sonar::String names[SL_MEMCARD_SLOTS];
    bool read[SL_MEMCARD_SLOTS] = {};
    for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
        read[slot] = read_setting(slot, names[slot]);
        if (!read[slot])
            SL_WARN(log_module, "slot %c: out of memory reading its setting", 'A' + static_cast<int>(slot));
    }
    Kit& k = kit();
    bool marked = false;
    sl_os_irq irq{};
    {
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started)
            return;
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
            Slot& s = k.slots[slot];
            if (!read[slot] || s.taken == names[slot])
                continue;
            s.taken.swap(names[slot]);
            s.marked = marked = true;
        }
        irq = k.irq;
    }
    if (marked)
        sl_os_irq_raise(irq);
}

// The completion interrupt: each slot's operation, then its detach callback. Then the slots whose settings changed
// take the cards they name: every marked card out before any goes in, so one change may exchange the two, and the
// detach callbacks the ejects call for, in slot order.
void deliver(void*) {
    Kit& k = kit();
    for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
        Delivery op, detached;
        {
            std::lock_guard<std::mutex> lock(k.m);
            Slot& s = k.slots[slot];
            op = s.op;
            detached = s.detached;
            s.op = Delivery{};
            s.detached = Delivery{};
            if (op.pending) {
                s.busy = false;
                s.result = s.inserted ? op.result : SL_MEMCARD_NO_CARD;
            }
        }
        if (op.pending)
            op.fn(op.user, slot, op.result);
        if (detached.pending)
            detached.fn(detached.user, slot, detached.result);
    }
    bool marked[SL_MEMCARD_SLOTS] = {};
    bool any_marked = false;
    {
        std::lock_guard<std::mutex> lock(k.m);
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot)
            any_marked = any_marked || k.slots[slot].marked;
    }
#if defined(SL_PLATFORM_CONSOLE)
    if (any_marked) {
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot)
            wait_console_slot(slot);
    }
#else
    (void)any_marked;
#endif
    Delivery detached[SL_MEMCARD_SLOTS];
    const uint64_t now = sl_os_get_ticks(); // a card put in may be formatted
    {
        std::lock_guard<std::mutex> lock(k.m);
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
            Slot& s = k.slots[slot];
            marked[slot] = s.marked;
            s.marked = false;
            if (marked[slot] && s.inserted)
                detached[slot] = take_out(s);
        }
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot)
            if (marked[slot])
                put_wanted(slot, k.slots[slot].taken, now);
    }
    for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot)
        if (detached[slot].pending)
            detached[slot].fn(detached[slot].user, slot, detached[slot].result);
}

// Whether init takes a desc's views: at most SL_MEMCARD_MAX_VIEWS, each with both functions and a prefix of 1 to 32
// bytes that no other view has.
bool valid_views(const sl_memcard_desc& desc) {
    if (desc.view_count > SL_MEMCARD_MAX_VIEWS || (desc.view_count != 0 && !desc.views))
        return false;
    for (uint32_t i = 0; i < desc.view_count; ++i) {
        const sl_memcard_view& v = desc.views[i];
        if (!v.prefix || !v.to_host || !v.to_console)
            return false;
        size_t n = 0;
        while (n <= SL_CARD_NAME_MAX_LEN && v.prefix[n] != '\0')
            ++n;
        if (n == 0 || n > SL_CARD_NAME_MAX_LEN)
            return false;
        for (uint32_t j = 0; j < i; ++j)
            if (std::strcmp(desc.views[j].prefix, v.prefix) == 0)
                return false;
    }
    return true;
}

} // namespace

namespace sonar::card {

std::unique_lock<std::mutex> memcard_lock() { return std::unique_lock<std::mutex>(kit().m); }

bool memcard_holds(sl_save_store store, const char* card) {
    const Kit& k = kit();
    if (!k.started || k.desc.store.id != store.id)
        return false;
    for (const Slot& s : k.slots)
        if (s.inserted && std::strcmp(s.name, card) == 0)
            return true;
    return false;
}

bool memcard_reload_card_locked(sl_save_store store, const char* card, uint64_t now, bool* raise) {
    if (raise)
        *raise = false;
    Kit& k = kit();
    if (!k.started || !card || !card[0] || k.desc.store.id != store.id)
        return true;
    for (Slot& s : k.slots) {
        if (!s.inserted || std::strcmp(s.name, card) != 0)
            continue;
        if (s.busy) {
            if (s.taken.assign(s.name)) {
                s.marked = true;
                if (raise)
                    *raise = true;
            }
            return true;
        }
#if defined(SL_PLATFORM_CONSOLE)
        flush_all_dirty(s, true);
#endif
        if (s.mounted && s.detach) {
            s.detached = Delivery{true, s.detach, s.detach_user, SL_MEMCARD_NO_CARD};
            if (raise)
                *raise = true;
        }
        s.mounted = false;
        s.detach = nullptr;
        s.detach_user = nullptr;
        const uint16_t mbits = s.header.size_mbits ? s.header.size_mbits : 16;
        clear_files(s);
        s.broken = false;
        if (!load_card(s, mbits, now)) {
            clear_files(s);
            return false;
        }
        s.result = SL_MEMCARD_READY;
        return true;
    }
    return true;
}

void memcard_raise_irq(bool raise) { raise_completion(raise); }

} // namespace sonar::card

extern "C" {

void sl_memcard_set_storage_codec(const sl_memcard_storage_codec* codec) { sonar::card::set_storage_codec(codec); }

sl_result sl_memcard_init(const sl_memcard_desc* desc) {
    Kit& k = kit();
    sl_memcard_desc scratch;
    if (!desc || !(desc = SL_SIZED_READ(sl_memcard_desc, desc, &scratch)) || !valid_views(*desc))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!sl_os_is_started())
        return SL_ERROR_NOT_INITIALIZED;
    // The time and the interrupt, before the lock: a card put in may be formatted.
    const uint64_t now = sl_os_get_ticks();
    sl_os_irq_desc irq_desc{};
    irq_desc.fn = deliver;
    irq_desc.name = "memory card";
    const sl_os_irq irq = sl_os_irq_create(&irq_desc);
    if (irq.id == 0)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result result = [&]() -> sl_result {
        std::lock_guard<std::mutex> lock(k.m);
        if (k.started)
            return SL_ERROR_ALREADY_INITIALIZED;
        // The slots' settings, read under the lock: a change applied meanwhile is read here, or its watch waits for
        // the lock, finds the kit started and marks it. Nothing holds the settings' lock while it takes the kit's.
        sonar::String names[SL_MEMCARD_SLOTS];
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot)
            if (!read_setting(slot, names[slot]))
                return SL_ERROR_OUT_OF_MEMORY;
        k.irq = irq;
        k.desc = *desc;
        for (uint32_t i = 0; i < desc->view_count; ++i) {
            std::memcpy(k.prefixes[i], desc->views[i].prefix, std::strlen(desc->views[i].prefix) + 1);
            k.views[i] = desc->views[i];
            k.views[i].prefix = k.prefixes[i];
        }
        k.desc.views = k.views;
        k.started = true;
        for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
            std::memcpy(k.slots[slot].owner_game, desc->game_code, 4);
            std::memcpy(k.slots[slot].owner_maker, desc->maker_code, 2);
            k.slots[slot].taken.swap(names[slot]);
            put_wanted(slot, k.slots[slot].taken, now);
        }
        return SL_OK;
    }();
    if (result != SL_OK)
        sl_os_irq_destroy(irq);
    return result;
}

void sl_memcard_shutdown(void) {
#if defined(SL_PLATFORM_CONSOLE)
    stop_console_worker();
#endif
    Kit& k = kit();
    sl_os_irq irq;
    {
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started)
            return;
        for (Slot& s : k.slots) {
#if defined(SL_PLATFORM_CONSOLE)
            if (s.inserted)
                flush_all_dirty(s, true);
#endif
            clear_files(s);
            s = Slot{};
        }
        irq = k.irq;
        k.irq = sl_os_irq{};
        k.started = false;
    }
    sl_os_irq_destroy(irq);
}

sl_result sl_memcard_insert(uint32_t slot, const sl_memcard_card_desc* desc) {
    Kit& k = kit();
    sl_memcard_card_desc scratch;
    if (slot >= SL_MEMCARD_SLOTS || !desc || !(desc = SL_SIZED_READ(sl_memcard_card_desc, desc, &scratch)) ||
        !desc->name || !valid_card_name(desc->name))
        return SL_ERROR_INVALID_ARGUMENT;
    const uint16_t mbits = desc->size_mbits == 0 ? 16 : desc->size_mbits;
    if (!valid_mbits(mbits))
        return SL_ERROR_INVALID_ARGUMENT;
    const uint64_t now = sl_os_get_ticks(); // the card may be formatted
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started)
        return SL_ERROR_NOT_INITIALIZED;
    Slot& s = k.slots[slot];
    if (s.inserted)
        return SL_ERROR_BUSY;
    return put_in(s, desc->name, mbits, now);
}

void sl_memcard_eject(uint32_t slot) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_console_slot(slot);
#endif
    Kit& k = kit();
    bool raise = false;
    {
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started || slot >= SL_MEMCARD_SLOTS || !k.slots[slot].inserted)
            return;
        Slot& s = k.slots[slot];
        if (const Delivery detached = take_out(s); detached.pending) {
            s.detached = detached;
            raise = true;
        }
    }
    raise_completion(raise);
}

sl_result sl_memcard_reload(uint32_t slot) {
    if (slot >= SL_MEMCARD_SLOTS)
        return SL_ERROR_INVALID_ARGUMENT;
#if defined(SL_PLATFORM_CONSOLE)
    wait_console_slot(slot);
#endif
    const uint64_t now = sl_os_is_started() ? sl_os_get_ticks() : 0;
    Kit& k = kit();
    bool raise = false;
    sl_result result = SL_OK;
    {
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started)
            return SL_ERROR_NOT_INITIALIZED;
        Slot& s = k.slots[slot];
        if (!s.inserted)
            return SL_ERROR_NOT_FOUND;
        if (!sonar::card::memcard_reload_card_locked(k.desc.store, s.name, now, &raise))
            result = SL_ERROR_IO;
    }
    raise_completion(raise);
    return result;
}

sl_result sl_memcard_reload_card(sl_save_store store, const char* card) {
    if (store.id == 0 || !card || !valid_card_name(card))
        return SL_ERROR_INVALID_ARGUMENT;
    const uint64_t now = sl_os_is_started() ? sl_os_get_ticks() : 0;
    bool raise = false;
    bool ok = true;
    {
        std::lock_guard<std::mutex> lock(kit().m);
        ok = sonar::card::memcard_reload_card_locked(store, card, now, &raise);
    }
    raise_completion(raise);
    return ok ? SL_OK : SL_ERROR_IO;
}

sl_memcard_result sl_memcard_get_card(uint32_t slot, char* name, size_t capacity) {
    if (!name || capacity < SL_MEMCARD_CARD_NAME_MAX_LEN + 1) {
        if (name && capacity)
            name[0] = '\0';
        return SL_MEMCARD_FATAL_ERROR;
    }
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || slot >= SL_MEMCARD_SLOTS || !k.slots[slot].inserted) {
        name[0] = '\0';
        return SL_MEMCARD_NO_CARD;
    }
    std::memcpy(name, k.slots[slot].name, std::strlen(k.slots[slot].name) + 1);
    return SL_MEMCARD_READY;
}

sl_result sl_memcard_settings_bind(const char* default_a, const char* default_b) {
    if (!sl_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    const char* defaults[SL_MEMCARD_SLOTS] = {default_a, default_b};
    for (uint32_t slot = 0; slot < SL_MEMCARD_SLOTS; ++slot) {
        if (sl_settings_find(slot_keys[slot]).id)
            continue;
        sl_setting_desc desc{};
        desc.key = slot_keys[slot];
        desc.type = SL_SETTING_STRING;
        desc.apply = SL_SETTING_APPLY_TICK;
        desc.label = slot_labels[slot];
        desc.default_string = defaults[slot];
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    // Taken out and put back, the watch is installed once, though an earlier bind failed before installing it.
    (void)sl_settings_remove_watch(slot_watch, nullptr);
    return sl_settings_add_watch(slot_watch, nullptr);
}

sl_memcard_result sl_memcard_get_result(uint32_t slot) {
    deliver_if_busy(slot);
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || slot >= SL_MEMCARD_SLOTS)
        return SL_MEMCARD_FATAL_ERROR;
    const Slot& s = k.slots[slot];
    if (s.busy)
        return SL_MEMCARD_BUSY;
    return s.inserted ? s.result : SL_MEMCARD_NO_CARD;
}

const char* sl_memcard_result_string(sl_memcard_result result) {
    switch (result) {
    case SL_MEMCARD_READY: return "ready";
    case SL_MEMCARD_BUSY: return "busy";
    case SL_MEMCARD_WRONG_DEVICE: return "not a memory card";
    case SL_MEMCARD_NO_CARD: return "no such card";
    case SL_MEMCARD_NO_FILE: return "no such file";
    case SL_MEMCARD_IO_ERROR: return "the save store failed";
    case SL_MEMCARD_BROKEN: return "damaged";
    case SL_MEMCARD_EXIST: return "it already exists";
    case SL_MEMCARD_NO_ENTRY: return "the card has no free directory entry";
    case SL_MEMCARD_INSUFFICIENT_SPACE: return "the card has too few free blocks";
    case SL_MEMCARD_NO_PERMISSION: return "no permission";
    case SL_MEMCARD_LIMIT: return "past the file's end";
    case SL_MEMCARD_NAME_TOO_LONG: return "the name is too long";
    case SL_MEMCARD_ENCODING: return "the card's encoding is not the console's";
    case SL_MEMCARD_CANCELED: return "canceled";
    case SL_MEMCARD_FATAL_ERROR: return "bad argument";
    default: break;
    }
    return "unknown result";
}

sl_memcard_result sl_memcard_probe(uint32_t slot, uint32_t* size_mbits, uint32_t* sector_size) {
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || slot >= SL_MEMCARD_SLOTS)
        return SL_MEMCARD_FATAL_ERROR;
    const Slot& s = k.slots[slot];
    if (!s.inserted)
        return SL_MEMCARD_NO_CARD;
    if (size_mbits)
        *size_mbits = s.header.size_mbits;
    if (sector_size)
        *sector_size = SL_CARD_BLOCK_SIZE;
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_mount(uint32_t slot, sl_memcard_callback detach, void* detach_user,
                                   sl_memcard_callback callback, void* user) {
    deliver_if_busy(slot);
    Kit& k = kit();
    bool raise = false;
    sl_memcard_result result;
    {
        std::lock_guard<std::mutex> lock(k.m);
        if (!k.started || slot >= SL_MEMCARD_SLOTS)
            return SL_MEMCARD_FATAL_ERROR;
        Slot& s = k.slots[slot];
        if (!s.inserted)
            return SL_MEMCARD_NO_CARD;
        if (s.busy)
            return SL_MEMCARD_BUSY;
        s.mounted = true;
        s.detach = detach;
        s.detach_user = detach_user;
        result = s.broken                               ? SL_MEMCARD_BROKEN
                 : s.header.encoding != k.desc.encoding ? SL_MEMCARD_ENCODING
                                                        : SL_MEMCARD_READY;
        result = finish(s, result, callback, user, &raise);
    }
    raise_completion(raise);
    return result;
}

sl_memcard_result sl_memcard_unmount(uint32_t slot) {
    deliver_if_busy(slot);
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_console_slot(slot);
#endif
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || slot >= SL_MEMCARD_SLOTS)
        return SL_MEMCARD_FATAL_ERROR;
    Slot& s = k.slots[slot];
    if (!s.inserted)
        return SL_MEMCARD_NO_CARD;
    if (s.busy)
        return SL_MEMCARD_BUSY;
#if defined(SL_PLATFORM_CONSOLE)
    flush_all_dirty(s, !console_can_keep_clean_cache());
#endif
    s.mounted = false;
    s.detach = nullptr;
    s.detach_user = nullptr;
    s.result = SL_MEMCARD_READY;
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_check(uint32_t slot, sl_memcard_callback callback, void* user) {
    return run(slot, callback, user, [](Slot& s, bool*) { return s.broken ? SL_MEMCARD_BROKEN : SL_MEMCARD_READY; });
}

sl_memcard_result sl_memcard_format(uint32_t slot, sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    const uint64_t now = sl_os_get_ticks();
    return run(slot, callback, user, [now](Slot& s, bool*) -> sl_memcard_result {
        if (has_store()) {
            sonar::Vector<uint32_t> file_slots;
            if (!sonar::card::list_file_saves(kit().desc.store, s.name, file_slots))
                return SL_MEMCARD_IO_ERROR;
            for (uint32_t file_no : file_slots) {
                if (!remove_file_save(s, file_no))
                    return SL_MEMCARD_IO_ERROR;
                if (file_no < SL_CARD_MAX_FILES && s.files[file_no].used) {
                    s.used_blocks -= s.files[file_no].entry.block_count;
                    s.files[file_no] = File{};
                }
            }
        }
        clear_files(s);
        format_header(s, now);
        if (!write_header(s))
            return SL_MEMCARD_IO_ERROR;
        s.broken = false;
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_set_owner(uint32_t slot, const uint8_t game_code[4], const uint8_t maker_code[2]) {
    deliver_if_busy(slot);
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || slot >= SL_MEMCARD_SLOTS)
        return SL_MEMCARD_FATAL_ERROR;
    Slot& s = k.slots[slot];
    if (s.busy)
        return SL_MEMCARD_BUSY;
    const bool back = game_code == nullptr || maker_code == nullptr;
    std::memcpy(s.owner_game, back ? k.desc.game_code : game_code, 4);
    std::memcpy(s.owner_maker, back ? k.desc.maker_code : maker_code, 2);
    return SL_MEMCARD_READY;
}

sl_memcard_result sl_memcard_get_serial(uint32_t slot, uint8_t serial[32]) {
    return run(slot, nullptr, nullptr, [&](Slot& s, bool*) -> sl_memcard_result {
        if (serial)
            std::memcpy(serial, s.header.serial, sizeof s.header.serial);
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_free_space(uint32_t slot, uint32_t* bytes, uint32_t* files) {
    return run(slot, nullptr, nullptr, [&](Slot& s, bool*) {
        uint32_t used = 0;
        for (const File& f : s.files)
            used += f.used;
        if (bytes)
            *bytes = (data_blocks(s) - s.used_blocks) * SL_CARD_BLOCK_SIZE;
        if (files)
            *files = SL_CARD_MAX_FILES - used;
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_open(uint32_t slot, const char* name, sl_memcard_file* out) {
    return run(slot, nullptr, nullptr, [&](Slot& s, bool*) -> sl_memcard_result {
        sl_card_dir_entry key;
        const uint32_t file_no = name_entry(s, name, &key) ? find_file(s, key) : SL_CARD_MAX_FILES;
        if (file_no == SL_CARD_MAX_FILES)
            return SL_MEMCARD_NO_FILE;
        if (out) {
            *out = sl_memcard_file{slot, file_no, s.files[file_no].entry.block_count * SL_CARD_BLOCK_SIZE};
#if defined(SL_PLATFORM_CONSOLE)
            if (sl_os_is_deterministic()) {
                for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
                    if (i != file_no && s.files[i].used && s.files[i].dirty && !s.files[i].bg_flushing &&
                        !s.files[i].flush_failed)
                        (void)flush_dirty_file(s, i, s.files[i]);
                }
            }
            s.files[file_no].open = true;
#endif
        }
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_open_slot(uint32_t slot, uint32_t file_no, sl_memcard_file* out) {
    return run(slot, nullptr, nullptr, [&](Slot& s, bool*) -> sl_memcard_result {
        if (file_no >= SL_CARD_MAX_FILES)
            return SL_MEMCARD_FATAL_ERROR;
        File& f = s.files[file_no];
        if (!f.used)
            return SL_MEMCARD_NO_FILE;
        if (!readable(s, f.entry))
            return SL_MEMCARD_NO_PERMISSION;
        if (out) {
            *out = sl_memcard_file{slot, file_no, f.entry.block_count * SL_CARD_BLOCK_SIZE};
#if defined(SL_PLATFORM_CONSOLE)
            if (sl_os_is_deterministic()) {
                for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
                    if (i != file_no && s.files[i].used && s.files[i].dirty && !s.files[i].bg_flushing &&
                        !s.files[i].flush_failed)
                        (void)flush_dirty_file(s, i, s.files[i]);
                }
            }
            f.open = true;
#endif
        }
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_close(const sl_memcard_file* file) {
    if (!file || file->file_no >= SL_CARD_MAX_FILES)
        return SL_MEMCARD_FATAL_ERROR;
#if defined(SL_PLATFORM_CONSOLE)
    if (!sl_os_is_deterministic() && has_store()) {
        deliver_if_busy(file->slot);
        bool need_wait = false;
        bool queued = false;
        Kit::ConsoleJob job{};
        {
            std::lock_guard<std::mutex> lock(kit().m);
            sl_memcard_result immediate = SL_MEMCARD_READY;
            Slot* s = ready_slot(file->slot, &immediate);
            if (!s)
                return immediate;
            File& f = s->files[file->file_no];
            if (!f.used)
                return SL_MEMCARD_READY;
            f.open = false;
            f.host.reset();
            if (f.bg_flushing || f.flush_failed || !f.dirty) {
                if (!f.dirty && !f.bg_flushing && !console_can_keep_clean_cache())
                    evict_gci(f);
                return f.flush_failed ? SL_MEMCARD_IO_ERROR : SL_MEMCARD_READY;
            }
            need_wait = true;
        }
        if (need_wait) {
            wait_bg_flush_slot(file->slot);
            std::lock_guard<std::mutex> lock(kit().m);
            sl_memcard_result immediate = SL_MEMCARD_READY;
            Slot* s = ready_slot(file->slot, &immediate);
            if (!s)
                return immediate;
            File& f = s->files[file->file_no];
            if (f.used && f.dirty && !f.bg_flushing && !f.flush_failed) {
                sl_card_dir_entry_encode(&f.entry, f.gci.data());
                f.bg_flushing = true;
                job.kind = Kit::JobKind::bg_flush;
                job.slot = file->slot;
                job.file_no = file->file_no;
                job.store = kit().desc.store;
                std::memcpy(job.card_name, s->name, sizeof job.card_name);
                job.entry = f.entry;
                job.gci_data = f.gci.data();
                job.gci_size = f.gci.size();
                job.keep_backups = f.dirty_keep_backups;
                job.evict_after = true;
                queued = true;
            }
        }
        if (queued)
            (void)enqueue_console_job(file->slot, job);
        return SL_MEMCARD_READY;
    }
#endif
    return run(file->slot, nullptr, nullptr, [&](Slot& s, bool*) -> sl_memcard_result {
#if defined(SL_PLATFORM_CONSOLE)
        File& f = s.files[file->file_no];
        if (!f.used)
            return SL_MEMCARD_READY;
        f.open = false;
        const bool ok = flush_dirty_file(s, file->file_no, f);
        f.has_block_writes = false;
        f.host.reset();
        if (!console_can_keep_clean_cache())
            evict_gci(f);
        if (!ok)
            return SL_MEMCARD_IO_ERROR;
#else
        (void)s;
#endif
        return SL_MEMCARD_READY;
    });
}

void sl_memcard_trim_cache(void) {
#if defined(SL_PLATFORM_CONSOLE)
    const size_t free_ram = sl_mem_platform_free_bytes();
    if (free_ram != 0 && free_ram > (1536u << 10))
        return;
    Kit& k = kit();
    std::lock_guard<std::mutex> lock(k.m);
    if (!k.started || !has_store())
        return;
    for (Slot& s : k.slots) {
        if (!s.inserted || s.busy)
            continue;
        for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
            File& f = s.files[i];
            if (!f.dirty && !f.open && !f.bg_flushing) {
                f.host.reset();
                f.gci = sonar::Vector<uint8_t>();
            }
        }
    }
#endif
}

sl_memcard_result sl_memcard_create(uint32_t slot, const char* name, uint32_t size, sl_memcard_file* out,
                                    sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    const uint32_t time = now_seconds();
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        *started = false;
        sl_card_dir_entry entry;
        if (!name_entry(s, name, &entry))
            return SL_MEMCARD_NAME_TOO_LONG;
        if (size == 0 || size % SL_CARD_BLOCK_SIZE != 0)
            return SL_MEMCARD_FATAL_ERROR;
        if (find_file(s, entry) != SL_CARD_MAX_FILES)
            return SL_MEMCARD_EXIST;
        uint32_t file_no = 0;
        while (file_no < SL_CARD_MAX_FILES && s.files[file_no].used)
            ++file_no;
        if (file_no == SL_CARD_MAX_FILES)
            return SL_MEMCARD_NO_ENTRY;
        const uint32_t blocks = size / SL_CARD_BLOCK_SIZE;
        if (blocks > data_blocks(s) - s.used_blocks)
            return SL_MEMCARD_INSUFFICIENT_SPACE;

        File& f = s.files[file_no];
        if (!f.gci.resize(SL_CARD_GCI_HEADER_SIZE + size_t{size}))
            return SL_MEMCARD_FATAL_ERROR;
        *started = true;
        std::memset(f.gci.data() + SL_CARD_GCI_HEADER_SIZE, 0xff, size);
        entry.reserved0 = 0xff;
        entry.time = time;
        entry.icon_address = SL_CARD_ADDRESS_NONE;
        entry.comment_address = SL_CARD_ADDRESS_NONE;
        entry.permissions = SL_CARD_PERM_PUBLIC; // as the card library creates a file
        entry.block_count = static_cast<uint16_t>(blocks);
        entry.reserved1 = 0xffff;
        f.entry = entry;
        f.view = view_of(entry);
#if defined(SL_PLATFORM_CONSOLE)
        if (out && has_store()) {
            if (sl_os_is_deterministic()) {
                for (uint32_t i = 0; i < SL_CARD_MAX_FILES; ++i) {
                    if (i != file_no && s.files[i].used && s.files[i].dirty && !s.files[i].flush_failed)
                        (void)flush_dirty_file(s, i, s.files[i]);
                }
            }
            evict_other_clean(s, file_no);
            sl_card_dir_entry_encode(&f.entry, f.gci.data());
            f.open = true;
            f.has_block_writes = false;
            f.dirty = true;
            f.dirty_keep_backups = false;
            f.flush_failed = false;
            f.bg_flushing = false;
        } else {
            if (!write_file(s, file_no, f, false)) {
                f.gci = sonar::Vector<uint8_t>();
                return SL_MEMCARD_IO_ERROR;
            }
            evict_gci(f);
        }
#else
        if (!write_file(s, file_no, f, false)) {
            f.gci = sonar::Vector<uint8_t>();
            return SL_MEMCARD_IO_ERROR;
        }
#endif
        saved(f, time, false); // the game's writes of the new file's blocks continue the save it begins
        f.used = true;
        s.used_blocks += blocks;
        if (out)
            *out = sl_memcard_file{slot, file_no, size};
        return SL_MEMCARD_READY;
    });
}

namespace {

// Deletes the game's file in a directory slot, or refuses.
sl_memcard_result delete_file(Slot& s, uint32_t file_no, bool* started) {
    *started = false;
    if (file_no >= SL_CARD_MAX_FILES)
        return SL_MEMCARD_FATAL_ERROR;
    File& f = s.files[file_no];
    if (!f.used)
        return SL_MEMCARD_NO_FILE;
    if (!owns(s, f.entry))
        return SL_MEMCARD_NO_PERMISSION;
    *started = true;
    if (!remove_file_save(s, file_no))
        return SL_MEMCARD_IO_ERROR;
    s.used_blocks -= f.entry.block_count;
    f = File{};
    return SL_MEMCARD_READY;
}

// The game's file in a directory slot, or the error that refuses an operation on it.
sl_memcard_result own_file(Slot& s, uint32_t file_no) {
    if (file_no >= SL_CARD_MAX_FILES)
        return SL_MEMCARD_FATAL_ERROR;
    if (!s.files[file_no].used)
        return SL_MEMCARD_NO_FILE;
    return owns(s, s.files[file_no].entry) ? SL_MEMCARD_READY : SL_MEMCARD_NO_PERMISSION;
}

} // namespace

sl_memcard_result sl_memcard_delete(uint32_t slot, const char* name, sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        sl_card_dir_entry key;
        const uint32_t file_no = name_entry(s, name, &key) ? find_file(s, key) : SL_CARD_MAX_FILES;
        if (file_no == SL_CARD_MAX_FILES) {
            *started = false;
            return SL_MEMCARD_NO_FILE;
        }
        return delete_file(s, file_no, started);
    });
}

sl_memcard_result sl_memcard_delete_slot(uint32_t slot, uint32_t file_no, sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    return run(slot, callback, user, [&](Slot& s, bool* started) { return delete_file(s, file_no, started); });
}

sl_memcard_result sl_memcard_rename(uint32_t slot, const char* old_name, const char* new_name,
                                    sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    const uint32_t time = now_seconds();
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        *started = false;
        sl_card_dir_entry old_key, new_key;
        if (!name_entry(s, new_name, &new_key))
            return SL_MEMCARD_NAME_TOO_LONG;
        const uint32_t file_no = name_entry(s, old_name, &old_key) ? find_file(s, old_key) : SL_CARD_MAX_FILES;
        if (file_no == SL_CARD_MAX_FILES)
            return SL_MEMCARD_NO_FILE;
        const uint32_t clash = find_file(s, new_key);
        if (clash != SL_CARD_MAX_FILES && clash != file_no)
            return SL_MEMCARD_EXIST;
        *started = true;
        File& f = s.files[file_no];
        sl_card_dir_entry changed = f.entry;
        std::memcpy(changed.file_name, new_key.file_name, SL_CARD_NAME_MAX_LEN);
        changed.time = time;
        return change_entry(s, file_no, f, changed);
    });
}

namespace {

// The file an open file names, or the error that refuses a transfer: the arguments off their unit or past the
// file's end, or the file gone or another game's.
sl_memcard_result transfer_file(Slot& s, const sl_memcard_file& file, uint32_t length, uint32_t offset, uint32_t unit,
                                bool write, File** out) {
    if (file.file_no >= SL_CARD_MAX_FILES || length % unit != 0 || offset % unit != 0)
        return SL_MEMCARD_FATAL_ERROR;
    File& f = s.files[file.file_no];
    if (!f.used)
        return SL_MEMCARD_NO_FILE;
    if (write ? !owns(s, f.entry) : !readable(s, f.entry))
        return SL_MEMCARD_NO_PERMISSION;
    const uint64_t file_length = uint64_t{f.entry.block_count} * SL_CARD_BLOCK_SIZE;
    if (uint64_t{offset} + length > file_length)
        return SL_MEMCARD_LIMIT;
    *out = &f;
    return SL_MEMCARD_READY;
}

} // namespace

sl_memcard_result sl_memcard_read(const sl_memcard_file* file, void* buffer, uint32_t length, uint32_t offset,
                                  sl_memcard_callback callback, void* user) {
    if (!file || (!buffer && length != 0))
        return SL_MEMCARD_FATAL_ERROR;
#if defined(SL_PLATFORM_CONSOLE)
    if (callback && !sl_os_is_deterministic() && has_store()) {
        deliver_if_busy(file->slot);
        bool need_worker_wait = false;
        {
            std::lock_guard<std::mutex> lock(kit().m);
            sl_memcard_result chk = SL_MEMCARD_READY;
            Slot* s = ready_slot(file->slot, &chk);
            if (s && file->file_no < SL_CARD_MAX_FILES && s->files[file->file_no].gci.empty())
                need_worker_wait = true;
        }
        if (need_worker_wait)
            wait_bg_flush_slot(file->slot);
        bool queued = false;
        Kit::ConsoleJob job{};
        sl_memcard_result immediate = SL_MEMCARD_READY;
        bool raise = false;
        {
            std::lock_guard<std::mutex> lock(kit().m);
            Slot* s = ready_slot(file->slot, &immediate);
            if (!s)
                return immediate;
            File* f = nullptr;
            const sl_memcard_result r = transfer_file(*s, *file, length, offset, SL_MEMCARD_READ_SIZE, false, &f);
            if (r != SL_MEMCARD_READY)
                return refuse(*s, r);
            if (length == 0) {
                immediate = finish(*s, SL_MEMCARD_READY, callback, user, &raise);
            } else if (f->gci.empty()) {
                evict_other_clean(*s, file->file_no);
                s->busy = true;
                s->result = SL_MEMCARD_BUSY;
                s->op = Delivery{};
                job.kind = Kit::JobKind::read;
                job.slot = file->slot;
                job.file_no = file->file_no;
                job.store = kit().desc.store;
                std::memcpy(job.card_name, s->name, sizeof job.card_name);
                job.entry = f->entry;
                job.file_open = f->open;
                job.view = f->view;
                if (f->view != no_view)
                    job.view_desc = kit().views[f->view];
                job.file_bytes = file_bytes(*f);
                job.read_buf = buffer;
                job.read_len = length;
                job.read_off = offset;
                job.callback = callback;
                job.user = user;
                queued = true;
                immediate = SL_MEMCARD_READY;
            } else {
                sl_memcard_result res = SL_MEMCARD_READY;
                if (f->view != no_view) {
                    if (!make_host(*f)) {
                        res = SL_MEMCARD_IO_ERROR;
                    } else {
                        std::memcpy(buffer, f->host.data() + offset, length);
                        if (!f->open)
                            f->host.reset();
                    }
                } else {
                    std::memcpy(buffer, f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset, length);
                }
                if (!f->open)
                    evict_gci(*f);
                immediate = finish(*s, res, callback, user, &raise);
            }
        }
        if (queued)
            (void)enqueue_console_job(file->slot, job);
        else
            raise_completion(raise);
        return immediate;
    }
#endif
    return run(file->slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        File* f = nullptr;
        const sl_memcard_result r = transfer_file(s, *file, length, offset, SL_MEMCARD_READ_SIZE, false, &f);
        if (r != SL_MEMCARD_READY) {
            *started = false;
            return r;
        }
        if (length == 0)
            return SL_MEMCARD_READY;
#if defined(SL_PLATFORM_CONSOLE)
        if (f->open && has_store()) {
            // Keep the currently-open file cached in RAM across consecutive CARDRead calls (saving seconds per read on
            // slow Maple VMU storage), while ensuring at most one clean file stays cached and freeing on CARDClose.
            evict_other_clean(s, file->file_no);
            if (!ensure_gci(s, file->file_no, *f))
                return SL_MEMCARD_IO_ERROR;
            if (f->view != no_view) {
                if (!make_host(*f))
                    return SL_MEMCARD_IO_ERROR;
                std::memcpy(buffer, f->host.data() + offset, length);
            } else {
                std::memcpy(buffer, f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset, length);
            }
            return SL_MEMCARD_READY;
        }
        if (f->gci.empty() && has_store()) {
            // Read directly from the store into a temporary buffer without keeping a 90+ KiB f.gci resident in RAM.
            char save_name[SL_SAVE_NAME_MAX_LEN + 1];
            sonar::card::file_save_name(s.name, file->file_no, save_name);
            sonar::Vector<uint8_t> tmp_gci;
            sl_card_dir_entry entry;
            if (!sonar::card::read_file_gci(kit().desc.store, save_name, &entry, tmp_gci) ||
                tmp_gci.size() < SL_CARD_GCI_HEADER_SIZE + size_t{offset} + length)
                return SL_MEMCARD_IO_ERROR;
            const auto* gci_blocks = tmp_gci.data() + SL_CARD_GCI_HEADER_SIZE;
            if (f->view != no_view) {
                const sl_memcard_view& v = kit().views[f->view];
                const uint32_t total = file_bytes(*f);
                if (offset == 0 && length == total &&
                    (reinterpret_cast<uintptr_t>(buffer) % SL_MEMCARD_HOST_ALIGN) == 0) {
                    std::memset(buffer, 0, total);
                    v.to_host(v.user, &f->entry, gci_blocks, buffer, total);
                } else {
                    if (!f->host.make(total))
                        return SL_MEMCARD_IO_ERROR;
                    v.to_host(v.user, &f->entry, gci_blocks, f->host.data(), total);
                    std::memcpy(buffer, f->host.data() + offset, length);
                    f->host.reset();
                }
            } else {
                std::memcpy(buffer, gci_blocks + offset, length);
            }
            return SL_MEMCARD_READY;
        }
#endif
        if (f->view != no_view) {
            if (!make_host(*f)) {
#if defined(SL_PLATFORM_CONSOLE)
                if (!f->open)
                    evict_gci(*f);
#endif
                return SL_MEMCARD_IO_ERROR;
            }
            std::memcpy(buffer, f->host.data() + offset, length);
#if defined(SL_PLATFORM_CONSOLE)
            if (!f->open)
                f->host.reset();
#endif
        } else {
            std::memcpy(buffer, f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset, length);
        }
#if defined(SL_PLATFORM_CONSOLE)
        if (!f->open)
            evict_gci(*f);
#endif
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_write(const sl_memcard_file* file, const void* buffer, uint32_t length, uint32_t offset,
                                   sl_memcard_callback callback, void* user) {
    if (!file || (!buffer && length != 0))
        return SL_MEMCARD_FATAL_ERROR;
    const uint32_t time = now_seconds();
#if defined(SL_PLATFORM_CONSOLE)
    if (has_store()) {
        if (file->slot < SL_MEMCARD_SLOTS) {
            deliver_if_busy(file->slot);
            wait_bg_flush_slot(file->slot);
        }
    }
    if (callback && !sl_os_is_deterministic() && has_store()) {
        bool queued = false;
        Kit::ConsoleJob job{};
        sl_memcard_result immediate = SL_MEMCARD_READY;
        bool raise = false;
        {
            std::lock_guard<std::mutex> lock(kit().m);
            Slot* s = ready_slot(file->slot, &immediate);
            if (!s)
                return immediate;
            File* f = nullptr;
            const sl_memcard_result r = transfer_file(*s, *file, length, offset, SL_CARD_BLOCK_SIZE, true, &f);
            if (r != SL_MEMCARD_READY)
                return refuse(*s, r);
            if (length == 0) {
                immediate = finish(*s, SL_MEMCARD_READY, callback, user, &raise);
            } else {
                const bool continued = continues_save(*f, time);
                sl_memcard_result res = SL_MEMCARD_READY;
                if (f->view != no_view) {
                    res = write_covered(*s, file->file_no, *f, buffer, length, offset, time, continued);
                    if (res == SL_MEMCARD_READY) {
                        f->has_block_writes = true;
                        saved(*f, time, continued);
                    }
                } else {
                    if (offset == 0 && length == file_bytes(*f) && f->gci.empty()) {
                        if (!f->gci.resize(SL_CARD_GCI_HEADER_SIZE + size_t{length}))
                            res = SL_MEMCARD_IO_ERROR;
                        else
                            sl_card_dir_entry_encode(&f->entry, f->gci.data());
                    } else if (!ensure_gci(*s, file->file_no, *f)) {
                        res = SL_MEMCARD_IO_ERROR;
                    }
                    if (res == SL_MEMCARD_READY) {
                        uint8_t* at = f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset;
                        std::memcpy(at, buffer, length);
                        sl_card_dir_entry changed = f->entry;
                        changed.time = time;
                        res = commit_entry(*s, file->file_no, *f, changed, continued);
                        if (res == SL_MEMCARD_READY) {
                            f->has_block_writes = true;
                            saved(*f, time, continued);
                        }
                    }
                }
                if (res == SL_MEMCARD_READY && f->dirty && offset + length == file_bytes(*f) &&
                    f->entry.icon_address != SL_CARD_ADDRESS_NONE && !f->flush_failed) {
                    sl_card_dir_entry_encode(&f->entry, f->gci.data());
                    s->busy = true;
                    s->result = SL_MEMCARD_BUSY;
                    s->op = Delivery{};
                    f->bg_flushing = true;
                    job.kind = Kit::JobKind::flush;
                    job.slot = file->slot;
                    job.file_no = file->file_no;
                    job.store = kit().desc.store;
                    std::memcpy(job.card_name, s->name, sizeof job.card_name);
                    job.entry = f->entry;
                    job.gci_data = f->gci.data();
                    job.gci_size = f->gci.size();
                    job.keep_backups = f->dirty_keep_backups;
                    job.evict_after = !f->open;
                    job.callback = callback;
                    job.user = user;
                    queued = true;
                    immediate = SL_MEMCARD_READY;
                } else {
                    if (!f->open)
                        evict_gci(*f);
                    immediate = finish(*s, res, callback, user, &raise);
                }
            }
        }
        if (queued)
            (void)enqueue_console_job(file->slot, job);
        else
            raise_completion(raise);
        return immediate;
    }
#endif
    return run(file->slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        File* f = nullptr;
        const sl_memcard_result r = transfer_file(s, *file, length, offset, SL_CARD_BLOCK_SIZE, true, &f);
        if (r != SL_MEMCARD_READY) {
            *started = false;
            return r;
        }
        if (length == 0)
            return SL_MEMCARD_READY;
        const bool continued = continues_save(*f, time);
        if (f->view != no_view) {
            const sl_memcard_result result =
                write_covered(s, file->file_no, *f, buffer, length, offset, time, continued);
            if (result == SL_MEMCARD_READY) {
#if defined(SL_PLATFORM_CONSOLE)
                f->has_block_writes = true;
                if (f->dirty && offset + length == file_bytes(*f) && f->entry.icon_address != SL_CARD_ADDRESS_NONE) {
                    if (!flush_dirty_file(s, file->file_no, *f))
                        return SL_MEMCARD_IO_ERROR;
                }
#endif
                saved(*f, time, continued);
            }
            return result;
        }
#if defined(SL_PLATFORM_CONSOLE)
        if (offset == 0 && length == file_bytes(*f) && f->gci.empty() && has_store()) {
            if (!f->gci.resize(SL_CARD_GCI_HEADER_SIZE + size_t{length}))
                return SL_MEMCARD_IO_ERROR;
            sl_card_dir_entry_encode(&f->entry, f->gci.data());
        } else if (!ensure_gci(s, file->file_no, *f)) {
            return SL_MEMCARD_IO_ERROR;
        }
        uint8_t* at = f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset;
        std::memcpy(at, buffer, length);
        sl_card_dir_entry changed = f->entry;
        changed.time = time;
        const sl_memcard_result result = commit_entry(s, file->file_no, *f, changed, continued);
        if (result == SL_MEMCARD_READY) {
            f->has_block_writes = true;
            if (f->dirty && offset + length == file_bytes(*f) && f->entry.icon_address != SL_CARD_ADDRESS_NONE) {
                if (!flush_dirty_file(s, file->file_no, *f))
                    return SL_MEMCARD_IO_ERROR;
            }
            if (!f->open)
                evict_gci(*f);
            saved(*f, time, continued);
        } else if (!f->open) {
            evict_gci(*f);
        }
        return result;
#else
        // Keep the bytes the write replaces, to put them back if the store refuses it.
        sonar::Vector<uint8_t> old;
        if (!old.resize(length)) {
            *started = false;
            return SL_MEMCARD_FATAL_ERROR;
        }
        uint8_t* at = f->gci.data() + SL_CARD_GCI_HEADER_SIZE + offset;
        std::memcpy(old.data(), at, length);
        std::memcpy(at, buffer, length);
        sl_card_dir_entry changed = f->entry;
        changed.time = time;
        const sl_memcard_result result = commit_entry(s, file->file_no, *f, changed, continued);
        if (result != SL_MEMCARD_READY)
            std::memcpy(at, old.data(), length);
        else
            saved(*f, time, continued);
        return result;
#endif
    });
}

sl_memcard_result sl_memcard_get_entry(uint32_t slot, uint32_t file_no, sl_card_dir_entry* out) {
    return run(slot, nullptr, nullptr, [&](Slot& s, bool*) -> sl_memcard_result {
        if (file_no >= SL_CARD_MAX_FILES)
            return SL_MEMCARD_FATAL_ERROR;
        const File& f = s.files[file_no];
        if (!f.used)
            return SL_MEMCARD_NO_FILE;
        if (!readable(s, f.entry))
            return SL_MEMCARD_NO_PERMISSION;
        if (out)
            *out = f.entry;
        return SL_MEMCARD_READY;
    });
}

sl_memcard_result sl_memcard_set_graphics(uint32_t slot, uint32_t file_no, const sl_card_dir_entry* graphics,
                                          sl_memcard_callback callback, void* user) {
    const uint32_t time = now_seconds();
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS && has_store()) {
        deliver_if_busy(slot);
        wait_bg_flush_slot(slot);
    }
    if (!sl_os_is_deterministic() && has_store()) {
        bool queued = false;
        Kit::ConsoleJob job{};
        sl_memcard_result immediate = SL_MEMCARD_READY;
        bool raise = false;
        {
            std::lock_guard<std::mutex> lock(kit().m);
            Slot* s = ready_slot(slot, &immediate);
            if (!s)
                return immediate;
            if (!graphics)
                return refuse(*s, SL_MEMCARD_FATAL_ERROR);
            const sl_memcard_result r = own_file(*s, file_no);
            if (r != SL_MEMCARD_READY)
                return refuse(*s, r);
            if ((graphics->icon_address != SL_CARD_ADDRESS_NONE && graphics->icon_address >= SL_MEMCARD_READ_SIZE) ||
                (graphics->comment_address != SL_CARD_ADDRESS_NONE &&
                 graphics->comment_address % SL_CARD_BLOCK_SIZE > SL_CARD_BLOCK_SIZE - 64))
                return refuse(*s, SL_MEMCARD_FATAL_ERROR);
            File& f = s->files[file_no];
            sl_card_dir_entry changed = f.entry;
            changed.banner_format = graphics->banner_format;
            changed.icon_address = graphics->icon_address;
            changed.icon_formats = graphics->icon_formats;
            changed.icon_speeds = graphics->icon_speeds;
            changed.comment_address = graphics->comment_address;
            changed.time = time;
            sl_memcard_result cr = SL_MEMCARD_READY;
            if (f.view == no_view && changed.banner_format == f.entry.banner_format &&
                changed.icon_address == f.entry.icon_address && changed.icon_formats == f.entry.icon_formats &&
                changed.icon_speeds == f.entry.icon_speeds && changed.comment_address == f.entry.comment_address) {
                f.entry.time = time;
            } else {
                cr = change_entry(*s, file_no, f, changed);
            }
            if (cr == SL_MEMCARD_READY && f.dirty && f.has_block_writes && !f.flush_failed) {
                sl_card_dir_entry_encode(&f.entry, f.gci.data());
                f.bg_flushing = true;
                f.has_block_writes = false;
                if (callback) {
                    s->busy = true;
                    s->result = SL_MEMCARD_BUSY;
                    s->op = Delivery{};
                    job.kind = Kit::JobKind::flush;
                } else {
                    s->result = SL_MEMCARD_READY;
                    job.kind = Kit::JobKind::bg_flush;
                }
                job.slot = slot;
                job.file_no = file_no;
                job.store = kit().desc.store;
                std::memcpy(job.card_name, s->name, sizeof job.card_name);
                job.entry = f.entry;
                job.gci_data = f.gci.data();
                job.gci_size = f.gci.size();
                job.keep_backups = f.dirty_keep_backups;
                job.evict_after = !f.open;
                job.callback = callback;
                job.user = user;
                queued = true;
                immediate = SL_MEMCARD_READY;
            } else {
                immediate = finish(*s, cr, callback, user, &raise);
            }
        }
        if (queued)
            (void)enqueue_console_job(slot, job);
        else
            raise_completion(raise);
        return immediate;
    }
#endif
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        *started = false;
        if (!graphics)
            return SL_MEMCARD_FATAL_ERROR;
        const sl_memcard_result r = own_file(s, file_no);
        if (r != SL_MEMCARD_READY)
            return r;
        if ((graphics->icon_address != SL_CARD_ADDRESS_NONE && graphics->icon_address >= SL_MEMCARD_READ_SIZE) ||
            (graphics->comment_address != SL_CARD_ADDRESS_NONE &&
             graphics->comment_address % SL_CARD_BLOCK_SIZE > SL_CARD_BLOCK_SIZE - 64))
            return SL_MEMCARD_FATAL_ERROR;
        *started = true;
        File& f = s.files[file_no];
        sl_card_dir_entry changed = f.entry;
        changed.banner_format = graphics->banner_format;
        changed.icon_address = graphics->icon_address;
        changed.icon_formats = graphics->icon_formats;
        changed.icon_speeds = graphics->icon_speeds;
        changed.comment_address = graphics->comment_address;
        changed.time = time;
#if defined(SL_PLATFORM_CONSOLE)
        if (has_store() && f.view == no_view && changed.banner_format == f.entry.banner_format &&
            changed.icon_address == f.entry.icon_address && changed.icon_formats == f.entry.icon_formats &&
            changed.icon_speeds == f.entry.icon_speeds && changed.comment_address == f.entry.comment_address) {
            f.entry.time = time;
            if (f.dirty && f.has_block_writes && !flush_dirty_file(s, file_no, f))
                return SL_MEMCARD_IO_ERROR;
            return SL_MEMCARD_READY;
        }
        const sl_memcard_result cr = change_entry(s, file_no, f, changed);
        if (cr == SL_MEMCARD_READY && f.dirty && f.has_block_writes && !flush_dirty_file(s, file_no, f))
            return SL_MEMCARD_IO_ERROR;
        return cr;
#else
        return change_entry(s, file_no, f, changed);
#endif
    });
}

sl_memcard_result sl_memcard_set_entry(uint32_t slot, uint32_t file_no, const sl_card_dir_entry* entry,
                                       sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        *started = false;
        if (!entry || sl_card_dir_entry_is_free(entry))
            return SL_MEMCARD_FATAL_ERROR;
        const sl_memcard_result r = own_file(s, file_no);
        if (r != SL_MEMCARD_READY)
            return r;
        const uint32_t clash = find_file(s, *entry);
        if (clash != SL_CARD_MAX_FILES && clash != file_no)
            return SL_MEMCARD_EXIST;
        *started = true;
        File& f = s.files[file_no];
        sl_card_dir_entry changed = *entry;
        changed.first_block = f.entry.first_block;
        changed.block_count = f.entry.block_count;
        return change_entry(s, file_no, f, changed);
    });
}

sl_memcard_result sl_memcard_set_permissions(uint32_t slot, uint32_t file_no, uint8_t permissions,
                                             sl_memcard_callback callback, void* user) {
#if defined(SL_PLATFORM_CONSOLE)
    if (slot < SL_MEMCARD_SLOTS)
        wait_bg_flush_slot(slot);
#endif
    return run(slot, callback, user, [&](Slot& s, bool* started) -> sl_memcard_result {
        *started = false;
        if (permissions & ~settable_permissions)
            return SL_MEMCARD_NO_PERMISSION;
        const sl_memcard_result r = own_file(s, file_no);
        if (r != SL_MEMCARD_READY)
            return r;
        *started = true;
        File& f = s.files[file_no];
        sl_card_dir_entry changed = f.entry;
        changed.permissions = static_cast<uint8_t>((f.entry.permissions & ~settable_permissions) | permissions);
        return change_entry(s, file_no, f, changed);
    });
}

} // extern "C"
