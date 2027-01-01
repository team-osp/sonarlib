// SPDX-License-Identifier: GPL-3.0-or-later
// Dolphin's texture packs: the index of the packs of the game's ID in user:textures, the loads of their files off the
// game's thread, the cache of loaded replacements, and their delivery to the sink at each frame submit.
//
// Threads: set() and set_levels() on the main thread; find(), texture_made(), texture_released(), follow_packs() and
// deliver() on the game thread; the index and the loads on the packs' own jobs, started when packs first turn on;
// generation and stats on any thread. With packs off, a submit costs one check of what waits and two atomic loads, and
// a release one check.
#pragma once

#include "render/sink.hpp"

#include <sonar/base/hash_map.hpp>
#include <sonar/base/jobs.hpp>
#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/fs.h>
#include <sonar/render.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace sonar::render {

// sl_texture_get_pack_generation: 0 while no pack is in use. Any thread.
uint32_t texture_pack_generation();

// A pack entry's parts: the generation of the packs it is of, in its top 32 bits; the GX format its name ends in,
// 0 to 14, or 255, in the next 8; and its file's index + 1 in the low 24.
inline uint32_t texture_pack_entry_generation(uint64_t entry) { return static_cast<uint32_t>(entry >> 32); }

class TexturePacks {
  public:
    static constexpr uint64_t cache_bytes = uint64_t{256} << 20; // loaded replacements kept
    static constexpr uint64_t frame_bytes = uint64_t{4} << 20;   // delivered at one submit, past the first
    static constexpr uint32_t max_side = 16384;                  // the largest texture a device must take
    static constexpr uint32_t max_files = (1u << 24) - 2;        // an index's files

    TexturePacks() = default;
    TexturePacks(const TexturePacks&) = delete;
    TexturePacks& operator=(const TexturePacks&) = delete;
    ~TexturePacks() { shutdown(); }

    // sl_render_init, with the sink replacements go to. Starts nothing.
    void init(RenderSink& sink) { sink_ = &sink; }
    // sl_render_shutdown, with the game's thread done: packs off, every job finished, everything freed, the
    // summary logged.
    void shutdown();

    // Main thread: sl_render_set_texture_packs. On, a job indexes the packs and then makes the generation nonzero;
    // off, the index goes and the generation reads 0 at once.
    void set(bool on);
    bool on() const { return on_; }
    // Main thread, at each present: sonar.video.mipmaps. On, a replacement of one level is given the rest on its load's
    // worker (texture_levels.hpp): handed over at its file's level first and with them after, or with them at once
    // where the device cannot sample its file's format. A change while a pack is in use changes the generation, so
    // every texture is looked up again and its replacement loaded again, with or without levels.
    void set_levels(bool on);

    // Game thread: sl_texture_pack_find.
    uint64_t find(const char* const* names, uint32_t count);
    // A texture made while a pack is in use, copy targets not counted.
    void count_made() { made_.fetch_add(1, std::memory_order_relaxed); }
    // A texture given an entry of the packs in use, at its make or since (sl_texture_set_pack): its replacement's
    // load is asked for, unless it is loaded or refused already, and it waits for it.
    void texture_made(uint32_t id, const Texture& texture, uint64_t serial);
    // A texture released: a replacement it waits for, or the levels it waits for, dropped.
    void texture_released(uint32_t id) {
        if (!waiting_.empty() || !leveling_.empty())
            drop(id);
    }
    // At a submit, before its frame is prepared: follows a change of the packs in use, so that frame draws no
    // replacement of packs no longer in use.
    void follow_packs() {
        if (const uint32_t generation = texture_pack_generation(); generation != loads_generation_)
            follow(generation);
    }
    // At the submit of frame `serial`: takes finished loads and levels, and hands the sink the replacements of the
    // textures that wait for them, then the levels of those that wait for theirs, at most frame_bytes of them past
    // the first.
    void deliver(RenderSink& sink, uint64_t serial) {
        if (waiting_.empty() && leveling_.empty() && loading_ == 0 && levels_pending_ == 0 &&
            loads_generation_ == texture_pack_generation())
            return;
        deliver_loads(sink, serial);
    }

    // Any thread: the pack_* fields of sl_render_stats.
    void stats(sl_render_stats& out) const;

    // Main thread: dynamic multi-pack stack management (resources.h).
    uint32_t list_packs(sl_texture_pack_info* out, uint32_t capacity);
    sl_result add_pack(const char* path);
    sl_result remove_pack(const char* name);
    sl_result set_pack_enabled(const char* name, bool enabled);
    sl_result move_pack(const char* name, int32_t delta);
    sl_result reload_packs();

  private:
    struct Index;
    struct Request {
        uint32_t file;
        uint32_t generation;
        uint32_t width, height; // the game's texture's, which the replacement's size is checked against
    };
    struct Completion {
        uint32_t file = 0;
        uint32_t generation = 0;
        bool ok = false;
        bool made = false;        // its levels past the first made (set_levels)
        bool levels_only = false; // a levels job's: the chain of a load taken already, or ok false for none
        sl_texture_format format = SL_TEXTURE_RGBA8;
        uint32_t width = 0, height = 0, levels = 0;
        Vector<uint8_t> bytes;
        Vector<uint8_t> first; // a load's whose levels follow it: a copy of its one level, for its levels job
    };
    // A load's levels, made on a worker from a copy of its one level once the game thread has taken the load.
    struct LevelJob {
        uint32_t file = 0;
        uint32_t generation = 0;
        sl_texture_format format = SL_TEXTURE_RGBA8;
        uint32_t width = 0, height = 0;
        Vector<uint8_t> bytes;
    };
    enum class State : uint8_t { loading, ready, refused };
    struct Load {
        State state = State::loading;
        uint8_t gx_format = 255;
        sl_texture_format format = SL_TEXTURE_RGBA8;
        uint32_t width = 0, height = 0, levels = 0;
        bool made = false;
        bool levels_pending = false; // its levels job released and not taken back: not evicted
        uint32_t users = 0;          // textures waiting for it or for its levels
        uint64_t last_used = 0;      // the serial it was last asked for or delivered at
        Vector<uint8_t> bytes;
    };
    struct Waiting {
        uint32_t id;
        uint32_t file;
        uint64_t serial; // waiting_: the frame begun last when the texture was made; leveling_: its first hand-over's
        uint8_t gx_format;
    };
    // Per GX format, 0 to 14, then the rest: what the log's summary gives.
    struct Counts {
        uint32_t found = 0, loaded = 0, refused = 0, replaced = 0;
    };

    struct PackEntry {
        String name;     // display / lookup name (folder name or "mod:<id>")
        String path;     // original host or VFS path
        String vfs_root; // mounted VFS root to walk
        sl_mount mount{0};
        bool enabled = true;
        bool external = false;
        bool from_mod = false;
        uint32_t file_count = 0;
    };

    static void index_job(void* self) { static_cast<TexturePacks*>(self)->build_index(); }
    static void load_job(void* self) { static_cast<TexturePacks*>(self)->run_loads(); }
    void build_index();
    void load_stack_settings_locked();
    void save_stack_settings_locked() const;
    void discover_packs_locked(const char* game_id, Vector<PackEntry>& out);
    void clear_external_mounts_locked();
    void trigger_reindex_locked();
    // A worker: the loads asked for, then the levels jobs released, until neither waits.
    void run_loads();
    // On a worker: reads and checks the replacement at path, its levels into *out. When make_levels is set and it has
    // one level, out->first is given a copy of it for a levels job, or, where the device cannot sample its file's
    // format, the levels past the first are made at once.
    void load(const char* path, const Request& request, bool make_levels, Completion* out) const;
    // On a worker: a levels job's chain into *out.
    void make_job_levels(const char* path, LevelJob& job, Completion* out) const;
    bool start_jobs(); // main thread
    void drop(uint32_t id);
    void deliver_loads(RenderSink& sink, uint64_t serial);
    // The game thread's loads, waits and requests, emptied for the generation now in use, and the replacements
    // delivered taken back from the sink.
    void follow(uint32_t generation);
    void evict();
    void log_summary();

    RenderSink* sink_ = nullptr;
    bool on_ = false; // main thread

    // Under mutex_: the index in use, what the jobs are asked for, and their results.
    mutable std::mutex mutex_;
    Index* index_ = nullptr;
    // Counts set() calls and shutdown; an index job installs only the latest's, and its walk stops once it is
    // stale. Changed under mutex_, read anywhere.
    std::atomic<uint64_t> index_serial_{0};
    bool stopping_ = false;
    bool levels_ = false; // set_levels: of the index's generation
    char game_id_[16] = {};
    Vector<Request> requests_;
    size_t next_request_ = 0;
    uint32_t loaders_ = 0;        // load jobs running
    Vector<LevelJob> level_jobs_; // released, in the order their loads were taken
    Vector<Completion> completions_;
    Vector<PackEntry> packs_;
    Vector<String> pack_order_;
    Vector<String> pack_disabled_;
    Vector<String> pack_external_paths_;
    uint32_t next_ext_mount_ = 1;
    bool stack_settings_loaded_ = false;
    JobSystem jobs_;
    JobGroup group_;
    bool jobs_started_ = false; // main thread

    // Game thread.
    uint32_t loads_generation_ = 0;
    HashMap<uint32_t, Load> loads_; // by file
    Vector<Waiting> waiting_;
    Vector<Waiting> leveling_; // textures handed a load's one level whose levels are pending, or not yet handed over
    Vector<LevelJob> releasing_;
    uint32_t loading_ = 0;        // loads asked for and not taken back
    uint32_t levels_pending_ = 0; // loads whose levels_pending is set
    bool delivered_ = false;      // a replacement went to the sink since the last follow()
    uint64_t cached_bytes_ = 0;
    Vector<Completion> taken_;
    Counts counts_[16];

    // Any thread: sl_render_stats.
    std::atomic<uint32_t> files_{0};
    std::atomic<uint64_t> made_{0}, found_{0}, loads_done_{0}, refused_{0}, replaced_{0}, wait_frames_{0};
    std::atomic<uint64_t> levels_replaced_{0}, levels_wait_frames_{0};
    std::atomic<uint32_t> wait_most_{0};
    std::atomic<uint64_t> cached_{0};
    std::atomic<uint64_t> mipmapped_{0};                   // loads given levels, counted as the game thread takes them
    mutable std::atomic<uint64_t> levels_ns_{0};           // the workers' time making them
    uint64_t logged_mipmapped_ = 0, logged_levels_ns_ = 0; // game thread: what log_summary gave last
};

} // namespace sonar::render
