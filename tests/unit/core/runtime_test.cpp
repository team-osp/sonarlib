// SPDX-License-Identifier: GPL-3.0-or-later
#include "runtime/runtime.hpp"

#include <sonar/runtime.h>
#include <sonar/settings.h>

#include "sl_test.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

using sonar::Runtime;
using sonar::TickClock;
using sonar::VirtualTime;

namespace {

constexpr sl_rate ntsc{60000, 1001};
constexpr sl_rate ntsc_20hz{20000, 1001};
constexpr uint64_t ms = 1'000'000;

// Long enough for a thread that could run to have run; used only to check that something did not happen.
void settle() { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }

struct Hooks {
    uint64_t ticks[64] = {};
    uint64_t retraces_at_tick[64] = {};
    int tick_count = 0;
    std::atomic<int> blocks{0};
    std::atomic<int> unblocks{0};
    const Runtime* runtime = nullptr;

    static void tick(void* user, const Runtime::Tick& tick) {
        Hooks& self = *static_cast<Hooks*>(user);
        if (self.tick_count < 64) {
            self.ticks[self.tick_count] = tick.index;
            self.retraces_at_tick[self.tick_count] = self.runtime->retrace_count();
            ++self.tick_count;
        }
    }
    static bool block_begin(void* user) {
        ++static_cast<Hooks*>(user)->blocks;
        return true;
    }
    static void block_end(void* user) { ++static_cast<Hooks*>(user)->unblocks; }
};

// Counts the hold around each tick hook, and whether what the tick fired was delivered before it.
struct Holds {
    int depth = 0;
    bool delivered = false;
    int ticks = 0;
    int held_ticks = 0;
    int delivered_ticks = 0;

    static bool begin(void* user) {
        Holds& self = *static_cast<Holds*>(user);
        ++self.depth;
        self.delivered = false;
        return true;
    }
    static void end(void* user) { --static_cast<Holds*>(user)->depth; }
    static void deliver(void* user) { static_cast<Holds*>(user)->delivered = true; }
    static void tick(void* user, const Runtime::Tick&) {
        Holds& self = *static_cast<Holds*>(user);
        ++self.ticks;
        self.held_ticks += self.depth == 1;
        self.delivered_ticks += self.delivered;
    }
};

Runtime::Desc virtual_desc(VirtualTime& time, sl_rate tick_rate = {0, 0}) {
    Runtime::Desc desc;
    desc.tick.rate = tick_rate;
    desc.clock = sonar::virtual_clock(time);
    return desc;
}

// A host clock of the test's own, for paced runs. A sleep moves it to the time asked; a blocking one waits for the
// test to move it there instead, for at most a second, so a run that holds its lock fails instead of hanging.
struct HostClock {
    std::mutex mutex;
    std::condition_variable moved;
    uint64_t ns;
    bool blocking = false;
    bool sleeping = false;
    int sleeps = 0;
    uint64_t longest = 0; // the longest sleep asked for

    explicit HostClock(uint64_t start_ns) : ns(start_ns) {}

    uint64_t now() {
        std::lock_guard lock(mutex);
        return ns;
    }
    void advance(uint64_t by) {
        std::lock_guard lock(mutex);
        ns += by;
        moved.notify_all();
    }
    int sleep_count() {
        std::lock_guard lock(mutex);
        return sleeps;
    }
    // Waits until a blocking sleep has begun, and returns its count.
    int wait_sleeping() {
        std::unique_lock lock(mutex);
        moved.wait(lock, [&] { return sleeping; });
        return sleeps;
    }
    bool is_sleeping() {
        std::lock_guard lock(mutex);
        return sleeping;
    }

    static uint64_t read(void* self) { return static_cast<HostClock*>(self)->now(); }
    static void sleep_until(void* self, uint64_t deadline) {
        HostClock& host = *static_cast<HostClock*>(self);
        std::unique_lock lock(host.mutex);
        ++host.sleeps;
        host.longest = std::max(host.longest, deadline - host.ns);
        if (host.blocking) {
            host.sleeping = true;
            host.moved.notify_all();
            host.moved.wait_for(lock, std::chrono::seconds(1), [&] { return host.ns >= deadline; });
            host.sleeping = false;
        }
        host.ns = std::max(host.ns, deadline);
    }
    sonar::Clock clock() { return {{read, this}, sleep_until, this, false}; }
};

// A paced run's virtual clock that records each jump's deadline with the host's time then.
struct Jumps {
    VirtualTime* time;
    HostClock* host;
    uint64_t deadlines[64] = {};
    uint64_t hosts[64] = {};
    int size = 0;

    static void jump(void* self, uint64_t deadline) {
        Jumps& jumps = *static_cast<Jumps*>(self);
        if (jumps.size < 64) {
            jumps.deadlines[jumps.size] = deadline;
            jumps.hosts[jumps.size] = jumps.host->now();
            ++jumps.size;
        }
        VirtualTime::jump(jumps.time, deadline);
    }
    sonar::Clock clock() { return {time->source(), jump, this, true}; }
};

Runtime::Desc paced_desc(VirtualTime& time, HostClock& host, sl_rate tick_rate = {0, 0}) {
    Runtime::Desc desc = virtual_desc(time, tick_rate);
    desc.paced = true;
    desc.host = host.clock();
    return desc;
}

} // namespace

TEST_CASE("ticks are paced on the rate's exact grid in virtual time") {
    VirtualTime time(5 * ms);
    Runtime runtime;
    Hooks hooks;
    hooks.runtime = &runtime;
    Runtime::Desc desc = virtual_desc(time);
    desc.hooks.tick = Hooks::tick;
    desc.hooks.user = &hooks;
    REQUIRE_EQ(runtime.start(desc), SL_OK);
    CHECK(runtime.running());
    CHECK_EQ(runtime.tick_count(), uint64_t{1});
    CHECK_EQ(runtime.retrace_count(), uint64_t{1});
    REQUIRE_EQ(hooks.tick_count, 1);
    CHECK_EQ(hooks.retraces_at_tick[0], uint64_t{1}); // the tick's first retrace fires before the hook
    CHECK(sl_rate_equal(runtime.rate(), ntsc));

    for (uint64_t k = 1; k <= 10; ++k) {
        Runtime::Tick tick;
        REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
        CHECK_EQ(tick.index, k);
        CHECK_EQ(tick.wall_ns, 5 * ms + sl_rate_time_ns(ntsc, k));
        CHECK_EQ(tick.sim_ns, sl_rate_time_ns(ntsc, k));
        CHECK_EQ(runtime.now(), tick.wall_ns);
        CHECK_EQ(runtime.retrace_count(), k + 1);
    }
    CHECK_EQ(hooks.tick_count, 11);
    CHECK_EQ(hooks.ticks[10], uint64_t{10});
    CHECK_EQ(runtime.current_tick().index, uint64_t{10});
    CHECK_EQ(runtime.alpha(runtime.now()), 0.0);
    CHECK_EQ(hooks.blocks.load(), 0); // the tick thread moves virtual time without blocking

    runtime.stop();
    CHECK(!runtime.running());
    CHECK_EQ(runtime.wait_tick(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(runtime.wait_retrace(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(runtime.rate().num, 0u);
}

TEST_CASE("start rejects invalid rates and a second start") {
    VirtualTime time;
    Runtime runtime;
    Runtime::Desc desc = virtual_desc(time, {1, 0});
    CHECK_EQ(runtime.start(desc), SL_ERROR_INVALID_ARGUMENT);
    desc = virtual_desc(time);
    desc.video_rate = {0, 7};
    CHECK_EQ(runtime.start(desc), SL_ERROR_INVALID_ARGUMENT);
    CHECK(!runtime.running());
    REQUIRE_EQ(runtime.start(virtual_desc(time)), SL_OK);
    CHECK_EQ(runtime.start(virtual_desc(time)), SL_ERROR_ALREADY_INITIALIZED);
    CHECK(!runtime.set_rate({0, 1}));
    runtime.stop();
    runtime.stop();
    // A restart begins at tick 0 again.
    REQUIRE_EQ(runtime.start(virtual_desc(time, {30, 1})), SL_OK);
    CHECK_EQ(runtime.tick_count(), uint64_t{1});
    CHECK_EQ(runtime.current_tick().index, uint64_t{0});
}

TEST_CASE("a retrace-locked rate holds a whole number of retraces per tick") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time, ntsc_20hz)), SL_OK);
    for (uint64_t k = 1; k <= 6; ++k) {
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        CHECK_EQ(runtime.retrace_count(), 3 * k + 1);
    }
    // To 60 Hz from the next tick on: one retrace each.
    REQUIRE(runtime.set_rate(ntsc));
    const uint64_t before = runtime.retrace_count();
    const uint64_t end = runtime.current_tick().sim_end_ns;
    Runtime::Tick tick;
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK_EQ(tick.sim_ns, end);
    CHECK_EQ(runtime.retrace_count(), before + 2 + 1); // the rest of the 20 Hz tick, then the new tick's first
    for (int i = 0; i < 4; ++i) {
        const uint64_t count = runtime.retrace_count();
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        CHECK_EQ(runtime.retrace_count(), count + 1);
    }
}

TEST_CASE("the tick thread's retrace waits keep the ticks moving") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time, ntsc_20hz)), SL_OK);
    // A load screen's loop: retraces only. Retraces 1 and 2 belong to tick 0; retrace 3 begins tick 1.
    for (uint64_t expected = 2; expected <= 10; ++expected) {
        uint64_t count = 0;
        REQUIRE_EQ(runtime.wait_retrace(&count), SL_OK);
        CHECK_EQ(count, expected);
        CHECK_EQ(runtime.tick_count(), (expected - 1) / 3 + 1);
        CHECK_EQ(runtime.now(), sl_rate_time_ns(ntsc, expected - 1));
    }
}

TEST_CASE("another thread's retrace waits never run ahead of the ticks") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time, ntsc_20hz)), SL_OK);
    std::atomic<int> waits{0};
    std::atomic<uint64_t> last{0};
    std::atomic<bool> ahead{false};
    std::thread pad([&] {
        // A pad manager: every retrace, which must never be past the ticks begun.
        while (waits < 12) {
            uint64_t count = 0;
            if (runtime.wait_retrace(&count) != SL_OK)
                return;
            if (count > 3 * runtime.tick_count())
                ahead = true;
            last = count;
            ++waits;
        }
    });
    settle();
    // Nobody drives the ticks, so in virtual time the pad thread waits for the frame thread.
    CHECK_EQ(waits.load(), 0);
    CHECK_EQ(runtime.retrace_count(), uint64_t{1});
    while (waits < 12)
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    pad.join();
    CHECK(!ahead);
    CHECK(last.load() <= runtime.retrace_count());
    CHECK(last.load() >= 13);
}

TEST_CASE("only one thread drives the ticks at a time") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time)), SL_OK);
    runtime.pause();
    CHECK(runtime.paused());
    std::atomic<sl_result> result{SL_ERROR_IO};
    std::thread frame([&] { result = runtime.wait_tick(); });
    settle();
    CHECK_EQ(result.load(), SL_ERROR_IO); // paused: nothing is due
    CHECK_EQ(runtime.wait_tick(), SL_ERROR_BUSY);
    runtime.resume();
    frame.join();
    CHECK_EQ(result.load(), SL_OK);
    CHECK_EQ(runtime.tick_count(), uint64_t{2});
}

TEST_CASE("paused time is excluded from simulation time") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time)), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    runtime.pause();
    time.advance_to(time.now() + 1000 * ms);
    runtime.resume();
    CHECK(!runtime.paused());
    Runtime::Tick tick;
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK_EQ(tick.index, uint64_t{2});
    CHECK_EQ(tick.sim_ns, sl_rate_time_ns(ntsc, 2));
    CHECK_EQ(tick.wall_ns, sl_rate_time_ns(ntsc, 2) + 1000 * ms);
    CHECK_EQ(tick.dropped, 0u);
}

TEST_CASE("after a stall the catch-up limit drops the excess ticks") {
    VirtualTime time;
    Runtime runtime;
    Runtime::Desc desc = virtual_desc(time, {60, 1});
    desc.tick.catch_up_limit = 3;
    REQUIRE_EQ(runtime.start(desc), SL_OK);
    // The game stalls for ten periods.
    time.advance_to(sl_rate_time_ns({60, 1}, 10));
    const uint64_t stalled = time.now();
    Runtime::Tick tick;
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK_EQ(tick.index, uint64_t{1});
    CHECK_EQ(tick.dropped, 7u);
    CHECK_EQ(tick.sim_ns, sl_rate_time_ns({60, 1}, 1));
    for (uint64_t k = 2; k <= 3; ++k) {
        REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
        CHECK_EQ(tick.index, k);
        CHECK_EQ(tick.dropped, 0u);
    }
    CHECK_EQ(time.now(), stalled); // three ticks back to back
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK(time.now() > stalled);
    CHECK_EQ(time.now(), tick.wall_ns);
}

TEST_CASE("stop wakes every wait") {
    VirtualTime time;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(virtual_desc(time)), SL_OK);
    runtime.pause();
    std::atomic<sl_result> tick_result{SL_OK};
    std::atomic<sl_result> retrace_result{SL_OK};
    std::thread frame([&] { tick_result = runtime.wait_tick(); });
    std::thread pad([&] {
        sl_result result = SL_OK;
        while (result == SL_OK)
            result = runtime.wait_retrace();
        retrace_result = result;
    });
    settle();
    runtime.stop();
    frame.join();
    pad.join();
    CHECK_EQ(tick_result.load(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(retrace_result.load(), SL_ERROR_NOT_INITIALIZED);
}

namespace {

struct Callbacks {
    Runtime* runtime = nullptr;
    uint64_t seen[16] = {};
    uint64_t counts[16] = {};
    int size = 0;
    sl_result wait_result = SL_OK;
    bool added = true;
    bool rate_set = true;

    static void record(void* user, uint64_t retrace) {
        Callbacks& self = *static_cast<Callbacks*>(user);
        if (self.size < 16) {
            self.seen[self.size] = retrace;
            self.counts[self.size] = self.runtime->retrace_count();
            ++self.size;
        }
        // Waiting or changing the runtime from a callback fails instead of deadlocking.
        self.wait_result = self.runtime->wait_retrace();
        self.added = self.runtime->add_retrace_callback(record, nullptr);
        self.rate_set = self.runtime->set_rate({30, 1});
    }
};

} // namespace

TEST_CASE("retrace callbacks run on every retrace, after the counter moves") {
    VirtualTime time;
    Runtime runtime;
    CHECK(!runtime.add_retrace_callback(Callbacks::record, nullptr)); // stopped
    REQUIRE_EQ(runtime.start(virtual_desc(time, ntsc_20hz)), SL_OK);
    Callbacks callbacks;
    callbacks.runtime = &runtime;
    REQUIRE(runtime.add_retrace_callback(Callbacks::record, &callbacks));
    CHECK(!runtime.add_retrace_callback(nullptr, nullptr));
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    REQUIRE_EQ(callbacks.size, 3);
    for (int i = 0; i < 3; ++i) {
        CHECK_EQ(callbacks.seen[i], uint64_t(i + 1));
        CHECK_EQ(callbacks.counts[i], uint64_t(i + 2));
    }
    CHECK_EQ(callbacks.wait_result, SL_ERROR_UNSUPPORTED);
    CHECK(!callbacks.added);
    CHECK(!callbacks.rate_set);
    CHECK(sl_rate_equal(runtime.rate(), ntsc_20hz));
    REQUIRE(runtime.remove_retrace_callback(Callbacks::record, &callbacks));
    CHECK(!runtime.remove_retrace_callback(Callbacks::record, &callbacks));
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    CHECK_EQ(callbacks.size, 3);
}

namespace {

// The partition points in order: a tick as -1 - index, a retrace as its index, each with its deadline.
struct Partitions {
    int64_t points[32] = {};
    uint64_t deadlines[32] = {};
    int size = 0;

    void add(int64_t point, uint64_t deadline) {
        if (size < 32) {
            points[size] = point;
            deadlines[size] = deadline;
            ++size;
        }
    }
    static void tick(void* user, const Runtime::Tick& tick) {
        static_cast<Partitions*>(user)->add(-1 - static_cast<int64_t>(tick.index), tick.wall_ns);
    }
    static void retrace(void* user, uint64_t retrace, uint64_t deadline) {
        static_cast<Partitions*>(user)->add(static_cast<int64_t>(retrace), deadline);
    }
};

} // namespace

TEST_CASE("with a virtual clock the tick hook runs held, after the tick's retrace is delivered") {
    VirtualTime time;
    Runtime runtime;
    Holds holds;
    Runtime::Desc desc = virtual_desc(time, ntsc_20hz);
    desc.hooks.hold_begin = Holds::begin;
    desc.hooks.hold_end = Holds::end;
    desc.hooks.fixed_point = Holds::deliver;
    desc.hooks.tick = Holds::tick;
    desc.hooks.user = &holds;
    REQUIRE_EQ(runtime.start(desc), SL_OK); // tick 0 begins outside any wait, so it takes a hold of its own
    for (int i = 0; i < 3; ++i)
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    // A wait that returns at a retrace inside a tick ends its fixed point before the next tick begins.
    uint64_t count = 0;
    REQUIRE_EQ(runtime.wait_retrace(&count), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    CHECK_EQ(holds.ticks, 5);
    CHECK_EQ(holds.held_ticks, 5);
    CHECK_EQ(holds.delivered_ticks, 5);
    CHECK_EQ(holds.depth, 0);
    runtime.stop();
}

TEST_CASE("input partitions interleave ticks and retraces in order") {
    VirtualTime time;
    Runtime runtime;
    Partitions partitions;
    Runtime::Desc desc = virtual_desc(time, ntsc_20hz);
    desc.hooks.tick_locked = Partitions::tick;
    desc.hooks.retrace = Partitions::retrace;
    desc.hooks.user = &partitions;
    REQUIRE_EQ(runtime.start(desc), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    const int64_t expected[] = {-1, 0, 1, 2, -2, 3, 4, 5, -3, 6};
    REQUIRE_EQ(partitions.size, 10);
    for (int i = 0; i < 10; ++i) {
        CHECK_EQ(partitions.points[i], expected[i]);
        // A tick's deadline is its first retrace's.
        const uint64_t retrace =
            expected[i] < 0 ? static_cast<uint64_t>(-1 - expected[i]) * 3 : static_cast<uint64_t>(expected[i]);
        CHECK_EQ(partitions.deadlines[i], sl_rate_time_ns(ntsc, retrace));
    }
}

TEST_CASE("a paced run's virtual time is the unpaced run's") {
    Partitions runs[2];
    uint64_t ends[2] = {};
    for (int paced = 0; paced < 2; ++paced) {
        VirtualTime time;
        HostClock host(7000 * ms);
        Runtime runtime;
        Runtime::Desc desc = paced_desc(time, host, ntsc_20hz);
        desc.paced = paced != 0;
        desc.hooks.tick_locked = Partitions::tick;
        desc.hooks.retrace = Partitions::retrace;
        desc.hooks.user = &runs[paced];
        REQUIRE_EQ(runtime.start(desc), SL_OK);
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        REQUIRE_EQ(runtime.wait_retrace(), SL_OK);
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        ends[paced] = time.now();
        if (paced)
            CHECK(host.sleep_count() > 0);
        else
            CHECK_EQ(host.sleep_count(), 0);
        runtime.stop();
    }
    REQUIRE_EQ(runs[0].size, 14);
    REQUIRE_EQ(runs[1].size, runs[0].size);
    for (int i = 0; i < runs[0].size; ++i) {
        CHECK_EQ(runs[1].points[i], runs[0].points[i]);
        CHECK_EQ(runs[1].deadlines[i], runs[0].deadlines[i]);
    }
    CHECK_EQ(ends[1], ends[0]);
}

TEST_CASE("a paced run moves time no earlier than its schedule") {
    VirtualTime time(5 * ms);
    HostClock host(1000 * ms);
    Jumps jumps{&time, &host};
    Runtime runtime;
    Runtime::Desc desc = paced_desc(time, host, ntsc_20hz);
    desc.clock = jumps.clock();
    REQUIRE_EQ(runtime.start(desc), SL_OK);
    const uint64_t offset = 995 * ms;
    for (int i = 0; i < 3; ++i) {
        REQUIRE_EQ(runtime.wait_tick(), SL_OK);
        REQUIRE_EQ(runtime.wait_retrace(), SL_OK);
    }
    REQUIRE_EQ(jumps.size, 10);
    // The host's sleeps here end on time, so every jump is on the schedule exactly.
    for (int i = 0; i < jumps.size; ++i)
        CHECK_EQ(jumps.hosts[i], jumps.deadlines[i] + offset);
    CHECK_EQ(host.now(), time.now() + offset);
    CHECK(host.longest <= sl_rate_period_ns(ntsc));
    runtime.stop();
}

TEST_CASE("a paced run more than a period late moves its schedule") {
    VirtualTime time;
    HostClock host(1000 * ms);
    Runtime runtime;
    REQUIRE_EQ(runtime.start(paced_desc(time, host)), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    const uint64_t offset = 1000 * ms;
    REQUIRE_EQ(host.now() - time.now(), offset);
    const uint64_t period = sl_rate_period_ns(ntsc);

    // Half a period late: the jump comes at once, and the next tick keeps the schedule.
    host.advance(period + period / 2);
    int sleeps = host.sleep_count();
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    CHECK_EQ(host.sleep_count(), sleeps);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    CHECK_EQ(host.now() - time.now(), offset);

    // Three periods late: the jump comes at once, and the schedule moves to it.
    host.advance(4 * period);
    sleeps = host.sleep_count();
    const uint64_t late = host.now();
    Runtime::Tick tick;
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK_EQ(host.sleep_count(), sleeps);
    const uint64_t moved = late - tick.wall_ns;
    CHECK(moved > offset + 2 * period);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    CHECK_EQ(host.now() - time.now(), moved);
    runtime.stop();
}

TEST_CASE("resume sets a paced run's schedule again") {
    VirtualTime time;
    HostClock host(1000 * ms);
    Runtime runtime;
    REQUIRE_EQ(runtime.start(paced_desc(time, host)), SL_OK);
    REQUIRE_EQ(runtime.wait_tick(), SL_OK);
    runtime.pause();
    host.advance(1000 * ms);
    const uint64_t resumed = host.now();
    const uint64_t at = time.now();
    runtime.resume();
    Runtime::Tick tick;
    REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
    CHECK_EQ(tick.index, uint64_t{2});
    CHECK(host.sleep_count() > 0);
    CHECK_EQ(host.now(), resumed + (tick.wall_ns - at));
    runtime.stop();
}

TEST_CASE("a paced wait leaves the runtime free") {
    VirtualTime time;
    HostClock host(1000 * ms);
    host.blocking = true;
    Runtime runtime;
    REQUIRE_EQ(runtime.start(paced_desc(time, host)), SL_OK);
    std::atomic<sl_result> result{SL_OK};
    std::thread frame([&] {
        sl_result waited = SL_OK;
        while (waited == SL_OK)
            waited = runtime.wait_tick();
        result = waited;
    });
    const int sleep = host.wait_sleeping();
    // The tick thread sleeps on the host without the lock, so these return within its sleep.
    CHECK_EQ(runtime.current_tick().index, uint64_t{0});
    CHECK(runtime.alpha(time.now()) >= 0.0);
    runtime.pause();
    CHECK(runtime.paused());
    runtime.resume();
    CHECK(!runtime.paused());
    CHECK(host.is_sleeping());
    CHECK_EQ(host.sleep_count(), sleep);
    // stop waits for the sleep, at most one retrace period of the host's.
    std::thread stopper([&] { runtime.stop(); });
    settle();
    host.advance(sl_rate_period_ns(ntsc));
    stopper.join();
    frame.join();
    CHECK_EQ(result.load(), SL_ERROR_NOT_INITIALIZED);
    CHECK(host.longest <= sl_rate_period_ns(ntsc));
}

TEST_CASE("host time paces ticks and blocks around every sleep") {
    Runtime runtime;
    Hooks hooks;
    hooks.runtime = &runtime;
    Runtime::Desc desc;
    desc.tick.rate = {500, 1};
    desc.video_rate = {1000, 1};
    desc.hooks.tick = Hooks::tick;
    desc.hooks.block_begin = Hooks::block_begin;
    desc.hooks.block_end = Hooks::block_end;
    desc.hooks.user = &hooks;
    REQUIRE_EQ(runtime.start(desc), SL_OK);
    for (int i = 0; i < 5; ++i) {
        Runtime::Tick tick;
        REQUIRE_EQ(runtime.wait_tick(&tick), SL_OK);
        CHECK(runtime.now() >= tick.wall_ns);
    }
    CHECK_EQ(hooks.tick_count, 6);
    uint64_t count = 0;
    REQUIRE_EQ(runtime.wait_retrace(&count), SL_OK);
    CHECK(count >= 12);
    runtime.stop();
    CHECK(hooks.blocks.load() > 0);
    CHECK_EQ(hooks.blocks.load(), hooks.unblocks.load());
    // If tick 5 begins a retrace period late, its second retrace fires inside begin_tick() and wait_retrace() begins
    // tick 6 for the next retrace.
    CHECK_EQ(hooks.tick_count, static_cast<int>(runtime.tick_count()));
    CHECK(hooks.tick_count <= 7);
}

TEST_CASE("the C API runs the tick boundary's work") {
    CHECK_EQ(sl_runtime_start(nullptr), SL_ERROR_NOT_INITIALIZED);
    sl_init_desc init{};
    init.log_level = SL_LOG_OFF;
    REQUIRE_EQ(sl_init(&init), SL_OK);

    sl_setting_desc setting{};
    setting.key = "port.test.mode";
    setting.type = SL_SETTING_INT;
    setting.apply = SL_SETTING_APPLY_TICK;
    setting.max_int = 9;
    sl_setting mode{};
    REQUIRE_EQ(sl_settings_register(&setting, &mode), SL_OK);

    sl_runtime_desc desc{};
    desc.deterministic = 1;
    desc.tick_rate = {1, 0};
    CHECK_EQ(sl_runtime_start(&desc), SL_ERROR_INVALID_ARGUMENT);
    desc.tick_rate = {};
    REQUIRE_EQ(sl_runtime_start(&desc), SL_OK);
    CHECK(sl_runtime_is_running());
    CHECK_EQ(sl_runtime_start(&desc), SL_ERROR_ALREADY_INITIALIZED);
    CHECK_EQ(sl_runtime_time_ns(), uint64_t{0});
    REQUIRE_EQ(sl_clock_set_retraces_per_tick(3), SL_OK);
    CHECK(sl_rate_equal(sl_clock_get_rate(), ntsc_20hz));
    CHECK(sl_rate_equal(sl_clock_get_video_rate(), ntsc));
    CHECK_EQ(sl_clock_set_retraces_per_tick(0), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_clock_set_rate({0, 0}), SL_ERROR_INVALID_ARGUMENT);

    REQUIRE_EQ(sl_settings_set_int(mode, 4), SL_OK);
    CHECK_EQ(sl_settings_get_int(mode), int64_t{0});
    sl_tick_info info{};
    REQUIRE_EQ(sl_tick_wait(&info), SL_OK);
    CHECK_EQ(sl_settings_get_int(mode), int64_t{4});
    CHECK_EQ(info.index, uint64_t{1});
    CHECK_EQ(info.deadline_ns, sl_rate_time_ns(ntsc, 1)); // tick 0 ran at 60 Hz; the change took effect after it
    CHECK_EQ(info.elapsed_ns, sl_rate_time_ns(ntsc, 1));
    CHECK(sl_rate_equal(info.rate, ntsc_20hz));
    REQUIRE_EQ(sl_tick_wait(&info), SL_OK);
    CHECK_EQ(sl_tick_count(), uint64_t{3});
    CHECK_EQ(sl_retrace_count(), uint64_t{5});
    uint64_t count = 0;
    REQUIRE_EQ(sl_retrace_wait(&count), SL_OK);
    CHECK_EQ(count, uint64_t{6});
    // Retraces after the rate change are phased from the 20 Hz segment's start.
    CHECK_EQ(sl_runtime_time_ns(), sl_rate_time_ns(ntsc, 1) + sl_rate_time_ns(ntsc, 4));

    CHECK_EQ(sl_retrace_add_callback(nullptr, nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_retrace_remove_callback(+[](void*, uint64_t) {}, nullptr), SL_ERROR_NOT_FOUND);
    sl_clock_pause();
    CHECK(sl_clock_is_paused());
    sl_clock_resume();

    // Shutting the library down stops the runtime.
    sl_shutdown();
    CHECK(!sl_runtime_is_running());
    CHECK_EQ(sl_tick_wait(nullptr), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_runtime_time_ns(), uint64_t{0});
}

TEST_CASE("the C API refuses paced without deterministic") {
    sl_init_desc init{};
    init.log_level = SL_LOG_OFF;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_runtime_desc desc{};
    desc.paced = 1;
    CHECK_EQ(sl_runtime_start(&desc), SL_ERROR_INVALID_ARGUMENT);
    CHECK(!sl_runtime_is_running());
    desc.deterministic = 1;
    REQUIRE_EQ(sl_runtime_start(&desc), SL_OK);
    CHECK_EQ(sl_runtime_time_ns(), uint64_t{0});
    sl_shutdown();
}
