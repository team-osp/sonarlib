// SPDX-License-Identifier: GPL-3.0-or-later
// The input module, driven by the synthetic backend (input/synthetic_backend.hpp): partitioning against tick and
// retrace deadlines, display-rate independence, bindings, ports, rumble, recording and replay, the main-to-game
// handoff across threads, and steady-state allocation, on Input directly; and the C API over the library's instance:
// its lifetime, and the runtime's hooks.
#include "fs_test_util.hpp"
#include "input/synthetic_backend.hpp"
#include "os/retrace_clock.hpp"
#include "runtime/tick_clock.hpp"

#include <sonar/dev/alloc.h>
#include <sonar/base/vector.hpp>
#include <sonar/save.h>
#include <sonar/input.h>
#include <sonar/dev/input_script.h>
#include <sonar/runtime.h>
#include <sonar/settings.h>

#include "sl_test.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

using namespace sonar;
using namespace sonar::input;

// CHECK with what the case was doing, for checks in loops.
#define CHECK_AT(expr, context)                                                                                        \
    ((expr) ? (void)0 : ::sonar::test::fail(__FILE__, __LINE__, (std::string(#expr) + ": " + (context)).c_str()))

extern "C" int sl_test_input_c(void);

namespace {

constexpr uint64_t ms = 1000000;
constexpr uint64_t gc_a = SL_INPUT_GC_BUTTON_A;
constexpr uint64_t gc_b = SL_INPUT_GC_BUTTON_B;

bool same(const sl_input_state& a, const sl_input_state& b) {
    if (a.connected != b.connected || a.profile != b.profile || a.axis_count != b.axis_count ||
        a.buttons != b.buttons || a.pressed != b.pressed || a.released != b.released)
        return false;
    for (uint32_t i = 0; i < SL_INPUT_MAX_AXES; ++i)
        if (a.axes[i] != b.axes[i])
            return false;
    return true;
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier: holds alignas(64) Input
#endif
struct Rig {
    SyntheticBackend backend;
    Input in;

    explicit Rig(sl_input_desc desc = {}) {
        desc.backend = backend.backend();
        REQUIRE_EQ(in.init(&desc), SL_OK);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    sl_input_device add(uint64_t t, sl_input_device_kind kind = SL_INPUT_DEVICE_GAMEPAD, uint64_t persistent_id = 0,
                        uint32_t caps = 0) {
        sl_input_device_desc desc{};
        desc.kind = kind;
        desc.caps = caps;
        desc.backend_id = persistent_id + 500;
        desc.persistent_id = persistent_id;
        const sl_input_device d = in.device_add(&desc, t);
        REQUIRE(d.id != 0);
        return d;
    }
    void raw(sl_input_device d, uint64_t t, sl_input_event_type type, uint16_t code, int32_t value) {
        const sl_input_event e{t, static_cast<uint16_t>(type), code, value};
        REQUIRE_EQ(in.device_event(d, &e), SL_OK);
    }
    void button(sl_input_device d, uint64_t t, uint16_t code, bool down) {
        raw(d, t, SL_INPUT_EVENT_GAMEPAD_BUTTON, code, down ? 1 : 0);
    }
    void axis(sl_input_device d, uint64_t t, uint16_t code, int32_t value) {
        raw(d, t, SL_INPUT_EVENT_GAMEPAD_AXIS, code, value);
    }
    void key(sl_input_device d, uint64_t t, uint16_t code, bool down) {
        raw(d, t, SL_INPUT_EVENT_KEY, code, down ? 1 : 0);
    }
    sl_input_state read(uint32_t port, sl_input_view view) const {
        sl_input_state s{};
        CHECK_EQ(in.read(port, view, &s), SL_OK);
        return s;
    }
    sl_input_state tick(uint32_t port = 0) const { return read(port, SL_INPUT_VIEW_TICK); }
    sl_input_state retrace(uint32_t port = 0) const { return read(port, SL_INPUT_VIEW_RETRACE); }
    sl_input_gc_pad pad(uint32_t port = 0, sl_input_view view = SL_INPUT_VIEW_TICK) const {
        sl_input_gc_pad p{};
        CHECK_EQ(in.gc_read(port, view, &p), SL_OK);
        return p;
    }
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// ---- A runtime loop: tick clock, retrace clock, input, synthetic backend --------------------------------------

struct Snapshots {
    Vector<sl_input_state> ticks;    // port 0 tick view after each tick began
    Vector<sl_input_state> retraces; // port 0 retrace view after each retrace began
    Vector<uint8_t> order;           // 0 tick, 1 retrace, in call order
};

struct Loop {
    Input* in;
    SyntheticBackend* backend;
    TickClock ticks;
    RetraceClock retraces;
    Snapshots* out;
    // Starts recording from inside this retrace's callback (UINT64_MAX: never).
    uint64_t record_at_retrace = UINT64_MAX;
    sl_input_record_desc record = {};

    Loop(Input* input, SyntheticBackend* b, sl_rate tick_rate, Snapshots* snapshots)
        : in(input), backend(b), ticks(TickClock::Desc{tick_rate, TickClock::Mode::fixed, 1000, 0}, 0),
          retraces(RetraceClock::ntsc, RetraceClock::Mode::real_time), out(snapshots) {
        REQUIRE(retraces.add_callback(&Loop::on_retrace, this));
    }

    static void on_retrace(void* user, uint64_t retrace) {
        auto* self = static_cast<Loop*>(user);
        self->in->begin_retrace(self->retraces.deadline(retrace));
        sl_input_state s{};
        (void)self->in->read(0, SL_INPUT_VIEW_RETRACE, &s);
        if (self->out) {
            CHECK(self->out->retraces.push_back(s));
            CHECK(self->out->order.push_back(1));
        }
        if (retrace == self->record_at_retrace)
            CHECK_EQ(self->in->record_start(&self->record), SL_OK);
    }

    // One iteration of the main loop at wall time `now`.
    void step(uint64_t now) {
        if (backend)
            backend->pump(*in, now);
        TickClock::Tick tick;
        while (ticks.begin_tick(now, &tick)) {
            retraces.begin_tick(retrace_span(tick));
            in->begin_tick(tick.wall_ns);
            sl_input_state s{};
            (void)in->read(0, SL_INPUT_VIEW_TICK, &s);
            if (out) {
                CHECK(out->ticks.push_back(s));
                CHECK(out->order.push_back(0));
            }
        }
        retraces.poll(now);
    }
};

// A deterministic script: one gamepad, button taps (some shorter than a retrace), stick sweeps and trigger pulls
// at times unrelated to any frame grid.
void build_script(SyntheticBackend& b, uint64_t end) {
    REQUIRE(b.add(3 * ms + 17, 0, SL_INPUT_DEVICE_GAMEPAD, 0, 42));
    uint64_t t = 7 * ms + 123;
    uint32_t seed = 12345;
    auto next = [&](uint32_t mod) {
        seed = seed * 1103515245u + 12345u;
        return (seed >> 8) % mod;
    };
    while (t < end) {
        const uint32_t what = next(5);
        const uint16_t code = static_cast<uint16_t>(next(4)); // south, east, west, north
        if (what == 0) {
            REQUIRE(b.button(t, 0, code, true));
            t += 1 + next(3 * ms); // often within one retrace
            REQUIRE(b.button(t, 0, code, false));
        } else if (what == 1) {
            REQUIRE(b.button(t, 0, code, true));
        } else if (what == 2) {
            REQUIRE(b.button(t, 0, code, false));
        } else if (what == 3) {
            REQUIRE(b.axis(t, 0, SL_INPUT_GAMEPAD_LEFT_X, static_cast<int32_t>(next(65535)) - 32767));
            REQUIRE(b.axis(t + 1, 0, SL_INPUT_GAMEPAD_LEFT_Y, static_cast<int32_t>(next(65535)) - 32767));
            t += 1;
        } else {
            REQUIRE(b.axis(t, 0, SL_INPUT_GAMEPAD_RIGHT_TRIGGER, static_cast<int32_t>(next(32768))));
        }
        t += 1 + next(25 * ms);
    }
}

// Runs the script with the given present cadence: `interval(i)` is the wall time between iterations.
template <class Interval>
void run(sl_rate tick_rate, uint64_t end, Interval interval, Snapshots& out) {
    Rig rig;
    build_script(rig.backend, end);
    Loop loop(&rig.in, &rig.backend, tick_rate, &out);
    uint64_t now = 0;
    for (uint32_t i = 0; now <= end; ++i) {
        loop.step(now);
        now += interval(i);
    }
    loop.step(end + 200 * ms);
}

} // namespace

TEST_CASE("input headers compile and work as C") { CHECK_EQ(sl_test_input_c(), 0); }

TEST_CASE("init validates its descriptor") {
    sl_input_desc desc{};
    desc.port_count = 9;
    CHECK_EQ(Input{}.init(&desc), SL_ERROR_INVALID_ARGUMENT);
    desc = {};
    desc.keyboard_port = 4;
    CHECK_EQ(Input{}.init(&desc), SL_ERROR_INVALID_ARGUMENT);
    desc = {};
    desc.event_capacity = (1u << 20) + 1;
    CHECK_EQ(Input{}.init(&desc), SL_ERROR_INVALID_ARGUMENT);
    // An unknown profile (a value C can store, but C++ cannot) is checked in input_c.c.

    // Before init, nothing reads or begins.
    Input in;
    sl_input_state s{};
    CHECK_EQ(in.read(0, SL_INPUT_VIEW_TICK, &s), SL_ERROR_INVALID_ARGUMENT);
    in.begin_tick(10);
    in.begin_retrace(10);
    REQUIRE_EQ(in.init(nullptr), SL_OK);
    CHECK_EQ(in.init(nullptr), SL_ERROR_ALREADY_INITIALIZED);
    CHECK_EQ(in.port_count(), 4u);
    CHECK_EQ(in.read(3, SL_INPUT_VIEW_TICK, &s), SL_OK);
    CHECK_EQ(s.connected, uint8_t{0});
    CHECK_EQ(s.profile, uint8_t{SL_INPUT_PROFILE_GAMECUBE});
    CHECK_EQ(s.axis_count, uint8_t{SL_INPUT_GC_AXIS_COUNT});
    CHECK_EQ(in.read(4, SL_INPUT_VIEW_TICK, &s), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("the library's input starts after sl_init and stops with sl_shutdown") {
    // Stopped: calls fail or return nothing, and the runtime's hooks do nothing.
    sl_input_desc desc{};
    CHECK_EQ(sl_input_init(&desc), SL_ERROR_NOT_INITIALIZED);
    CHECK(!sl_input_is_initialized());
    sl_input_state s{};
    s.connected = 1;
    CHECK_EQ(sl_input_read(0, SL_INPUT_VIEW_TICK, &s), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(s.connected, uint8_t{0});
    const sl_input_device_desc gamepad{.kind = SL_INPUT_DEVICE_GAMEPAD,
                                       .caps = SL_INPUT_DEVICE_CAN_RUMBLE,
                                       .backend_id = 77,
                                       .persistent_id = 0,
                                       .name = nullptr,
                                       .product = nullptr,
                                       .controller_type = SL_INPUT_CONTROLLER_UNKNOWN};
    CHECK_EQ(sl_input_device_add(&gamepad, 0).id, 0u);
    CHECK_EQ(sl_input_device_get_port(sl_input_device{1}), SL_INPUT_PORT_NONE);
    CHECK_EQ(sl_input_port_count(), 0u);
    CHECK_EQ(sl_input_rumble(0, SL_INPUT_RUMBLE_START), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_record_stop(), SL_ERROR_NOT_INITIALIZED);
    CHECK(!sl_input_replay_is_active());
    CHECK(sl_input_default_bindings(SL_INPUT_PROFILE_GAMECUBE, nullptr, 0) > 0); // data: no module needed
    sl_input_update();
    sl_input_begin_tick(1);
    input_begin_tick(1);
    input_begin_retrace(1);
    input_shutdown();

    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    desc.port_count = 9;
    CHECK_EQ(sl_input_init(&desc), SL_ERROR_INVALID_ARGUMENT);
    CHECK(!sl_input_is_initialized());
    SyntheticBackend backend;
    desc.port_count = 2;
    desc.backend = backend.backend();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    CHECK_EQ(sl_input_init(&desc), SL_ERROR_ALREADY_INITIALIZED);
    CHECK(sl_input_is_initialized());
    CHECK_EQ(sl_input_port_count(), 2u);

    // The synthetic backend through the C API; the runtime's hooks begin partitions.
    REQUIRE(backend.add(1, 0, SL_INPUT_DEVICE_GAMEPAD, SL_INPUT_DEVICE_CAN_RUMBLE, 5));
    REQUIRE(backend.button(4, 0, SL_INPUT_GAMEPAD_SOUTH, true));
    REQUIRE(backend.button(12, 0, SL_INPUT_GAMEPAD_WEST, true));
    CHECK_EQ(backend.pump(20), 3u);
    input_begin_retrace(5);
    input_begin_tick(10);
    input_begin_retrace(10);
    sl_input_gc_pad pad{};
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_RETRACE, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    CHECK_EQ(pad.pressed, uint16_t{0}); // the retrace at 5 published the press
    sl_input_begin_retrace(12);
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_RETRACE, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{SL_INPUT_GC_BUTTON_A | SL_INPUT_GC_BUTTON_B});
    CHECK(sl_input_port_is_connected(0, SL_INPUT_VIEW_TICK));
    CHECK(!sl_input_port_is_connected(1, SL_INPUT_VIEW_TICK));

    // Rumble runs until shutdown, which stops it.
    CHECK_EQ(sl_input_rumble(0, SL_INPUT_RUMBLE_START), SL_OK);
    sl_input_update();
    REQUIRE_EQ(backend.rumble_call_count(), 1u);
    CHECK_EQ(backend.rumble_calls()[0].intensity, 1.0f);
    sl_shutdown();
    CHECK(!sl_input_is_initialized());
    REQUIRE_EQ(backend.rumble_call_count(), 2u);
    CHECK_EQ(backend.rumble_calls()[1].intensity, 0.0f);
    CHECK_EQ(backend.rumble_calls()[1].backend_id, uint64_t{1000});
    CHECK_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &pad), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_device_remove(backend.device(0), 30), SL_ERROR_NOT_INITIALIZED);

    // It starts again, fresh, and stops on its own.
    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    CHECK_EQ(sl_input_port_count(), 4u);
    CHECK(!sl_input_port_is_connected(0, SL_INPUT_VIEW_TICK));
    sl_input_shutdown();
    sl_input_shutdown();
    CHECK(!sl_input_is_initialized());
    sl_shutdown();
}

TEST_CASE("sonar.input.rumble sets every port's rumble strength") {
    CHECK_EQ(sl_input_settings_bind(), SL_ERROR_NOT_INITIALIZED);
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    // Bound before sl_input_init: refused, and nothing registered.
    CHECK_EQ(sl_input_settings_bind(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_settings_find("sonar.input.rumble").id, 0u);

    SyntheticBackend backend;
    sl_input_desc desc{};
    desc.port_count = 2;
    desc.backend = backend.backend();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    const sl_setting rumble = sl_settings_find("sonar.input.rumble");
    REQUIRE(rumble.id != 0);
    CHECK_EQ(sl_settings_get_int(rumble), int64_t{100});
    CHECK_EQ(sl_input_port_get_rumble_strength(0), 1.0f);
    REQUIRE_EQ(sl_settings_set_int(rumble, 40), SL_OK);
    CHECK_EQ(sl_input_port_get_rumble_strength(0), 0.4f);
    CHECK_EQ(sl_input_port_get_rumble_strength(1), 0.4f);
    CHECK_EQ(sl_settings_set_int(rumble, 101), SL_ERROR_INVALID_ARGUMENT);

    // The game's rumble runs at 40; a change to 0 stops it at the next update. The pad takes port 0 as it comes.
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);
    REQUIRE(backend.add(1, 0, SL_INPUT_DEVICE_GAMEPAD, SL_INPUT_DEVICE_CAN_RUMBLE, 5));
    CHECK_EQ(backend.pump(2), 1u);
    CHECK_EQ(sl_input_rumble(0, SL_INPUT_RUMBLE_START), SL_OK);
    sl_input_update();
    REQUIRE_EQ(backend.rumble_call_count(), 1u);
    CHECK_EQ(backend.rumble_calls()[0].intensity, 0.4f);
    REQUIRE_EQ(sl_settings_set_int(rumble, 0), SL_OK);
    CHECK_EQ(backend.rumble_call_count(), 1u);
    sl_input_update();
    REQUIRE_EQ(backend.rumble_call_count(), 2u);
    CHECK_EQ(backend.rumble_calls()[1].intensity, 0.0f);

    // A change on another thread sets the strengths there, while the main thread's updates read them: each port's
    // strength is an atomic, so an update reads the old value or the new one. The next update after it takes 70.
    sl_result changed = SL_ERROR_BUSY;
    std::thread other([&] { changed = sl_settings_set_int(rumble, 70); });
    for (int i = 0; i < 1000; ++i)
        sl_input_update();
    other.join();
    CHECK_EQ(changed, SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_port_get_rumble_strength(0), 0.7f);
    CHECK_EQ(sl_input_port_get_rumble_strength(1), 0.7f);
    REQUIRE_EQ(backend.rumble_call_count(), 3u);
    CHECK_EQ(backend.rumble_calls()[2].intensity, 0.7f);

    // A restarted input starts every port at full strength; binding again sets them from the setting.
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    CHECK_EQ(sl_input_port_get_rumble_strength(0), 1.0f);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    CHECK_EQ(sl_input_port_get_rumble_strength(0), 0.7f);
    CHECK_EQ(sl_input_port_get_rumble_strength(1), 0.7f);
    sl_shutdown();
}

TEST_CASE("sonar.input.seats sets the seating, and a device script keeps its own") {
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    CHECK_EQ(sl_input_set_seating(SL_INPUT_SEATING_PRESS, 0), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PLUG);
    CHECK_EQ(sl_input_port_swap(0, 1, 0), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_device_set_port(sl_input_device{1}, 0, 0), SL_ERROR_NOT_INITIALIZED);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PLUG);
    const int unknown = 9;
    sl_input_seating bad;
    std::memcpy(&bad, &unknown, sizeof bad);
    CHECK_EQ(sl_input_set_seating(bad, 0), SL_ERROR_INVALID_ARGUMENT);

    // Bound, the setting's shared holds at once on desktop, before any device joins.
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    const sl_setting seats = sl_settings_find("sonar.input.seats");
    REQUIRE(seats.id != 0);
    CHECK_EQ(sl_settings_get_choice(seats), 0u);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_SHARED);
    // A change on another thread holds from the next update.
    sl_result changed = SL_ERROR_BUSY;
    std::thread other([&] { changed = sl_settings_set_text(seats, "plug"); });
    other.join();
    CHECK_EQ(changed, SL_OK);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_SHARED);
    sl_input_update();
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PLUG);
    REQUIRE_EQ(sl_settings_set_text(seats, "press"), SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PRESS);
    REQUIRE_EQ(sl_settings_set_text(seats, "shared"), SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_SHARED);

    // A script without a seats line seats by plug, whatever the setting says, before and after a bind.
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    const char plain[] = "0 0 add gamepad\n";
    const sl_input_script_desc plain_script{plain, sizeof plain - 1, {}};
    REQUIRE_EQ(sl_input_script_load(&plain_script, nullptr), SL_OK);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PLUG);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PLUG);
    CHECK_EQ(sl_input_port_device_count(0), 1u);

    // A script's `seats press`: the second pad's Start makes it player 1, the first's player 2.
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    const char pressed[] = "seats press\n"
                           "0 0 add gamepad\n"
                           "0 1 add gamepad\n"
                           "2 1 press start\n"
                           "4 0 press start\n";
    const sl_input_script_desc pressed_script{pressed, sizeof pressed - 1, {}};
    REQUIRE_EQ(sl_input_script_load(&pressed_script, nullptr), SL_OK);
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PRESS);
    sl_input_device list[2];
    REQUIRE_EQ(sl_input_device_list(list, 2), 2u);
    CHECK_EQ(sl_input_device_get_port(list[0]), 1u);
    CHECK_EQ(sl_input_device_get_port(list[1]), 0u);
    REQUIRE_EQ(sl_settings_set_text(seats, "plug"), SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_PRESS);
    // The players change places through the library's calls.
    CHECK_EQ(sl_input_port_swap(0, 1, 0), SL_OK);
    CHECK_EQ(sl_input_device_get_port(list[0]), 0u);
    CHECK_EQ(sl_input_device_set_port(list[1], 3, 0), SL_OK);
    CHECK_EQ(sl_input_device_get_port(list[1]), 3u);
    sl_shutdown();
}

TEST_CASE("a port's stick and trigger settings, through the library's calls") {
    sl_input_stick_settings stick{};
    sl_input_trigger_settings trigger{};
    CHECK_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, &stick), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_port_set_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger, 0), SL_ERROR_NOT_INITIALIZED);
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_input_desc desc{};
    desc.port_count = 2;
    desc.keyboard_port = SL_INPUT_PORT_NONE;
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);

    // The GameCube's defaults.
    REQUIRE_EQ(sl_input_port_get_stick(1, SL_INPUT_GC_STICK_C, &stick), SL_OK);
    CHECK_EQ(stick.struct_size, uint32_t{sizeof stick});
    CHECK_EQ(stick.deadzone, 0.08f);
    CHECK_EQ(stick.saturation, 0.95f);
    CHECK_EQ(stick.octagonal_gate, 0);
    CHECK_EQ(stick.origin_x, 0);
    REQUIRE_EQ(sl_input_port_get_trigger(1, SL_INPUT_GC_TRIGGER_L, &trigger), SL_OK);
    CHECK_EQ(trigger.deadzone, 0.03f);
    CHECK_EQ(trigger.saturation, 0.95f);
    CHECK_EQ(trigger.click, 1.0f);

    // A half deflection and a half pull, then a saturation of a half and a click at a half: a full stick, and R.
    const sl_input_device_desc gamepad{.kind = SL_INPUT_DEVICE_GAMEPAD,
                                       .caps = 0,
                                       .backend_id = 1,
                                       .persistent_id = 1,
                                       .name = nullptr,
                                       .product = nullptr,
                                       .controller_type = SL_INPUT_CONTROLLER_UNKNOWN};
    const sl_input_device pad = sl_input_device_add(&gamepad, 0);
    REQUIRE_EQ(sl_input_device_get_port(pad), 0u);
    const sl_input_event tilt{1, SL_INPUT_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, 16384};
    const sl_input_event pull{2, SL_INPUT_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_RIGHT_TRIGGER, 16384};
    REQUIRE_EQ(sl_input_device_event(pad, &tilt), SL_OK);
    REQUIRE_EQ(sl_input_device_event(pad, &pull), SL_OK);
    sl_input_update();
    input_begin_tick(10);
    sl_input_gc_pad before{};
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &before), SL_OK);
    CHECK(before.stick_x > 0);
    CHECK(before.stick_x < 101);
    CHECK_EQ(before.buttons & SL_INPUT_GC_BUTTON_R, 0u);

    REQUIRE_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, &stick), SL_OK);
    stick.saturation = 0.5f;
    REQUIRE_EQ(sl_input_port_set_stick(0, SL_INPUT_GC_STICK_MAIN, &stick, 11), SL_OK);
    REQUIRE_EQ(sl_input_port_get_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger), SL_OK);
    trigger.click = 0.4f;
    REQUIRE_EQ(sl_input_port_set_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger, 12), SL_OK);
    sl_input_update();
    input_begin_tick(20);
    sl_input_gc_pad after{};
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &after), SL_OK);
    CHECK_EQ(after.stick_x, 101);
    CHECK_EQ(after.buttons & SL_INPUT_GC_BUTTON_R, SL_INPUT_GC_BUTTON_R);
    sl_input_stick_settings back{};
    REQUIRE_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, &back), SL_OK);
    CHECK_EQ(back.saturation, 0.5f);
    CHECK_EQ(sl_input_port_get_stick(1, SL_INPUT_GC_STICK_MAIN, &back), SL_OK);
    CHECK_EQ(back.saturation, 0.95f); // the other port's own

    // Refused, and nothing changed.
    stick.saturation = stick.deadzone;
    CHECK_EQ(sl_input_port_set_stick(0, SL_INPUT_GC_STICK_MAIN, &stick, 21), SL_ERROR_INVALID_ARGUMENT);
    stick.saturation = 0.5f;
    CHECK_EQ(sl_input_port_set_stick(0, 2, &stick, 21), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_port_set_stick(2, SL_INPUT_GC_STICK_MAIN, &stick, 21), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_port_set_stick(0, SL_INPUT_GC_STICK_MAIN, nullptr, 21), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, nullptr), SL_ERROR_INVALID_ARGUMENT);
    trigger.click = 1.5f;
    CHECK_EQ(sl_input_port_set_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger, 21), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_port_get_trigger(0, 2, &trigger), SL_ERROR_INVALID_ARGUMENT);
    sl_input_trigger_settings unsized{};
    unsized.struct_size = 0;
    CHECK_EQ(sl_input_port_get_trigger(0, SL_INPUT_GC_TRIGGER_R, &unsized), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_port_set_trigger(0, SL_INPUT_GC_TRIGGER_R, &unsized, 21), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(sl_input_port_get_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger), SL_OK);
    CHECK_EQ(trigger.click, 0.4f);

    // Settings stay with the port when its device leaves and comes back; a restarted input has the defaults.
    REQUIRE_EQ(sl_input_device_remove(pad, 30), SL_OK);
    REQUIRE_EQ(sl_input_device_get_port(sl_input_device_add(&gamepad, 31)), 0u);
    REQUIRE_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, &back), SL_OK);
    CHECK_EQ(back.saturation, 0.5f);
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    REQUIRE_EQ(sl_input_port_get_stick(0, SL_INPUT_GC_STICK_MAIN, &back), SL_OK);
    CHECK_EQ(back.saturation, 0.95f);
    sl_shutdown();
}

TEST_CASE("bindings as text: the defaults come back as they were, and words a profile can't use are refused") {
    const sl_input_profile gc = SL_INPUT_PROFILE_GAMECUBE;
    sl_input_binding defaults[SL_INPUT_MAX_BINDINGS];
    const uint32_t default_count = sl_input_default_bindings(gc, defaults, SL_INPUT_MAX_BINDINGS);
    REQUIRE(default_count > 0);
    char text[SL_INPUT_BINDINGS_TEXT_SIZE];
    size_t length = 0;
    REQUIRE_EQ(sl_input_bindings_to_text(gc, defaults, default_count, text, sizeof text, &length), SL_OK);
    const std::string written(text);
    CHECK_EQ(written.size(), length);
    CHECK_EQ(written.rfind("a=pad:south b=pad:west x=pad:east y=pad:north start=pad:start z=pad:right-shoulder", 0),
             size_t{0});
    for (const char* word : {" stick=axis:left-x+axis:left-y ", " substick=axis:right-x+axis:right-y ",
                             " trigger-l=axis:left-trigger ", " stick-up=key:w ", " substick-left=key:j ",
                             " a=key:space ", " start=key:kp-enter ", " trigger-r=key:lshift"})
        CHECK_AT(written.find(word) != std::string::npos, word);
    sl_input_binding back[SL_INPUT_MAX_BINDINGS];
    uint32_t count = 0;
    size_t error_at = 99;
    REQUIRE_EQ(sl_input_bindings_from_text(gc, text, length, back, SL_INPUT_MAX_BINDINGS, &count, &error_at), SL_OK);
    CHECK_EQ(error_at, size_t{0});
    REQUIRE_EQ(count, default_count);
    CHECK_EQ(std::memcmp(back, defaults, count * sizeof back[0]), 0);

    // Combinations, toggles, an axis turned around, mice, and codes by number, written back by name where they
    // have one. Tabs and line ends part words too.
    const char custom[] = "  a=key:j+key:k,toggle\tsubstick=axis:-right-y+axis:right-x\nb=mouse:1 x=pad:6 y=key:300 "
                          "trigger-r=axis:5 z=axis:-left-y ";
    REQUIRE_EQ(sl_input_bindings_from_text(gc, custom, sizeof custom - 1, back, SL_INPUT_MAX_BINDINGS, &count, nullptr),
               SL_OK);
    REQUIRE_EQ(count, 7u);
    CHECK_EQ(back[0].control, SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A));
    CHECK_EQ(back[0].flags, SL_INPUT_BINDING_TOGGLE);
    CHECK_EQ(back[0].sources[0].kind, SL_INPUT_SOURCE_KEY);
    CHECK_EQ(back[0].sources[0].code, SL_INPUT_KEY_J);
    CHECK_EQ(back[0].sources[1].code, SL_INPUT_KEY_K);
    CHECK_EQ(back[0].sources[2].kind, SL_INPUT_SOURCE_NONE);
    CHECK_EQ(back[1].control, SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_C));
    CHECK_EQ(back[1].sources[0].direction, -1);
    CHECK_EQ(back[1].sources[0].code, SL_INPUT_GAMEPAD_RIGHT_Y);
    CHECK_EQ(back[1].sources[1].direction, 0);
    CHECK_EQ(back[2].sources[0].kind, SL_INPUT_SOURCE_MOUSE_BUTTON);
    CHECK_EQ(back[2].sources[0].code, 1u);
    CHECK_EQ(back[3].sources[0].code, SL_INPUT_GAMEPAD_START);
    CHECK_EQ(back[4].sources[0].code, 300u);
    CHECK_EQ(back[5].control, SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R));
    REQUIRE_EQ(sl_input_bindings_to_text(gc, back, count, text, sizeof text, &length), SL_OK);
    CHECK_EQ(std::string(text), std::string("a=key:j+key:k,toggle substick=axis:-right-y+axis:right-x b=mouse:1 "
                                            "x=pad:start y=key:300 trigger-r=axis:right-trigger z=axis:-left-y"));

    // Refused, with the place of the word.
    struct Bad {
        const char* text;
        size_t at;
    };
    for (const Bad bad : {Bad{"a=pad:south  a", 13}, Bad{"q=pad:south", 0}, Bad{"a=pad:nope", 0},
                          Bad{"a=key:space stick=pad:south", 12}, Bad{"stick=axis:left-x+axis:left-y,toggle", 0},
                          Bad{"a=", 0}, Bad{"a=pad:south+", 0}, Bad{"a=key:999", 0}, Bad{"a=pad:40", 0},
                          Bad{"a=key:a+key:b+key:c+key:d+key:e", 0}, Bad{"a=mouse:left", 0}, Bad{"a=axis:-", 0}}) {
        count = 9;
        error_at = 99;
        CHECK_AT(sl_input_bindings_from_text(gc, bad.text, std::strlen(bad.text), back, SL_INPUT_MAX_BINDINGS, &count,
                                             &error_at) == SL_ERROR_INVALID_ARGUMENT,
                 bad.text);
        CHECK_AT(error_at == bad.at, bad.text);
        CHECK_AT(count == 0, bad.text);
    }
    CHECK_EQ(sl_input_bindings_from_text(gc, "a=pad:south b=pad:west", 22, back, 1, &count, &error_at),
             SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(error_at, size_t{12});
    CHECK_EQ(sl_input_bindings_from_text(SL_INPUT_PROFILE_NONE, "a=pad:south", 11, back, 1, &count, nullptr),
             SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_bindings_from_text(gc, nullptr, 3, back, 1, &count, nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_bindings_from_text(gc, "a=pad:south", 11, back, 1, nullptr, nullptr), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(sl_input_bindings_from_text(gc, nullptr, 0, nullptr, 0, &count, nullptr), SL_OK);
    CHECK_EQ(count, 0u);
    // Text that does not fit: its length all the same.
    CHECK_EQ(sl_input_bindings_to_text(gc, defaults, 1, text, 4, &length), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(length, std::strlen("a=pad:south"));
    CHECK_EQ(std::string(text), std::string("a=p"));
    CHECK_EQ(sl_input_bindings_to_text(gc, defaults, 1, nullptr, 0, &length), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(length, std::strlen("a=pad:south"));
    REQUIRE_EQ(sl_input_bindings_to_text(gc, nullptr, 0, text, 1, &length), SL_OK);
    CHECK_EQ(length, size_t{0});
    CHECK_EQ(sl_input_bindings_to_text(gc, nullptr, 1, text, sizeof text, &length), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_bindings_to_text(SL_INPUT_PROFILE_NONE, defaults, 1, text, sizeof text, &length),
             SL_ERROR_INVALID_ARGUMENT);
}

namespace {

// The GameCube bindings a text holds.
std::vector<sl_input_binding> gc_text(const char* text) {
    std::vector<sl_input_binding> out(SL_INPUT_MAX_BINDINGS);
    uint32_t count = 0;
    REQUIRE_EQ(sl_input_bindings_from_text(SL_INPUT_PROFILE_GAMECUBE, text, std::strlen(text), out.data(),
                                           SL_INPUT_MAX_BINDINGS, &count, nullptr),
               SL_OK);
    out.resize(count);
    return out;
}

std::string setting_text(const char* key) {
    const sl_setting setting = sl_settings_find(key);
    if (!setting.id)
        return "(none)";
    char text[SL_INPUT_BINDINGS_TEXT_SIZE];
    size_t length = 0;
    if (sl_settings_get_string(setting, text, sizeof text, &length) != SL_OK)
        return "(error)";
    return std::string(text, length);
}

// Port 0's buttons as of a tick begun at `deadline`.
uint16_t gc_buttons_at(uint64_t deadline, uint32_t port = 0) {
    sl_input_update();
    input_begin_tick(deadline);
    sl_input_gc_pad pad{};
    CHECK_EQ(sl_input_gc_read(port, SL_INPUT_VIEW_TICK, &pad), SL_OK);
    return pad.buttons;
}

void press(sl_input_device device, uint64_t time, sl_input_event_type type, uint16_t code, bool down) {
    const sl_input_event e{time, static_cast<uint16_t>(type), code, down ? 1 : 0};
    REQUIRE_EQ(sl_input_device_event(device, &e), SL_OK);
}

} // namespace

TEST_CASE("a device's own bindings: kept for its product and name, and back after a restart") {
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    CHECK_EQ(sl_input_device_set_bindings(sl_input_device{1}, SL_INPUT_PROFILE_NONE, nullptr, 0, 0),
             SL_ERROR_NOT_INITIALIZED);
    sl_input_profile profile = SL_INPUT_PROFILE_GAMECUBE;
    CHECK_EQ(sl_input_device_get_bindings(sl_input_device{1}, &profile, nullptr, 0), 0u);
    CHECK_EQ(profile, SL_INPUT_PROFILE_NONE);
    sl_input_desc desc{};
    desc.port_count = 2;
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);

    sl_input_device_desc pad_desc{};
    pad_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
    pad_desc.backend_id = 1;
    pad_desc.persistent_id = 1;
    pad_desc.name = "Wireless Controller";
    pad_desc.product = "030000004c050000e60c000000016800";
    sl_input_device_desc other_desc = pad_desc;
    other_desc.backend_id = 2;
    other_desc.persistent_id = 2;
    other_desc.name = "Pro Controller";
    other_desc.product = "";
    const sl_input_device pad = sl_input_device_add(&pad_desc, 0);
    const sl_input_device other = sl_input_device_add(&other_desc, 0);
    REQUIRE_EQ(sl_input_device_get_port(pad), 0u);
    REQUIRE_EQ(sl_input_device_get_port(other), 1u);

    // Not bound yet: the pad's own bindings drive its port, and the settings know nothing of them.
    const std::vector<sl_input_binding> swapped = gc_text("a=pad:east x=pad:south start=pad:start");
    REQUIRE_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, swapped.data(),
                                            static_cast<uint32_t>(swapped.size()), 1),
               SL_OK);
    sl_input_binding got[SL_INPUT_MAX_BINDINGS];
    CHECK_EQ(sl_input_device_get_bindings(pad, &profile, got, SL_INPUT_MAX_BINDINGS), 3u);
    CHECK_EQ(profile, SL_INPUT_PROFILE_GAMECUBE);
    CHECK_EQ(std::memcmp(got, swapped.data(), 3 * sizeof got[0]), 0);
    CHECK_EQ(sl_input_device_get_bindings(other, &profile, got, SL_INPUT_MAX_BINDINGS), 0u);
    CHECK_EQ(profile, SL_INPUT_PROFILE_NONE);
    press(pad, 2, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_EAST, true);
    press(other, 2, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(gc_buttons_at(3), SL_INPUT_GC_BUTTON_A);
    CHECK_EQ(gc_buttons_at(3, 1), SL_INPUT_GC_BUTTON_A); // the port's own
    press(pad, 4, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_EAST, false);
    press(other, 4, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, false);
    press(pad, 5, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(gc_buttons_at(6), SL_INPUT_GC_BUTTON_X);
    // They go with the device to another port.
    REQUIRE_EQ(sl_input_port_swap(0, 1, 7), SL_OK);
    CHECK_EQ(gc_buttons_at(8, 1), SL_INPUT_GC_BUTTON_X);
    REQUIRE_EQ(sl_input_port_swap(0, 1, 9), SL_OK);
    press(pad, 10, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, false);
    CHECK(setting_text("sonar.input.layout.gamecube.030000004c050000e60c000000016800") == "(none)");

    // Refused, and kept.
    sl_input_binding stick_from_button = swapped[0];
    stick_from_button.control = SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN);
    CHECK_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, &stick_from_button, 1, 11),
             SL_ERROR_INVALID_ARGUMENT);
    const int unknown = 9;
    sl_input_profile bad;
    std::memcpy(&bad, &unknown, sizeof bad);
    CHECK_EQ(sl_input_device_set_bindings(pad, bad, swapped.data(), 1, 11), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, nullptr, 1, 11), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_device_set_bindings(sl_input_device{0}, SL_INPUT_PROFILE_NONE, nullptr, 0, 11),
             SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_device_get_bindings(pad, nullptr, nullptr, 0), 3u);

    // Bound, a change is written under the device's product, or its name when it has none.
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);
    const std::vector<sl_input_binding> lefty = gc_text("a=pad:east b=pad:south z=pad:left-shoulder,toggle");
    REQUIRE_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, lefty.data(),
                                            static_cast<uint32_t>(lefty.size()), 12),
               SL_OK);
    const char* pad_key = "sonar.input.layout.gamecube.030000004c050000e60c000000016800";
    CHECK_EQ(setting_text(pad_key), std::string("a=pad:east b=pad:south z=pad:left-shoulder,toggle"));
    REQUIRE_EQ(sl_input_device_set_bindings(other, SL_INPUT_PROFILE_GAMECUBE, swapped.data(), 1, 13), SL_OK);
    CHECK_EQ(setting_text("sonar.input.layout.gamecube.Pro-Controller"), std::string("a=pad:east"));
    // Back to the port's: the setting is forgotten.
    REQUIRE_EQ(sl_input_device_set_bindings(other, SL_INPUT_PROFILE_NONE, nullptr, 0, 14), SL_OK);
    CHECK_EQ(setting_text("sonar.input.layout.gamecube.Pro-Controller"), std::string(""));
    CHECK_EQ(sl_input_device_get_bindings(other, &profile, nullptr, 0), 0u);
    CHECK_EQ(profile, SL_INPUT_PROFILE_NONE);

    // A value from elsewhere, as the file or the command line gives one, reaches the device at the next update; one
    // that does not parse leaves it as it was.
    REQUIRE_EQ(sl_settings_set_text(sl_settings_find(pad_key), "a=pad:north"), SL_OK);
    CHECK_EQ(sl_input_device_get_bindings(pad, nullptr, nullptr, 0), 3u);
    sl_input_update();
    REQUIRE_EQ(sl_input_device_get_bindings(pad, &profile, got, SL_INPUT_MAX_BINDINGS), 1u);
    CHECK_EQ(got[0].sources[0].code, SL_INPUT_GAMEPAD_NORTH);
    REQUIRE_EQ(sl_settings_set_text(sl_settings_find(pad_key), "a=pad:nope"), SL_OK);
    sl_input_update();
    CHECK_EQ(sl_input_device_get_bindings(pad, nullptr, nullptr, 0), 1u);
    REQUIRE_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, lefty.data(),
                                            static_cast<uint32_t>(lefty.size()), 15),
               SL_OK);
    sl_input_update(); // its own write, read back: no change, so a held toggle stays as it is
    CHECK_EQ(sl_input_device_get_bindings(pad, nullptr, nullptr, 0), 3u);

    // The file keeps the layout; a restart and the same model of controller, on another port, has it again.
    char saved[4096];
    size_t saved_length = 0;
    REQUIRE_EQ(sl_settings_save_text(saved, sizeof saved, &saved_length), SL_OK);
    CHECK(std::string(saved).find("030000004c050000e60c000000016800") != std::string::npos);
    sl_shutdown();

    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_settings_load_text(saved, saved_length, nullptr), SL_OK);
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);
    other_desc.product = "03000000aaaa";
    const sl_input_device first = sl_input_device_add(&other_desc, 100);
    pad_desc.backend_id = 7;
    pad_desc.persistent_id = 7;
    const sl_input_device again = sl_input_device_add(&pad_desc, 100);
    REQUIRE_EQ(sl_input_device_get_port(again), 1u);
    REQUIRE_EQ(sl_input_device_get_bindings(again, &profile, got, SL_INPUT_MAX_BINDINGS), 3u);
    CHECK_EQ(profile, SL_INPUT_PROFILE_GAMECUBE);
    CHECK_EQ(std::memcmp(got, lefty.data(), 3 * sizeof got[0]), 0);
    CHECK_EQ(sl_input_device_get_bindings(first, &profile, nullptr, 0), 0u);
    press(again, 101, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true);
    press(first, 101, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(gc_buttons_at(102, 1), SL_INPUT_GC_BUTTON_B);
    CHECK_EQ(gc_buttons_at(102, 0), SL_INPUT_GC_BUTTON_A);

    // A device script's devices take no layout, so the script plays as it says whatever the file holds.
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    const sl_input_device_desc plain_desc{};
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);
    sl_input_device_desc nameless = plain_desc;
    nameless.kind = SL_INPUT_DEVICE_GAMEPAD;
    nameless.backend_id = 3;
    const sl_input_device named_by_kind = sl_input_device_add(&nameless, 200);
    const std::vector<sl_input_binding> east = gc_text("a=pad:east");
    REQUIRE_EQ(sl_input_device_set_bindings(named_by_kind, SL_INPUT_PROFILE_GAMECUBE, east.data(), 1, 201), SL_OK);
    CHECK_EQ(setting_text("sonar.input.layout.gamecube.gamepad"), std::string("a=pad:east"));
    sl_input_shutdown();
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
    const char script[] = "0 0 add gamepad\n";
    const sl_input_script_desc script_desc{script, sizeof script - 1, {}};
    REQUIRE_EQ(sl_input_script_load(&script_desc, nullptr), SL_OK);
    sl_input_device scripted{};
    REQUIRE_EQ(sl_input_device_list(&scripted, 1), 1u);
    CHECK_EQ(sl_input_device_get_bindings(scripted, nullptr, nullptr, 0), 0u);
    sl_input_update();
    CHECK_EQ(sl_input_device_get_bindings(scripted, nullptr, nullptr, 0), 0u);
    sl_shutdown();
}

TEST_CASE("by press with a device's own bindings: its own bound press makes player 1") {
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    sl_input_device_desc pad_desc{};
    pad_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
    pad_desc.backend_id = 1;
    pad_desc.persistent_id = 1;
    const sl_input_device pad = sl_input_device_add(&pad_desc, 0);
    REQUIRE_EQ(sl_input_device_get_port(pad), SL_INPUT_PORT_NONE);
    const std::vector<sl_input_binding> east = gc_text("a=pad:east");
    REQUIRE_EQ(sl_input_device_set_bindings(pad, SL_INPUT_PROFILE_GAMECUBE, east.data(), 1, 1), SL_OK);
    press(pad, 2, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true); // the port's A, not the pad's
    CHECK_EQ(sl_input_device_get_port(pad), SL_INPUT_PORT_NONE);
    press(pad, 3, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_EAST, true);
    CHECK_EQ(sl_input_device_get_port(pad), 0u);
    CHECK_EQ(gc_buttons_at(4), SL_INPUT_GC_BUTTON_A);
    sl_shutdown();
}

TEST_CASE("shutdown waits for calls on other threads") {
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    const sl_input_device_desc keyboard{.kind = SL_INPUT_DEVICE_KEYBOARD,
                                        .caps = 0,
                                        .backend_id = 1,
                                        .persistent_id = 0,
                                        .name = nullptr,
                                        .product = nullptr,
                                        .controller_type = SL_INPUT_CONTROLLER_UNKNOWN};
    const sl_input_device kb = sl_input_device_add(&keyboard, 0);
    REQUIRE(kb.id != 0);
    std::atomic<uint64_t> reads{0};
    std::thread game([&] {
        // A game thread whose retraces fire while the main thread shuts the library down.
        for (uint64_t t = 1;; ++t) {
            input_begin_retrace(t);
            if ((t & 7) == 0)
                input_begin_tick(t);
            sl_input_state s{};
            if (sl_input_read(0, SL_INPUT_VIEW_RETRACE, &s) != SL_OK)
                return;
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });
    for (uint16_t i = 0; reads.load(std::memory_order_relaxed) < 2000; ++i) {
        const sl_input_event e{i, SL_INPUT_EVENT_KEY, SL_INPUT_KEY_SPACE, i & 1};
        (void)sl_input_device_event(kb, &e);
        sl_input_update();
    }
    sl_shutdown();
    game.join();
    CHECK(!sl_input_is_initialized());
    CHECK(reads.load() >= 2000);
}

namespace {

struct RetraceSeen {
    uint64_t held_from = UINT64_MAX; // the first retrace whose view had A held
    int wrong = 0;
};

void see_retrace(void* user, uint64_t retrace) {
    auto* seen = static_cast<RetraceSeen*>(user);
    sl_input_gc_pad pad{};
    if (sl_input_gc_read(0, SL_INPUT_VIEW_RETRACE, &pad) != SL_OK)
        ++seen->wrong;
    else if ((pad.buttons & SL_INPUT_GC_BUTTON_A) && seen->held_from == UINT64_MAX)
        seen->held_from = retrace;
}

} // namespace

TEST_CASE("the runtime begins input's partitions at its ticks and retraces") {
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    SyntheticBackend backend;
    sl_input_desc desc{};
    desc.backend = backend.backend();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    sl_runtime_desc rd{};
    rd.deterministic = 1; // virtual time from 0: tick 0 and retrace 0 begin at 0 inside sl_runtime_start
    rd.tick_rate = sl_rate_divide(sl_rate{60000, 1001}, 3);
    REQUIRE_EQ(sl_runtime_start(&rd), SL_OK);
    RetraceSeen seen;
    REQUIRE_EQ(sl_retrace_add_callback(see_retrace, &seen), SL_OK);

    // A press reported after tick 0 began: retrace 1 (16.7 ms) is its first partition, and tick 1 (50 ms) its
    // first tick.
    REQUIRE(backend.add(0, 0, SL_INPUT_DEVICE_GAMEPAD));
    REQUIRE(backend.button(ms, 0, SL_INPUT_GAMEPAD_SOUTH, true));
    CHECK_EQ(backend.pump(ms), 2u);
    sl_input_gc_pad pad{};
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{0});
    sl_tick_info info{};
    REQUIRE_EQ(sl_tick_wait(&info), SL_OK);
    CHECK_EQ(info.index, uint64_t{1});
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    CHECK_EQ(pad.pressed, uint16_t{SL_INPUT_GC_BUTTON_A});
    CHECK_EQ(seen.held_from, uint64_t{1});
    CHECK_EQ(seen.wrong, 0);
    sl_runtime_stop();
    sl_shutdown();
}

// ---- Device scripts --------------------------------------------------------------------------------------------

namespace {

// Port 0's and port 1's pads in each partition of one kind, by its index.
struct PadViews {
    Vector<sl_input_gc_pad> port0, port1;
    int wrong = 0;
    void take(sl_input_view view) {
        sl_input_gc_pad a{}, b{};
        if (sl_input_gc_read(0, view, &a) != SL_OK || sl_input_gc_read(1, view, &b) != SL_OK)
            ++wrong;
        if (!port0.push_back(a) || !port1.push_back(b))
            ++wrong;
    }
};

void take_retrace(void* user, uint64_t retrace) {
    auto* views = static_cast<PadViews*>(user);
    if (retrace != views->port0.size())
        ++views->wrong;
    views->take(SL_INPUT_VIEW_RETRACE);
}

// The script's steps, as `landing` places each retrace in the views: a gamepad on port 0 and a keyboard on port 1.
void check_script_views(const PadViews& views, uint64_t (*landing)(uint64_t retrace, uint64_t per_tick),
                        uint64_t per_tick, const char* kind) {
    const auto at = [&](uint64_t retrace) { return landing(retrace, per_tick); };
    CHECK_EQ(views.wrong, 0);
    REQUIRE(views.port0.size() > at(8));
    for (uint64_t i = 0; i < views.port0.size(); ++i) {
        const sl_input_gc_pad& pad = views.port0[i];
        const sl_input_gc_pad& kb = views.port1[i];
        const std::string where =
            std::string(kind) + " " + std::to_string(i) + " at " + std::to_string(per_tick) + " retraces a tick";
        CHECK_AT((pad.connected != 0) == (i >= at(0) && i < at(8)), where);
        CHECK_AT(((pad.buttons & SL_INPUT_GC_BUTTON_A) != 0) == (i >= at(0) && i < at(4)), where);
        CHECK_AT(((pad.pressed & SL_INPUT_GC_BUTTON_A) != 0) == (i == at(0)), where);
        CHECK_AT(((pad.released & SL_INPUT_GC_BUTTON_A) != 0) == (i == at(4)), where);
        CHECK_AT((pad.stick_x > 0) == (i >= at(3) && i < at(8)), where);
        CHECK_AT((kb.connected != 0) == (i >= at(2) && i < at(8)), where);
        CHECK_AT(((kb.buttons & SL_INPUT_GC_BUTTON_A) != 0) == (i >= at(2) && i < at(5)), where);
        CHECK_AT(((kb.pressed & SL_INPUT_GC_BUTTON_A) != 0) == (i == at(2)), where);
        CHECK_AT(((kb.released & SL_INPUT_GC_BUTTON_A) != 0) == (i == at(5)), where);
    }
}

constexpr char partition_script[] = "0 0 add gamepad\n"
                                    "0 0 press south\n"
                                    "2 1 add keyboard\n"
                                    "2 1 press space\n"
                                    "3 0 axis left-x 32767\n"
                                    "4 0 release south\n"
                                    "5 1 release space\n"
                                    "8 0 remove\n"
                                    "8 1 remove\n";

} // namespace

TEST_CASE("a script's steps land in their retraces' partitions") {
    for (const uint64_t per_tick : {uint64_t{1}, uint64_t{2}}) {
        sl_init_desc init{};
        init.log_level = SL_LOG_WARN;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        sl_input_desc desc{};
        desc.keyboard_port = 1;
        REQUIRE_EQ(sl_input_init(&desc), SL_OK);
        const sl_input_script_desc script{partition_script, sizeof partition_script - 1, {}};
        sl_input_script_error error{};
        REQUIRE_EQ(sl_input_script_load(&script, &error), SL_OK);
        CHECK_EQ(sl_input_script_is_loaded(), 1);
        // Delivered at once, but nothing before its partition.
        CHECK_EQ(sl_input_port_device_count(0), 0u);

        sl_runtime_desc rd{};
        rd.deterministic = 1;
        rd.tick_rate = sl_rate_divide(sl_rate{60000, 1001}, static_cast<uint32_t>(per_tick));
        REQUIRE_EQ(sl_runtime_start(&rd), SL_OK);
        PadViews ticks, retraces;
        ticks.take(SL_INPUT_VIEW_TICK); // tick 0 and retrace 0 began inside sl_runtime_start
        retraces.take(SL_INPUT_VIEW_RETRACE);
        REQUIRE_EQ(sl_retrace_add_callback(take_retrace, &retraces), SL_OK);
        while (ticks.port0.size() < 10) {
            sl_tick_info info{};
            REQUIRE_EQ(sl_tick_wait(&info), SL_OK);
            CHECK_EQ(info.index, uint64_t{ticks.port0.size()});
            ticks.take(SL_INPUT_VIEW_TICK);
        }
        sl_runtime_stop();
        CHECK_EQ(sl_input_script_is_loaded(), 1); // until input stops
        sl_shutdown();
        CHECK_EQ(sl_input_script_is_loaded(), 0);

        // A retrace's step lands in that retrace's partition, and in the tick whose partition takes the retrace:
        // tick r at a retrace a tick, the next whole tick at two.
        check_script_views(retraces, [](uint64_t r, uint64_t) { return r; }, per_tick, "retrace");
        check_script_views(ticks, [](uint64_t r, uint64_t n) { return (r + n - 1) / n; }, per_tick, "tick");
    }
}

TEST_CASE("a script refuses what it can't place") {
    const auto load = [](const char* text, sl_input_script_error* error = nullptr, sl_rate rate = {}) {
        const sl_input_script_desc script{text, std::strlen(text), rate};
        return sl_input_script_load(&script, error);
    };
    CHECK_EQ(load("0 0 add gamepad\n"), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_input_script_is_loaded(), 0);
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    CHECK_EQ(load("0 0 add gamepad\n"), SL_ERROR_NOT_INITIALIZED);
    sl_input_desc desc{};
    desc.event_capacity = 64;
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);

    struct Refusal {
        const char* text;
        uint32_t line;
        const char* message;
    };
    const Refusal refusals[] = {
        {"x 0 add gamepad", 1, "the retrace is not a number"},
        {"-1 0 add gamepad", 1, "the retrace is not a number"},
        {"0 16 add gamepad", 1, "the device is not 0 to 15"},
        {"0 0 add mouse", 1, "add takes gamepad or keyboard"},
        {"0 0 add gamepad\n0 0 add keyboard", 2, "the device is already added"},
        {"0 0 press south", 1, "the device is not added"},
        {"0 0 add gamepad\n0 0 remove\n1 0 release south", 3, "the device is not added"},
        {"0 0 add gamepad\n1 0 jump", 2, "unknown step"},
        {"0 0 add gamepad\n1 0 press x", 2, "unknown control"},
        {"0 0 add keyboard\n1 0 press south", 2, "unknown control"},
        {"0 0 add keyboard\n1 0 axis left-x 0", 2, "a keyboard has no axes"},
        {"0 0 add gamepad\n1 0 axis left-z 0", 2, "unknown axis"},
        {"0 0 add gamepad\n1 0 axis left-x far", 2, "the axis value is not a number"},
        {"0 0 add gamepad\n1 0 axis left-x 32768", 2, "the axis value is out of range"},
        {"0 0 add gamepad\n1 0 axis right-y -32769", 2, "the axis value is out of range"},
        {"0 0 add gamepad\n1 0 axis left-trigger -1", 2, "the axis value is out of range"},
        {"0 0 add gamepad\n1 0 press south twice", 2, "the line goes on past its step"},
        {"# a comment\r\n\n2 0 add gamepad\n1 0 remove", 4, "the retrace is before the line before's"},
        {"0 set flag", 1, "set takes key=value"},
        {"0 set =1", 1, "set takes key=value"},
        {"0 set a key=1", 1, "set takes key=value"},
        {"0 set sonar.no.such.key=1", 1, "not a registered setting"},
        {"0 size 400", 1, "size takes a width and a height, each 1 to 16384"},
        {"0 size 0 300", 1, "size takes a width and a height, each 1 to 16384"},
        {"0 size 400 16385", 1, "size takes a width and a height, each 1 to 16384"},
        {"0 size 400 300 now", 1, "size takes a width and a height, each 1 to 16384"},
        {"18446744073709551615 0 add gamepad", 1, "the retrace is past what the clock reaches"},
        {"seats", 1, "seats takes shared, press or plug"},
        {"seats sit", 1, "seats takes shared, press or plug"},
        {"seats press now", 1, "the line goes on past its step"},
        {"seats press\nseats plug", 2, "seats comes once, before every step"},
        {"0 0 add gamepad\nseats press", 2, "seats comes once, before every step"},
        {"seatsplug", 1, "the retrace is not a number"},
    };
    for (const Refusal& r : refusals) {
        sl_input_script_error error{};
        CHECK_AT(load(r.text, &error) == SL_ERROR_INVALID_ARGUMENT, r.text);
        CHECK_AT(error.line == r.line, r.text);
        CHECK_AT(error.message && std::strcmp(error.message, r.message) == 0,
                 std::string(r.text) + ": " + (error.message ? error.message : "no message"));
    }
    sl_input_script_error error{};
    CHECK_EQ(load("", &error, sl_rate{1, 0}), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(error.line, 0u);
    CHECK(error.message && std::strcmp(error.message, "the video rate is not valid") == 0);
    const sl_input_script_desc no_text{nullptr, 3, {}};
    CHECK_EQ(sl_input_script_load(&no_text, nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_script_load(nullptr, nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_script_is_loaded(), 0);

    // More device steps than the queue can take, at the largest profile's events each: nothing is delivered, so a
    // script that fits loads after it.
    std::string many;
    for (int i = 0; i < 8; ++i)
        many += std::to_string(i) + " 0 " + (i == 0 ? "add gamepad" : i % 2 ? "press south" : "release south") + "\n";
    CHECK_EQ(load(many.c_str()), SL_ERROR_OUT_OF_MEMORY);
    CHECK_EQ(sl_input_script_is_loaded(), 0);
    CHECK_EQ(load("0 0 add gamepad\n"), SL_OK);
    CHECK_EQ(sl_input_script_is_loaded(), 1);

    // One script; none while a device is added, a replay plays or the runtime runs.
    CHECK_EQ(load("0 1 add gamepad\n"), SL_ERROR_BUSY);
    sl_shutdown();
    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    const sl_input_device_desc pad_desc{.kind = SL_INPUT_DEVICE_GAMEPAD,
                                        .caps = 0,
                                        .backend_id = 1,
                                        .persistent_id = 0,
                                        .name = nullptr,
                                        .product = nullptr,
                                        .controller_type = SL_INPUT_CONTROLLER_UNKNOWN};
    const sl_input_device pad = sl_input_device_add(&pad_desc, 0);
    REQUIRE(pad.id != 0);
    CHECK_EQ(load("0 0 add gamepad\n"), SL_ERROR_BUSY);
    REQUIRE_EQ(sl_input_device_remove(pad, 0), SL_OK);
    sl_runtime_desc rd{};
    rd.deterministic = 1;
    REQUIRE_EQ(sl_runtime_start(&rd), SL_OK);
    CHECK_EQ(load("0 0 add gamepad\n"), SL_ERROR_BUSY);
    sl_runtime_stop();
    sl_shutdown();
}

TEST_CASE("a script names the keys of the whole table") {
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_input_desc desc{};
    desc.event_capacity = 1024;
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    std::string presses, releases;
    for (const char* key : {"z", "0", "escape", "grave", "nonushash", "f1", "f12", "printscreen", "kp-divide", "kp-9",
                            "kp-0", "kp-period", "nonusbackslash", "application", "f13", "f24", "lctrl", "rgui"}) {
        presses += std::string("1 0 press ") + key + "\n";
        releases += std::string("2 0 release ") + key + "\n";
    }
    const std::string text = "0 0 add keyboard\n" + presses + releases;
    const sl_input_script_desc script{text.c_str(), text.size(), {}};
    sl_input_script_error error{};
    CHECK_AT(sl_input_script_load(&script, &error) == SL_OK, error.message ? error.message : "no message");
    sl_shutdown();
}

TEST_CASE("events up to a tick's deadline belong to it, the deadline included") {
    Rig rig;
    const sl_input_device pad = rig.add(0);
    rig.button(pad, 1000, SL_INPUT_GAMEPAD_SOUTH, true); // exactly at the deadline
    rig.button(pad, 1001, SL_INPUT_GAMEPAD_WEST, true);  // just after it

    CHECK(!rig.tick().connected); // nothing before the first tick
    rig.in.begin_tick(1000);
    sl_input_state s = rig.tick();
    CHECK(s.connected);
    CHECK_EQ(s.buttons, gc_a);
    CHECK_EQ(s.pressed, gc_a);

    rig.in.begin_tick(1500); // B still waits: 1001 is before 1500, so it belongs here
    s = rig.tick();
    CHECK_EQ(s.buttons, gc_a | gc_b);
    CHECK_EQ(s.pressed, gc_b);

    // Reported after the tick at 1500 began: it joins the next tick, whose earlier deadline counts as 1500.
    rig.button(pad, 1500, SL_INPUT_GAMEPAD_SOUTH, false);
    rig.button(pad, 1501, SL_INPUT_GAMEPAD_NORTH, true);
    rig.in.begin_tick(1400);
    s = rig.tick();
    CHECK_EQ(s.buttons, gc_b);
    CHECK_EQ(s.pressed, uint64_t{0});
    CHECK_EQ(s.released, gc_a);
    rig.in.begin_tick(1501);
    s = rig.tick();
    CHECK_EQ(s.buttons, gc_b | uint64_t{SL_INPUT_GC_BUTTON_Y});
    CHECK_EQ(s.released, uint64_t{0});
}

TEST_CASE("events up to a retrace's deadline belong to it, the deadline included") {
    Rig rig;
    const sl_input_device pad = rig.add(0);
    rig.button(pad, 100, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.button(pad, 1600, SL_INPUT_GAMEPAD_WEST, true);
    rig.button(pad, 1601, SL_INPUT_GAMEPAD_SOUTH, false);

    rig.in.begin_tick(0);
    CHECK(rig.tick().connected);     // the device arrived at time 0
    CHECK(!rig.retrace().connected); // taken by the retrace view too, but not published before its retrace
    rig.in.begin_retrace(0);
    CHECK(rig.retrace().connected);
    rig.in.begin_retrace(1000);
    CHECK_EQ(rig.retrace().buttons, gc_a);
    rig.in.begin_retrace(1600);
    sl_input_state s = rig.retrace();
    CHECK_EQ(s.buttons, gc_a | gc_b);
    CHECK_EQ(s.pressed, gc_b);
    // The tick view has not moved.
    CHECK_EQ(rig.tick().buttons, uint64_t{0});
    rig.in.begin_tick(1600);
    s = rig.tick();
    CHECK_EQ(s.buttons, gc_a | gc_b);
    CHECK_EQ(s.pressed, gc_a | gc_b);
    // The release at 1601 is for the next partitions of both kinds.
    rig.in.begin_retrace(2000);
    CHECK_EQ(rig.retrace().released, gc_a);
}

TEST_CASE("the retrace view never falls behind the tick view") {
    Rig rig;
    const sl_input_device pad = rig.add(0);
    rig.button(pad, 500, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.button(pad, 600, SL_INPUT_GAMEPAD_SOUTH, false);
    rig.in.begin_tick(1000);
    CHECK_EQ(rig.tick().pressed, gc_a);
    // The retrace sharing the tick's deadline publishes what the tick took, edges included.
    rig.in.begin_retrace(1000);
    const sl_input_state s = rig.retrace();
    CHECK(s.connected);
    CHECK_EQ(s.pressed, gc_a);
    CHECK_EQ(s.released, gc_a);
    CHECK_EQ(s.buttons, uint64_t{0});
}

TEST_CASE("a tap between two game frames keeps its edges per retrace") {
    // A 20 Hz game on an NTSC display: three retraces per 50.05 ms tick, at 0, 16.68 and 33.37 ms into it.
    Rig rig;
    const sl_input_device pad = rig.add(0);
    rig.in.begin_tick(0);
    rig.in.begin_retrace(0);
    rig.button(pad, 20 * ms, SL_INPUT_GAMEPAD_SOUTH, true);  // during retrace 2
    rig.button(pad, 22 * ms, SL_INPUT_GAMEPAD_SOUTH, false); // released before retrace 2's deadline
    rig.button(pad, 40 * ms, SL_INPUT_GAMEPAD_WEST, true);   // during retrace 3...
    rig.button(pad, 51 * ms, SL_INPUT_GAMEPAD_WEST, false);  // ...released after the next tick's deadline

    rig.in.begin_retrace(16683333);
    CHECK_EQ(rig.retrace().pressed, uint64_t{0});
    rig.in.begin_retrace(33366666);
    sl_input_state s = rig.retrace();
    CHECK_EQ(s.buttons, uint64_t{0});
    CHECK_EQ(s.pressed, gc_a);
    CHECK_EQ(s.released, gc_a);
    rig.in.begin_tick(50050000);
    s = rig.tick();
    CHECK_EQ(s.buttons, gc_b);
    CHECK_EQ(s.pressed, gc_a | gc_b); // the tick saw the whole tap too
    CHECK_EQ(s.released, gc_a);
    // The next tick's first retrace shares its deadline: the tick already pulled B into the retrace view.
    rig.in.begin_retrace(50050000);
    s = rig.retrace();
    CHECK_EQ(s.buttons, gc_b);
    CHECK_EQ(s.pressed, gc_b);
    CHECK_EQ(s.released, uint64_t{0});
    rig.in.begin_retrace(66733333);
    CHECK_EQ(rig.retrace().released, gc_b);
}

TEST_CASE("per-tick and per-retrace snapshots do not depend on the display rate") {
    const uint64_t end = 1500 * ms;
    const sl_rate ntsc = RetraceClock::ntsc;
    for (uint32_t divisor : {3u, 1u}) {
        const sl_rate tick_rate = sl_rate_divide(ntsc, divisor);
        Snapshots reference;
        run(tick_rate, end, [](uint32_t) { return uint64_t{1000000000} / 60; }, reference);
        REQUIRE(reference.ticks.size() > 20);
        REQUIRE_EQ(reference.retraces.size(), reference.ticks.size() * divisor);
        uint32_t with_edges = 0, with_stick = 0;
        for (size_t i = 0; i < reference.retraces.size(); ++i) {
            with_edges += reference.retraces[i].pressed != 0 ? 1u : 0u;
            with_stick += reference.retraces[i].axes[SL_INPUT_GC_AXIS_STICK_X] != 0 ? 1u : 0u;
        }
        CHECK(with_edges > 10);
        CHECK(with_stick > 10);

        const uint64_t cadences[] = {1000000000 / 30, 1000000000 / 144, 1000000000 / 240, 1000000000 / 360, 7 * ms};
        for (uint64_t period : cadences) {
            Snapshots other;
            run(tick_rate, end, [period](uint32_t) { return period; }, other);
            REQUIRE(other.ticks.size() >= reference.ticks.size());
            for (size_t i = 0; i < reference.ticks.size(); ++i)
                CHECK(same(other.ticks[i], reference.ticks[i]));
            for (size_t i = 0; i < reference.retraces.size(); ++i)
                CHECK(same(other.retraces[i], reference.retraces[i]));
        }
        // Irregular presents, including stalls longer than a tick.
        Snapshots irregular;
        run(
            tick_rate, end,
            [](uint32_t i) {
                const uint64_t pattern[] = {3 * ms, 41 * ms, 1 * ms, 120 * ms, 9 * ms, 16 * ms, 2 * ms, 70 * ms};
                return pattern[i % 8];
            },
            irregular);
        REQUIRE(irregular.ticks.size() >= reference.ticks.size());
        for (size_t i = 0; i < reference.ticks.size(); ++i)
            CHECK(same(irregular.ticks[i], reference.ticks[i]));
        for (size_t i = 0; i < reference.retraces.size(); ++i)
            CHECK(same(irregular.retraces[i], reference.retraces[i]));
    }
}

TEST_CASE("gamepad sticks and triggers reach the GameCube pad quantized") {
    Rig rig;
    const sl_input_device pad = rig.add(0);
    rig.axis(pad, 1, SL_INPUT_GAMEPAD_LEFT_X, 32767);
    rig.axis(pad, 2, SL_INPUT_GAMEPAD_RIGHT_Y, 32767); // C-stick down
    rig.axis(pad, 3, SL_INPUT_GAMEPAD_LEFT_TRIGGER, 32767);
    rig.axis(pad, 4, SL_INPUT_GAMEPAD_RIGHT_TRIGGER, 16384);
    rig.in.begin_tick(10);
    sl_input_gc_pad p = rig.pad();
    CHECK_EQ(p.connected, uint8_t{1});
    CHECK_EQ(p.stick_x, int8_t{101});
    CHECK_EQ(p.stick_y, int8_t{0});
    CHECK_EQ(p.substick_x, int8_t{0});
    CHECK_EQ(p.substick_y, int8_t{-92});
    CHECK_EQ(p.trigger_l, uint8_t{255});
    CHECK_EQ(p.trigger_r, uint8_t{130});
    CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_L}); // a full pull clicks; half does not

    // Deadzone in device space: 0.09 of travel is one count, 0.05 none.
    rig.axis(pad, 11, SL_INPUT_GAMEPAD_LEFT_X, 2949);
    rig.in.begin_tick(20);
    CHECK_EQ(rig.pad().stick_x, int8_t{1});
    rig.axis(pad, 21, SL_INPUT_GAMEPAD_LEFT_X, 1638);
    rig.in.begin_tick(30);
    CHECK_EQ(rig.pad().stick_x, int8_t{0});

    // The octagonal gate, then a click threshold, through the settings calls.
    StickSettings stick{};
    REQUIRE_EQ(rig.in.port_stick(0, SL_INPUT_GC_STICK_MAIN, &stick), SL_OK);
    CHECK_NEAR(stick.deadzone, 0.08, 1e-6);
    stick.octagonal_gate = 1;
    REQUIRE_EQ(rig.in.port_set_stick(0, SL_INPUT_GC_STICK_MAIN, &stick, 31), SL_OK);
    rig.axis(pad, 32, SL_INPUT_GAMEPAD_LEFT_X, 30273); // 22.5 degrees up-right at full deflection
    rig.axis(pad, 33, SL_INPUT_GAMEPAD_LEFT_Y, -12539);
    TriggerSettings trigger{};
    REQUIRE_EQ(rig.in.port_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger), SL_OK);
    trigger.click = 0.5f;
    REQUIRE_EQ(rig.in.port_set_trigger(0, SL_INPUT_GC_TRIGGER_R, &trigger, 34), SL_OK);
    rig.in.begin_tick(40);
    p = rig.pad();
    CHECK_EQ(p.stick_x, int8_t{86});
    CHECK_EQ(p.stick_y, int8_t{36});
    CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_L | SL_INPUT_GC_BUTTON_R});

    stick.deadzone = 0.9f;
    stick.saturation = 0.5f;
    CHECK_EQ(rig.in.port_set_stick(0, SL_INPUT_GC_STICK_MAIN, &stick, 41), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rig.in.port_set_stick(0, 2, &stick, 41), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("default keyboard bindings drive the pad on the keyboard port") {
    Rig rig;
    const sl_input_device kb = rig.add(0, SL_INPUT_DEVICE_KEYBOARD);
    CHECK_EQ(rig.in.device_port(kb), 0u);
    rig.key(kb, 1, SL_INPUT_KEY_W, true);
    rig.key(kb, 2, SL_INPUT_KEY_D, true);
    rig.key(kb, 3, SL_INPUT_KEY_SPACE, true);
    rig.key(kb, 4, SL_INPUT_KEY_TAB, true);
    rig.in.begin_tick(10);
    sl_input_gc_pad p = rig.pad();
    CHECK_EQ(p.stick_x, int8_t{71});
    CHECK_EQ(p.stick_y, int8_t{71});
    CHECK_EQ(p.trigger_l, uint8_t{255});
    CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_A | SL_INPUT_GC_BUTTON_L});
    // Opposite directions cancel.
    rig.key(kb, 11, SL_INPUT_KEY_A, true);
    rig.in.begin_tick(20);
    p = rig.pad();
    CHECK_EQ(p.stick_x, int8_t{0});
    CHECK_EQ(p.stick_y, int8_t{101});

    // A gamepad joins the keyboard's port while it has no gamepad; the two combine.
    const sl_input_device pad = rig.add(21);
    CHECK_EQ(rig.in.device_port(pad), 0u);
    CHECK_EQ(rig.in.port_device_count(0), 2u);
    rig.button(pad, 22, SL_INPUT_GAMEPAD_WEST, true);
    rig.in.begin_tick(30);
    CHECK_EQ(rig.pad().buttons, uint16_t{SL_INPUT_GC_BUTTON_A | SL_INPUT_GC_BUTTON_B | SL_INPUT_GC_BUTTON_L});

    // An event its kind cannot produce is refused.
    const sl_input_event wrong{31, SL_INPUT_EVENT_KEY, SL_INPUT_KEY_W, 1};
    CHECK_EQ(rig.in.device_event(pad, &wrong), SL_ERROR_INVALID_ARGUMENT);
    const sl_input_event big{31, SL_INPUT_EVENT_GAMEPAD_AXIS, 9, 1};
    CHECK_EQ(rig.in.device_event(pad, &big), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("bindings: combinations, toggles and axes as buttons") {
    Rig rig;
    const sl_input_device pad = rig.add(0);
    sl_input_binding b[3] = {};
    b[0].control = SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_Z);
    b[0].sources[0] = {SL_INPUT_SOURCE_GAMEPAD_BUTTON, 0, SL_INPUT_GAMEPAD_LEFT_SHOULDER};
    b[0].sources[1] = {SL_INPUT_SOURCE_GAMEPAD_BUTTON, 0, SL_INPUT_GAMEPAD_RIGHT_SHOULDER};
    b[1].control = SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A);
    b[1].flags = SL_INPUT_BINDING_TOGGLE;
    b[1].sources[0] = {SL_INPUT_SOURCE_GAMEPAD_BUTTON, 0, SL_INPUT_GAMEPAD_SOUTH};
    b[2].control = SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_X);
    b[2].sources[0] = {SL_INPUT_SOURCE_GAMEPAD_AXIS, -1, SL_INPUT_GAMEPAD_LEFT_X};
    REQUIRE_EQ(rig.in.port_set_bindings(0, b, 3, 1), SL_OK);
    sl_input_binding back[4] = {};
    CHECK_EQ(rig.in.port_bindings(0, back, 4), 3u);
    CHECK_EQ(back[1].flags, uint16_t{SL_INPUT_BINDING_TOGGLE});

    uint64_t t = 10;
    auto buttons = [&]() {
        rig.in.begin_tick(t++);
        return rig.pad().buttons;
    };
    rig.button(pad, t, SL_INPUT_GAMEPAD_LEFT_SHOULDER, true);
    CHECK_EQ(buttons(), uint16_t{0});
    rig.button(pad, t, SL_INPUT_GAMEPAD_RIGHT_SHOULDER, true);
    CHECK_EQ(buttons(), uint16_t{SL_INPUT_GC_BUTTON_Z});
    rig.button(pad, t, SL_INPUT_GAMEPAD_LEFT_SHOULDER, false);
    CHECK_EQ(buttons(), uint16_t{0});

    rig.button(pad, t, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(buttons(), uint16_t{SL_INPUT_GC_BUTTON_A});
    rig.button(pad, t, SL_INPUT_GAMEPAD_SOUTH, false);
    CHECK_EQ(buttons(), uint16_t{SL_INPUT_GC_BUTTON_A}); // toggled on
    rig.button(pad, t, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(buttons(), uint16_t{0});
    rig.button(pad, t, SL_INPUT_GAMEPAD_SOUTH, false);
    CHECK_EQ(buttons(), uint16_t{0});

    rig.axis(pad, t, SL_INPUT_GAMEPAD_LEFT_X, -16000); // under halfway left
    CHECK_EQ(buttons(), uint16_t{0});
    rig.axis(pad, t, SL_INPUT_GAMEPAD_LEFT_X, -20000);
    CHECK_EQ(buttons(), uint16_t{SL_INPUT_GC_BUTTON_X});
    rig.axis(pad, t, SL_INPUT_GAMEPAD_LEFT_X, 32767); // the other way
    CHECK_EQ(buttons(), uint16_t{0});

    // A hold that began before the bindings changed does not flip a new toggle.
    rig.button(pad, t, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(buttons(), uint16_t{SL_INPUT_GC_BUTTON_A});
    REQUIRE_EQ(rig.in.port_set_bindings(0, b, 3, t), SL_OK);
    CHECK_EQ(buttons(), uint16_t{0});

    // Invalid bindings are refused whole.
    sl_input_binding bad = b[0];
    bad.control = SL_INPUT_CONTROL_BUTTON(7); // not a GameCube button
    CHECK_EQ(rig.in.port_set_bindings(0, &bad, 1, t), SL_ERROR_INVALID_ARGUMENT);
    bad = b[0];
    bad.sources[0].kind = 9;
    CHECK_EQ(rig.in.port_set_bindings(0, &bad, 1, t), SL_ERROR_INVALID_ARGUMENT);
    bad = b[0];
    bad.control = SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN); // a stick needs two axes
    CHECK_EQ(rig.in.port_set_bindings(0, &bad, 1, t), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rig.in.port_bindings(0, nullptr, 0), 3u);

    const uint32_t defaults = sl_input_default_bindings(SL_INPUT_PROFILE_GAMECUBE, nullptr, 0);
    CHECK(defaults > 20);
    CHECK_EQ(sl_input_default_bindings(SL_INPUT_PROFILE_NONE, nullptr, 0), 0u);
}

TEST_CASE("ports: automatic assignment, removal, reconnection and reassignment") {
    Rig rig;
    const sl_input_device a = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 111);
    const sl_input_device b = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 222);
    CHECK_EQ(rig.in.device_port(a), 0u);
    CHECK_EQ(rig.in.device_port(b), 1u);
    rig.button(a, 5, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.in.begin_tick(10);
    CHECK(rig.in.port_connected(0, SL_INPUT_VIEW_TICK));
    CHECK(rig.in.port_connected(1, SL_INPUT_VIEW_TICK));
    CHECK(!rig.in.port_connected(2, SL_INPUT_VIEW_TICK));

    // Removal disconnects the port and releases what was held.
    CHECK_EQ(rig.in.device_remove(a, 20), SL_OK);
    CHECK_EQ(rig.in.device_remove(a, 20), SL_ERROR_INVALID_ARGUMENT);
    rig.in.begin_tick(30);
    sl_input_state s = rig.tick(0);
    CHECK(!s.connected);
    CHECK_EQ(s.buttons, uint64_t{0});
    CHECK_EQ(s.released, gc_a);
    sl_input_gc_pad p = rig.pad(0);
    CHECK_EQ(p.connected, uint8_t{0});

    // A new controller does not take the port its owner left.
    const sl_input_device c = rig.add(31, SL_INPUT_DEVICE_GAMEPAD, 333);
    CHECK_EQ(rig.in.device_port(c), 2u);
    // The owner returns to it.
    const sl_input_device a2 = rig.add(32, SL_INPUT_DEVICE_GAMEPAD, 111);
    CHECK_EQ(rig.in.device_port(a2), 0u);
    rig.in.begin_tick(40);
    CHECK(rig.tick(0).connected);

    // The player moves controller b to port 3.
    CHECK_EQ(rig.in.device_set_port(b, 3, 41), SL_OK);
    rig.in.begin_tick(50);
    CHECK(!rig.tick(1).connected);
    CHECK(rig.tick(3).connected);
    CHECK_EQ(rig.in.device_set_port(b, 4, 51), SL_ERROR_INVALID_ARGUMENT);

    // Port 1 is free again (b moved), and nobody waits for it.
    const sl_input_device d = rig.add(52, SL_INPUT_DEVICE_GAMEPAD, 444);
    CHECK_EQ(rig.in.device_port(d), 1u);
    // A full house: a fifth controller gets no port.
    const sl_input_device e = rig.add(53, SL_INPUT_DEVICE_GAMEPAD, 555);
    CHECK_EQ(rig.in.device_port(e), SL_INPUT_PORT_NONE);
    // Port 2 waits for 333; with no other free port, a new controller takes it anyway.
    CHECK_EQ(rig.in.device_remove(c, 54), SL_OK);
    const sl_input_device f = rig.add(55, SL_INPUT_DEVICE_GAMEPAD, 666);
    CHECK_EQ(rig.in.device_port(f), 2u);
    const sl_input_device c2 = rig.add(56, SL_INPUT_DEVICE_GAMEPAD, 333);
    CHECK_EQ(rig.in.device_port(c2), SL_INPUT_PORT_NONE);
    // The player puts the two on one port, then takes one out.
    CHECK_EQ(rig.in.device_set_port(c2, 2, 57), SL_OK);
    CHECK_EQ(rig.in.port_device_count(2), 2u);
    CHECK_EQ(rig.in.device_set_port(f, SL_INPUT_PORT_NONE, 58), SL_OK);
    CHECK_EQ(rig.in.port_device_count(2), 1u);
    rig.in.begin_tick(60);
    CHECK(rig.tick(2).connected);

    // A profile change reconnects the port in the new profile.
    CHECK_EQ(rig.in.port_set_profile(3, SL_INPUT_PROFILE_NONE, 61), SL_OK);
    rig.in.begin_tick(70);
    s = rig.tick(3);
    CHECK(!s.connected);
    CHECK_EQ(s.profile, uint8_t{SL_INPUT_PROFILE_NONE});
    CHECK_EQ(rig.in.gc_read(3, SL_INPUT_VIEW_TICK, &p), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(rig.in.port_set_profile(3, SL_INPUT_PROFILE_GAMECUBE, 71), SL_OK);
    rig.in.begin_tick(80);
    CHECK(rig.tick(3).connected);
}

TEST_CASE("seats by press: the first Start or Enter takes the lowest free port") {
    Rig rig;
    CHECK_EQ(rig.in.seating(), SL_INPUT_SEATING_PLUG);
    CHECK_EQ(rig.in.set_seating(3, 0), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    CHECK_EQ(rig.in.seating(), SL_INPUT_SEATING_PRESS);
    const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
    const sl_input_device mouse = rig.add(1, SL_INPUT_DEVICE_MOUSE);
    const sl_input_device a = rig.add(2, SL_INPUT_DEVICE_GAMEPAD, 111);
    const sl_input_device b = rig.add(2, SL_INPUT_DEVICE_GAMEPAD, 222);
    // Nothing has a port, and no port reads as connected, until a press: a button or key no binding reads, a
    // stick and a mouse button seat nothing.
    rig.button(b, 3, SL_INPUT_GAMEPAD_GUIDE, true);
    rig.axis(a, 3, SL_INPUT_GAMEPAD_LEFT_X, 32767);
    rig.key(kb, 3, SL_INPUT_KEY_F1, true);
    rig.raw(mouse, 3, SL_INPUT_EVENT_MOUSE_BUTTON, 1, 1);
    for (const sl_input_device d : {kb, mouse, a, b})
        CHECK_EQ(rig.in.device_port(d), SL_INPUT_PORT_NONE);
    rig.in.begin_tick(5);
    for (uint32_t p = 0; p < 4; ++p)
        CHECK(!rig.tick(p).connected);

    // The second pad presses Start first: it is player 1, and its Start reaches the game.
    rig.button(b, 10, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(b), 0u);
    rig.in.begin_tick(20);
    sl_input_gc_pad p = rig.pad(0);
    CHECK_EQ(p.connected, uint8_t{1});
    CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_START});
    // Once someone plays, only Start or Enter seats: the keyboard's Space and the first pad's A take nothing.
    rig.key(kb, 20, SL_INPUT_KEY_SPACE, true);
    rig.button(a, 20, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
    CHECK_EQ(rig.in.device_port(a), SL_INPUT_PORT_NONE);
    rig.button(a, 20, SL_INPUT_GAMEPAD_SOUTH, false);
    // Enter on the keyboard: player 2, and the mouse with it.
    rig.key(kb, 21, SL_INPUT_KEY_RETURN, true);
    CHECK_EQ(rig.in.device_port(kb), 1u);
    CHECK_EQ(rig.in.device_port(mouse), 1u);
    CHECK_EQ(rig.in.port_device_count(1), 2u);
    // A seated pad's Start is only Start.
    rig.button(b, 22, SL_INPUT_GAMEPAD_START, false);
    rig.button(b, 23, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(b), 0u);
    // The first pad: player 3.
    rig.button(a, 24, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(a), 2u);
    rig.in.begin_tick(30);
    CHECK(rig.tick(1).connected);
    CHECK(rig.tick(2).connected);
    CHECK(!rig.tick(3).connected);

    // Player 1's pad leaves: its port waits for it, so a new pad's press takes port 3.
    CHECK_EQ(rig.in.device_remove(b, 31), SL_OK);
    const sl_input_device c = rig.add(32, SL_INPUT_DEVICE_GAMEPAD, 333);
    CHECK_EQ(rig.in.device_port(c), SL_INPUT_PORT_NONE);
    rig.button(c, 33, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(c), 3u);
    // The pad comes back to its port with no press.
    const sl_input_device b2 = rig.add(34, SL_INPUT_DEVICE_GAMEPAD, 222);
    CHECK_EQ(rig.in.device_port(b2), 0u);
    // A full house: a fifth pad's press takes nothing.
    const sl_input_device e = rig.add(35, SL_INPUT_DEVICE_GAMEPAD, 555);
    rig.button(e, 36, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(e), SL_INPUT_PORT_NONE);
    rig.button(e, 37, SL_INPUT_GAMEPAD_START, false);
    // With no other port free, a waiting one is given away: its pad then waits for a press like a new one.
    CHECK_EQ(rig.in.device_remove(a, 38), SL_OK);
    rig.button(e, 39, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(e), 2u);
    const sl_input_device a2 = rig.add(40, SL_INPUT_DEVICE_GAMEPAD, 111);
    CHECK_EQ(rig.in.device_port(a2), SL_INPUT_PORT_NONE);

    // Swapping ports 0 and 1: the keyboard and mouse become player 1 and the pad player 2.
    rig.key(kb, 41, SL_INPUT_KEY_SPACE, false);
    rig.button(b2, 41, SL_INPUT_GAMEPAD_SOUTH, true);
    CHECK_EQ(rig.in.port_swap(0, 4, 41), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rig.in.port_swap(1, 1, 42), SL_OK);
    CHECK_EQ(rig.in.port_swap(0, 1, 42), SL_OK);
    CHECK_EQ(rig.in.device_port(kb), 0u);
    CHECK_EQ(rig.in.device_port(mouse), 0u);
    CHECK_EQ(rig.in.device_port(b2), 1u);
    CHECK_EQ(rig.in.port_device_count(0), 2u);
    CHECK_EQ(rig.in.port_device_count(1), 1u);
    rig.in.begin_tick(50);
    // What each holds moves with it: the keyboard's Return (Start), the pad's A.
    CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_START});
    CHECK_EQ(rig.pad(1).buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    // The removed pad a port waits for moves with the swap: c's port 3 waits for 333 once c leaves, and after a
    // swap of 2 and 3, port 2 does; c comes back there.
    CHECK_EQ(rig.in.device_remove(c, 51), SL_OK);
    CHECK_EQ(rig.in.port_swap(2, 3, 52), SL_OK);
    CHECK_EQ(rig.in.device_port(e), 3u);
    const sl_input_device c2 = rig.add(53, SL_INPUT_DEVICE_GAMEPAD, 333);
    CHECK_EQ(rig.in.device_port(c2), 2u);
}

TEST_CASE("seats by press: while nobody plays, any press a binding reads makes player 1") {
    // A keyboard alone: its first Space is player 1's A, with no Enter first.
    {
        Rig rig;
        REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
        const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
        const sl_input_device mouse = rig.add(1, SL_INPUT_DEVICE_MOUSE);
        const sl_input_device pad = rig.add(1, SL_INPUT_DEVICE_GAMEPAD, 111);
        rig.key(kb, 2, SL_INPUT_KEY_SPACE, true);
        CHECK_EQ(rig.in.device_port(kb), 0u);
        CHECK_EQ(rig.in.device_port(mouse), 0u);
        rig.in.begin_tick(10);
        sl_input_gc_pad p = rig.pad(0);
        CHECK_EQ(p.connected, uint8_t{1});
        CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
        // A second player still joins with Start: the pad's A takes nothing.
        rig.button(pad, 11, SL_INPUT_GAMEPAD_SOUTH, true);
        CHECK_EQ(rig.in.device_port(pad), SL_INPUT_PORT_NONE);
        rig.button(pad, 12, SL_INPUT_GAMEPAD_START, true);
        CHECK_EQ(rig.in.device_port(pad), 1u);
    }
    // A pad alone: its first A is player 1's A.
    {
        Rig rig;
        REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
        const sl_input_device pad = rig.add(1, SL_INPUT_DEVICE_GAMEPAD, 111);
        const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
        rig.button(pad, 2, SL_INPUT_GAMEPAD_SOUTH, true);
        CHECK_EQ(rig.in.device_port(pad), 0u);
        rig.in.begin_tick(10);
        CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
        // The keyboard's Space takes nothing now; its Enter is player 2.
        rig.key(kb, 11, SL_INPUT_KEY_SPACE, true);
        CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
        // The pad leaves: its port waits for it, which counts as playing, so the keyboard's Space still takes
        // nothing, and the pad comes back to player 1.
        CHECK_EQ(rig.in.device_remove(pad, 12), SL_OK);
        rig.key(kb, 13, SL_INPUT_KEY_SPACE, false);
        rig.key(kb, 14, SL_INPUT_KEY_SPACE, true);
        CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
        const sl_input_device back = rig.add(15, SL_INPUT_DEVICE_GAMEPAD, 111);
        CHECK_EQ(rig.in.device_port(back), 0u);
        rig.key(kb, 16, SL_INPUT_KEY_RETURN, true);
        CHECK_EQ(rig.in.device_port(kb), 1u);
    }
    // A press player 1's bindings no longer read seats nothing: with A on the keyboard moved to Z, Space is
    // nothing, and Z is player 1.
    {
        Rig rig;
        REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
        sl_input_binding z{};
        z.control = SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A);
        z.sources[0] = {SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_Z};
        REQUIRE_EQ(rig.in.port_set_bindings(0, &z, 1, 0), SL_OK);
        const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
        rig.key(kb, 2, SL_INPUT_KEY_SPACE, true);
        CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
        rig.key(kb, 3, SL_INPUT_KEY_Z, true);
        CHECK_EQ(rig.in.device_port(kb), 0u);
        rig.in.begin_tick(10);
        CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    }
}

TEST_CASE("seats: going to plug seats the waiting devices in their order, and a keyboard port of none") {
    sl_input_desc desc{};
    desc.keyboard_port = SL_INPUT_PORT_NONE;
    Rig rig(desc);
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
    const sl_input_device a = rig.add(2, SL_INPUT_DEVICE_GAMEPAD, 111);
    const sl_input_device b = rig.add(3, SL_INPUT_DEVICE_GAMEPAD, 222);
    const sl_input_device c = rig.add(4, SL_INPUT_DEVICE_GAMEPAD, 333);
    // With no keyboard port, the keyboard claims none.
    rig.key(kb, 5, SL_INPUT_KEY_RETURN, true);
    CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
    rig.button(c, 6, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(c), 0u);
    // Plug: a, then b, take the lowest ports with no gamepad, and the keyboard stays out.
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PLUG, 10), SL_OK);
    CHECK_EQ(rig.in.device_port(a), 1u);
    CHECK_EQ(rig.in.device_port(b), 2u);
    CHECK_EQ(rig.in.device_port(kb), SL_INPUT_PORT_NONE);
    rig.in.begin_tick(20);
    CHECK(rig.tick(1).connected);
    CHECK(rig.tick(2).connected);
    // By plug, Start seats nothing more: a new pad takes its port as it comes.
    const sl_input_device d = rig.add(21, SL_INPUT_DEVICE_GAMEPAD, 444);
    CHECK_EQ(rig.in.device_port(d), 3u);
    // Back to press: every seated device keeps its port.
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 22), SL_OK);
    CHECK_EQ(rig.in.device_port(a), 1u);
    CHECK_EQ(rig.in.device_port(d), 3u);
}

TEST_CASE("seats by press from a keyboard on the keyboard port, which mice then join") {
    Rig rig;
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    const sl_input_device pad = rig.add(1, SL_INPUT_DEVICE_GAMEPAD, 111);
    const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
    // The keypad's Enter claims as Return does: player 1, as it pressed first, pressing Start.
    rig.key(kb, 2, SL_INPUT_KEY_KP_ENTER, true);
    CHECK_EQ(rig.in.device_port(kb), 0u);
    rig.in.begin_tick(3);
    CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_START});
    rig.button(pad, 3, SL_INPUT_GAMEPAD_START, true);
    CHECK_EQ(rig.in.device_port(pad), 1u);
    // A mouse and a second keyboard that come later join the keyboard's port at once.
    const sl_input_device mouse = rig.add(4, SL_INPUT_DEVICE_MOUSE);
    const sl_input_device kb2 = rig.add(4, SL_INPUT_DEVICE_KEYBOARD);
    CHECK_EQ(rig.in.device_port(mouse), 0u);
    CHECK_EQ(rig.in.device_port(kb2), 0u);
    // Taken out by hand, the first keyboard waits for a press again; the others keep the port.
    CHECK_EQ(rig.in.device_set_port(kb, SL_INPUT_PORT_NONE, 5), SL_OK);
    CHECK_EQ(rig.in.device_port(mouse), 0u);
    rig.key(kb, 6, SL_INPUT_KEY_RETURN, false);
    rig.key(kb, 7, SL_INPUT_KEY_RETURN, true);
    CHECK_EQ(rig.in.device_port(kb), 2u);
}

TEST_CASE("devices list in the order added, with their names, products and ports") {
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_input_device out[4] = {};
    CHECK_EQ(sl_input_device_list(out, 4), 0u);
    sl_input_device_info info{};
    CHECK_EQ(sl_input_device_get_info(sl_input_device{1}, &info), SL_ERROR_NOT_INITIALIZED);
    SyntheticBackend backend;
    sl_input_desc desc{};
    desc.backend = backend.backend();
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);

    // A name longer than the room is cut at a whole character: 62 bytes of 'x', then a two-byte one.
    const std::string long_name = std::string(62, 'x') + "\xC3\xA9" + "tail";
    sl_input_device_desc pad{};
    pad.kind = SL_INPUT_DEVICE_GAMEPAD;
    pad.caps = SL_INPUT_DEVICE_CAN_RUMBLE;
    pad.backend_id = 9;
    pad.persistent_id = 99;
    pad.name = "Wireless Controller";
    pad.product = "030000004c050000e60c000000016800";
    const sl_input_device first = sl_input_device_add(&pad, 0);
    pad.backend_id = 10;
    pad.persistent_id = 100;
    pad.name = long_name.c_str();
    pad.product = nullptr;
    const sl_input_device second = sl_input_device_add(&pad, 0);
    sl_input_device_desc keyboard{};
    keyboard.kind = SL_INPUT_DEVICE_KEYBOARD;
    keyboard.backend_id = 11;
    const sl_input_device third = sl_input_device_add(&keyboard, 0);
    // A caller built before the names grew the struct: its devices have none.
    sl_input_device_desc old{};
    old.struct_size = offsetof(sl_input_device_desc, name);
    old.kind = SL_INPUT_DEVICE_GAMEPAD;
    old.backend_id = 12;
    const sl_input_device fourth = sl_input_device_add(&old, 0);
    REQUIRE(first.id != 0);
    REQUIRE(second.id != 0);
    REQUIRE(third.id != 0);
    REQUIRE(fourth.id != 0);

    // Removing one and adding another keeps the order they came in, though the new one reuses a slot.
    REQUIRE_EQ(sl_input_device_remove(second, 1), SL_OK);
    pad.backend_id = 13;
    pad.name = "Later";
    const sl_input_device fifth = sl_input_device_add(&pad, 2);
    REQUIRE(fifth.id != 0);
    CHECK_EQ(sl_input_device_list(nullptr, 0), 4u);
    CHECK_EQ(sl_input_device_list(out, 2), 4u);
    CHECK_EQ(out[0].id, first.id);
    CHECK_EQ(out[1].id, third.id);
    CHECK_EQ(out[2].id, 0u);
    CHECK_EQ(sl_input_device_list(out, 4), 4u);
    CHECK_EQ(out[2].id, fourth.id);
    CHECK_EQ(out[3].id, fifth.id);

    REQUIRE_EQ(sl_input_device_get_info(first, &info), SL_OK);
    CHECK_EQ(info.kind, SL_INPUT_DEVICE_GAMEPAD);
    CHECK_EQ(info.caps, SL_INPUT_DEVICE_CAN_RUMBLE);
    CHECK_EQ(info.port, 0u);
    CHECK_EQ(info.backend_id, uint64_t{9});
    CHECK_EQ(info.persistent_id, uint64_t{99});
    CHECK_EQ(std::string(info.name), std::string("Wireless Controller"));
    CHECK_EQ(std::string(info.product), std::string("030000004c050000e60c000000016800"));
    REQUIRE_EQ(sl_input_device_get_info(third, &info), SL_OK);
    CHECK_EQ(info.kind, SL_INPUT_DEVICE_KEYBOARD);
    CHECK_EQ(info.port, 0u);
    CHECK_EQ(info.name[0], '\0');
    CHECK_EQ(info.product[0], '\0');
    REQUIRE_EQ(sl_input_device_get_info(fourth, &info), SL_OK);
    CHECK_EQ(info.port, 2u); // the second pad still had port 1
    CHECK_EQ(info.name[0], '\0');
    REQUIRE_EQ(sl_input_device_get_info(fifth, &info), SL_OK);
    CHECK_EQ(std::string(info.name), std::string("Later"));
    CHECK_EQ(info.product[0], '\0');

    // The cut name, through a device added again with it.
    pad.backend_id = 14;
    pad.name = long_name.c_str();
    const sl_input_device sixth = sl_input_device_add(&pad, 3);
    REQUIRE_EQ(sl_input_device_get_info(sixth, &info), SL_OK);
    CHECK_EQ(std::string(info.name), std::string(62, 'x'));

    // Stale devices and short outputs.
    CHECK_EQ(sl_input_device_get_info(second, &info), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_device_get_info(first, nullptr), SL_ERROR_INVALID_ARGUMENT);
    sl_input_device_info small{};
    small.struct_size = 8;
    CHECK_EQ(sl_input_device_get_info(first, &small), SL_ERROR_INVALID_ARGUMENT);
    sl_shutdown();
}

TEST_CASE("rumble reaches rumbling devices, scaled by the port's strength") {
    Rig rig;
    const sl_input_device a = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 1, SL_INPUT_DEVICE_CAN_RUMBLE);
    const sl_input_device b = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 2); // no motor
    rig.add(0, SL_INPUT_DEVICE_KEYBOARD);                             // port 0, no motor
    SyntheticBackend& backend = rig.backend;
    CHECK_EQ(rig.in.device_port(b), 1u);

    CHECK_EQ(rig.in.rumble(1, SL_INPUT_RUMBLE_START), SL_OK);
    rig.in.update();
    CHECK_EQ(backend.rumble_call_count(), 0u); // port 1's device cannot rumble

    CHECK_EQ(rig.in.rumble(0, SL_INPUT_RUMBLE_START), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 1u);
    CHECK_EQ(backend.rumble_calls()[0].device.id, a.id);
    CHECK_EQ(backend.rumble_calls()[0].backend_id, uint64_t{501});
    CHECK_EQ(backend.rumble_calls()[0].intensity, 1.0f);
    CHECK_EQ(backend.rumble_calls()[0].hard_stop, 0);
    rig.in.update();
    CHECK_EQ(backend.rumble_call_count(), 1u); // unchanged: nothing sent

    CHECK_EQ(rig.in.port_set_rumble_strength(0, 0.25f), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 2u);
    CHECK_EQ(backend.rumble_calls()[1].intensity, 0.25f);

    CHECK_EQ(rig.in.rumble(0, SL_INPUT_RUMBLE_HARD_STOP), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 3u);
    CHECK_EQ(backend.rumble_calls()[2].intensity, 0.0f);
    CHECK_EQ(backend.rumble_calls()[2].hard_stop, 1);

    // Strength 0: the game's rumble goes nowhere, and a running motor stops.
    CHECK_EQ(rig.in.rumble(0, SL_INPUT_RUMBLE_STOP), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 4u);
    CHECK_EQ(backend.rumble_calls()[3].hard_stop, 0);
    CHECK_EQ(rig.in.port_set_rumble_strength(0, 0.0f), SL_OK);
    CHECK_EQ(rig.in.rumble(0, SL_INPUT_RUMBLE_START), SL_OK);
    rig.in.update();
    CHECK_EQ(backend.rumble_call_count(), 4u);
    CHECK_EQ(rig.in.port_set_rumble_strength(0, 0.5f), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 5u);
    CHECK_EQ(backend.rumble_calls()[4].intensity, 0.5f);
    CHECK_EQ(rig.in.port_set_rumble_strength(0, 0.0f), SL_OK);
    rig.in.update();
    REQUIRE_EQ(backend.rumble_call_count(), 6u);
    CHECK_EQ(backend.rumble_calls()[5].intensity, 0.0f);

    // Strength is clamped; commands and ports are checked.
    CHECK_EQ(rig.in.port_set_rumble_strength(0, 7.0f), SL_OK);
    CHECK_EQ(rig.in.port_rumble_strength(0), 1.0f);
    CHECK_EQ(rig.in.port_set_rumble_strength(0, NAN), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rig.in.rumble(4, SL_INPUT_RUMBLE_START), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rig.in.rumble(0, static_cast<sl_input_rumble_command>(3)), SL_ERROR_INVALID_ARGUMENT);
}

// ---- Recording and replay -------------------------------------------------------------------------------------

namespace {

struct Sink {
    Vector<uint8_t> bytes;
    bool fail = false;
    static int write(void* user, const void* data, size_t size) {
        auto* self = static_cast<Sink*>(user);
        if (self->fail)
            return 0;
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i)
            if (!self->bytes.push_back(p[i]))
                return 0;
        return 1;
    }
    sl_input_record_desc desc() {
        return {.write = &Sink::write, .user = this, .port_data = nullptr, .port_data_size = 0, .saves = {}};
    }
};

} // namespace

// The format docs/file-formats.md describes under "Input recordings".
TEST_CASE("a recording's bytes follow the documented format") {
    sl_input_desc desc{};
    desc.port_count = 1;
    Rig rig(desc);
    Sink sink;
    const sl_input_record_desc record = sink.desc();
    REQUIRE_EQ(rig.in.record_start(&record), SL_OK);
    CHECK_EQ(rig.in.record_start(&record), SL_ERROR_BUSY);
    const size_t at_start = sink.bytes.size(); // the start writes the header and the start block
    const sl_input_device pad = rig.add(10);
    rig.button(pad, 20, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.axis(pad, 30, SL_INPUT_GAMEPAD_LEFT_X, -32767);
    CHECK_EQ(sink.bytes.size(), at_start);
    rig.in.begin_tick(100);
    const size_t at_tick = sink.bytes.size(); // a tick writes its events and its marker as it begins
    REQUIRE_EQ(rig.in.record_stop(), SL_OK);
    CHECK_EQ(rig.in.record_stop(), SL_ERROR_NOT_FOUND);

    const uint8_t expected[] = {
        'S',  'L', 'I',  'R',  2, 0, 1, 0,       // magic, version 2, one port, reserved
        0,    1,   6,    0,    0, 0, 0, 0, 0, 0, // tick view port 0: disconnected GameCube, 6 axes at rest
        0,    1,   6,    0,    0, 0, 0, 0, 0, 0, // retrace view port 0
        0,    0,                                 // retrace edges pending
        0,                                       // lead
        0,                                       // start block: no chunks
        0xC8, 1,                                 // CONNECTION port 0 connected, GameCube
        0x48, 8,                                 // BUTTON port 0 down, bit 8 (A)
        0x80, 0,   0xC9, 0x01,                   // AXIS port 0, axis 0, zigzag(-101) = 201
        0x01, 3,                                 // TICK after 3 events
        0x00,                                    // END
    };
    REQUIRE_EQ(sink.bytes.size(), sizeof expected);
    CHECK(std::memcmp(sink.bytes.data(), expected, sizeof expected) == 0);
    CHECK_EQ(at_start, size_t{32});
    CHECK_EQ(at_tick, sizeof expected - 1);
}

namespace {

// A SETTINGS record's pairs for Input::record_boundary: one t.a pair with `value`, or none for an empty value.
struct Collect {
    const char* value = "";
    static bool fill(void* user, uint32_t&, ByteWriter& out, uint64_t& count) {
        const char* value = static_cast<Collect*>(user)->value;
        count = *value ? 1 : 0;
        if (count) {
            out.string("t.a");
            out.string(value);
        }
        return true;
    }
};

} // namespace

TEST_CASE("version 2's bytes") {
    sl_input_desc desc{};
    desc.port_count = 1;
    Rig rig(desc);
    Sink sink;
    const sl_input_record_desc record = sink.desc();
    const uint8_t block[] = {2, 'S', 'E', 'T', 'S', 7, 1, 3, 't', '.', 'a', 1, '1', 'P', 'O', 'R', 'T', 1, 7};
    REQUIRE_EQ(rig.in.record_start(&record, block), SL_OK);
    const sl_input_device pad = rig.add(10);
    rig.button(pad, 20, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.in.begin_tick(100);
    Collect collect{"2"};
    const size_t at_tick = sink.bytes.size();
    rig.in.record_boundary(&Collect::fill, &collect);
    CHECK_EQ(sink.bytes.size(), at_tick + 8); // the boundary's SETTINGS record is written at the boundary
    rig.in.begin_tick(200);
    collect.value = "";
    rig.in.record_boundary(&Collect::fill, &collect); // nothing changed: no record
    rig.in.begin_tick(300);
    REQUIRE_EQ(rig.in.record_stop(true), SL_OK);
    CHECK_EQ(rig.in.record_state(), SL_INPUT_RECORD_ENDING);
    collect.value = "3";
    rig.in.record_boundary(&Collect::fill, &collect); // the waiting stop's boundary: its settings, then END
    CHECK_EQ(rig.in.record_state(), SL_INPUT_RECORD_DONE);

    const uint8_t expected[] = {
        'S',  'L', 'I', 'R', 2,   0,   1, 0,            // magic, version 2, one port, reserved
        0,    1,   6,   0,   0,   0,   0, 0,   0,    0, // tick view port 0
        0,    1,   6,   0,   0,   0,   0, 0,   0,    0, // retrace view port 0
        0,    0,                                        // retrace edges pending
        0,                                              // lead
        2,                                              // start block: two chunks, as given
        'S',  'E', 'T', 'S', 7,   1,   3, 't', '.',  'a',
        1,    '1', 'P', 'O', 'R', 'T', 1, 7,   0xC8, 1, // CONNECTION port 0 connected, GameCube
        0x48, 8,                                        // BUTTON port 0 down, A
        0x01, 2,                                        // TICK after 2 events
        0x03, 1,   3,   't', '.', 'a', 1, '2',          // SETTINGS of that tick: t.a=2
        0x01, 0,                                        // TICK, no new events; no SETTINGS
        0x01, 0,                                        // TICK
        0x03, 1,   3,   't', '.', 'a', 1, '3',          // the last tick's SETTINGS
        0x00,                                           // END
    };
    REQUIRE_EQ(sink.bytes.size(), sizeof expected);
    CHECK(std::memcmp(sink.bytes.data(), expected, sizeof expected) == 0);
    CHECK_EQ(rig.in.replay_start(sink.bytes.data(), sink.bytes.size()), SL_OK);
    rig.in.replay_stop();
}

TEST_CASE("a recording's info") {
    std::vector<uint8_t>
        bytes =
            {
                'S',  'L',  'I', 'R',  2,   0,  1,   0,   0,   1, 6,    0,    0,    0,    0,   0,
                0,    0,    0,   1,    6,   0,  0,   0,   0,   0, 0,    0,    0,    0,    0,
                4,                         // chunks
                'P',  'R',  'O', 'G',  14, // API 5, app, port version, package version, build id
                5,    3,    'a', 'p',  'p', 3,  '2', '.', '0', 2, 'p',  '1',  0xAA, 0xBB, 'X', 'T',
                'R',  'A',  2,   9,    9,  // a chunk this library doesn't know
                'C',  'L',  'O', 'K',  12, // 2001-12-14 12:30:05.006007, weekday 5, year day 347
                0xA2, 0x1F, 12,  14,   12,  30, 5,   6,   7,   5, 0xDB, 0x02, 'P',  'O',  'R', 'T',
                3,    1,    1,   0x2A, // the port's bytes
                0x00,                  // END
    };
    sl_input_replay_info info{};
    REQUIRE_EQ(sl_input_replay_read_info(bytes.data(), bytes.size(), &info), SL_OK);
    CHECK_EQ(info.version, 2u);
    CHECK_EQ(info.port_count, 1u);
    CHECK_EQ(info.complete, 1);
    CHECK_EQ(info.tick_count, uint64_t{0});
    CHECK_EQ(info.has_program, 1);
    CHECK_EQ(info.library_version, 5u);
    CHECK(std::strcmp(info.app, "app") == 0);
    CHECK(std::strcmp(info.port_version, "2.0") == 0);
    CHECK(std::strcmp(info.package_version, "p1") == 0);
    CHECK_EQ(info.build_id_size, 2u);
    CHECK_EQ(info.build_id[0], uint8_t{0xAA});
    CHECK_EQ(info.build_id[1], uint8_t{0xBB});
    CHECK_EQ(info.has_calendar, 1);
    CHECK_EQ(info.calendar.year, 2001);
    CHECK_EQ(info.calendar.month, 12);
    CHECK_EQ(info.calendar.day, 14);
    CHECK_EQ(info.calendar.hour, 12);
    CHECK_EQ(info.calendar.minute, 30);
    CHECK_EQ(info.calendar.second, 5);
    CHECK_EQ(info.calendar.millisecond, 6);
    CHECK_EQ(info.calendar.microsecond, 7);
    CHECK_EQ(info.calendar.weekday, 5);
    CHECK_EQ(info.calendar.year_day, 347);
    REQUIRE_EQ(info.port_data_size, size_t{3});
    CHECK(info.port_data == bytes.data() + bytes.size() - 4); // into the recording
    CHECK_EQ(static_cast<const uint8_t*>(info.port_data)[2], uint8_t{0x2A});

    // Without chunks, nothing is there.
    const std::vector<uint8_t> bare = {'S', 'L', 'I', 'R', 1, 0, 1, 0, 0, 1, 6, 0, 0, 0, 0, 0,
                                       0,   0,   0,   1,   6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00};
    REQUIRE_EQ(sl_input_replay_read_info(bare.data(), bare.size(), &info), SL_OK);
    CHECK_EQ(info.version, 1u);
    CHECK_EQ(info.has_program, 0);
    CHECK_EQ(info.has_calendar, 0);
    CHECK(info.port_data == nullptr);
    CHECK_EQ(info.port_data_size, size_t{0});

    // Its ticks, and whether its run ended it: with two ticks and a retrace, whole, without its END, and cut
    // within the last TICK, which then does not count.
    std::vector<uint8_t> ticked = bare;
    ticked.pop_back();
    ticked.insert(ticked.end(), {0xC8, 1, 0x01, 1, 0x02, 1, 0x01, 0x80, 0x00, 0x00}); // the last delta: 2 bytes
    REQUIRE_EQ(sl_input_replay_read_info(ticked.data(), ticked.size(), &info), SL_OK);
    CHECK_EQ(info.complete, 1);
    CHECK_EQ(info.tick_count, uint64_t{2});
    REQUIRE_EQ(sl_input_replay_read_info(ticked.data(), ticked.size() - 1, &info), SL_OK);
    CHECK_EQ(info.complete, 0);
    CHECK_EQ(info.tick_count, uint64_t{2});
    REQUIRE_EQ(sl_input_replay_read_info(ticked.data(), ticked.size() - 2, &info), SL_OK);
    CHECK_EQ(info.complete, 0);
    CHECK_EQ(info.tick_count, uint64_t{1});
    // Records that are not valid are refused: a marker past the events before it, and a byte that starts none.
    std::vector<uint8_t> marked = ticked;
    marked[marked.size() - 8] = 2; // the first TICK's delta
    CHECK_EQ(sl_input_replay_read_info(marked.data(), marked.size(), &info), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(info.version, 0u);
    marked = ticked;
    marked.back() = 0x07;
    CHECK_EQ(sl_input_replay_read_info(marked.data(), marked.size(), &info), SL_ERROR_INVALID_ARGUMENT);

    // Refused: a chunk running past the bytes, a known chunk twice, a calendar with a byte past its fields,
    // another version, and no place to write.
    const size_t port_length = bytes.size() - 5;
    std::vector<uint8_t> bad = bytes;
    bad[port_length] = 40;
    CHECK_EQ(sl_input_replay_read_info(bad.data(), bad.size(), &info), SL_ERROR_INVALID_ARGUMENT);
    const auto clok = std::search(bytes.begin(), bytes.end(), std::begin(chunk_calendar), std::end(chunk_calendar));
    REQUIRE(clok != bytes.end());
    const auto clok_at = clok - bytes.begin();
    bad = bytes;
    std::copy(std::begin(chunk_port), std::end(chunk_port), bad.begin() + clok_at); // CLOK becomes a second PORT
    CHECK_EQ(sl_input_replay_read_info(bad.data(), bad.size(), &info), SL_ERROR_INVALID_ARGUMENT);
    bad = bytes;
    bad[static_cast<size_t>(clok_at) + 4] = 13;
    bad.insert(bad.begin() + clok_at + 4 + 13, 0);
    CHECK_EQ(sl_input_replay_read_info(bad.data(), bad.size(), &info), SL_ERROR_INVALID_ARGUMENT);
    bad = bytes;
    bad[4] = 3;
    CHECK_EQ(sl_input_replay_read_info(bad.data(), bad.size(), &info), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(sl_input_replay_read_info(bytes.data(), bytes.size(), nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_replay_read_info(nullptr, 0, &info), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("a version 1 recording still plays") {
    const uint8_t v1[] = {
        'S',  'L', 'I',  'R',  1, 0, 1, 0,       // magic, version 1, one port, reserved
        0,    1,   6,    0,    0, 0, 0, 0, 0, 0, // tick view port 0: disconnected GameCube, 6 axes at rest
        0,    1,   6,    0,    0, 0, 0, 0, 0, 0, // retrace view port 0
        0,    0,                                 // retrace edges pending
        0,                                       // lead; version 1 has no start block
        0xC8, 1,                                 // CONNECTION port 0 connected, GameCube
        0x48, 8,                                 // BUTTON port 0 down, bit 8 (A)
        0x80, 0,   0xC9, 0x01,                   // AXIS port 0, axis 0, zigzag(-101) = 201
        0x01, 3,                                 // TICK after 3 events
        0x00,                                    // END
    };
    sl_input_desc desc{};
    desc.port_count = 1;
    Rig rig(desc);
    REQUIRE_EQ(rig.in.replay_start(v1, sizeof v1), SL_OK);
    rig.in.begin_tick(0);
    const sl_input_state s = rig.tick();
    CHECK_EQ(s.connected, uint8_t{1});
    CHECK_EQ(s.buttons, uint64_t{1} << SL_INPUT_GC_BIT_A);
    CHECK_EQ(s.axes[0], -101);
    CHECK(rig.in.replay_active());
    rig.in.begin_tick(0);
    CHECK(!rig.in.replay_active());
}

TEST_CASE("replay reproduces every recorded snapshot") {
    const uint64_t end = 1200 * ms;
    const sl_rate tick_rate = sl_rate_divide(RetraceClock::ntsc, 3);

    // Record a live run from the middle of a tick (so the retrace view is ahead of the tick view).
    Sink sink;
    Snapshots live;
    size_t written = 0; // the bytes written before the recording's end
    {
        Rig rig;
        build_script(rig.backend, end);
        Loop loop(&rig.in, &rig.backend, tick_rate, &live);
        loop.record = sink.desc();
        loop.record_at_retrace = 31; // the second retrace of tick 10
        uint64_t now = 0;
        while (now <= end) {
            loop.step(now);
            now += 1000000000 / 60;
        }
        written = sink.bytes.size();
        REQUIRE_EQ(rig.in.record_stop(), SL_OK);
    }
    REQUIRE(sink.bytes.size() > 100);
    // Every partition was written as it began: the stop added END alone.
    REQUIRE_EQ(sink.bytes.size(), written + 1);

    // Replay it into a module whose own device does something else, at another display rate: whole, and cut short
    // as a run that stopped without ending it leaves it, which plays the same partitions.
    for (const size_t size : {sink.bytes.size(), written}) {
        Snapshots replayed;
        Rig rig;
        REQUIRE(rig.backend.add(0, 0, SL_INPUT_DEVICE_GAMEPAD));
        REQUIRE(rig.backend.button(5 * ms, 0, SL_INPUT_GAMEPAD_EAST, true));
        Loop loop(&rig.in, &rig.backend, tick_rate, nullptr);
        uint64_t now = 0;
        // Run up to the recording point live, then replay.
        while (loop.retraces.count() < 32) {
            loop.step(now);
            now += 1000000000 / 144;
        }
        REQUIRE_EQ(rig.in.replay_start(sink.bytes.data(), size), SL_OK);
        CHECK(rig.in.replay_active());
        Sink other;
        const sl_input_record_desc busy = other.desc();
        CHECK_EQ(rig.in.record_start(&busy), SL_ERROR_BUSY);
        CHECK_EQ(rig.in.replay_start(sink.bytes.data(), size), SL_ERROR_BUSY);
        loop.out = &replayed;
        while (rig.in.replay_active()) {
            loop.step(now);
            now += 1000000000 / 144;
        }
        // Live input again: the device's own button.
        CHECK_EQ(rig.pad().buttons, uint16_t{SL_INPUT_GC_BUTTON_X});

        // Retraces 32.. and ticks 11.. were recorded; the replay ended at the first tick past the last recorded
        // one.
        const size_t first_tick = 11, first_retrace = 32;
        REQUIRE(live.ticks.size() > first_tick);
        REQUIRE(replayed.ticks.size() >= 1);
        const size_t tick_count = replayed.ticks.size() - 1;
        REQUIRE_EQ(tick_count, live.ticks.size() - first_tick);
        for (size_t i = 0; i < tick_count; ++i)
            CHECK(same(replayed.ticks[i], live.ticks[first_tick + i]));
        REQUIRE(replayed.retraces.size() >= live.retraces.size() - first_retrace);
        for (size_t i = 0; i < live.retraces.size() - first_retrace; ++i)
            CHECK(same(replayed.retraces[i], live.retraces[first_retrace + i]));
    }
}

TEST_CASE("replay refuses data that is not a valid recording") {
    sl_input_desc desc{};
    desc.port_count = 2;
    Rig rig(desc);
    Sink sink;
    const sl_input_record_desc record = sink.desc();
    REQUIRE_EQ(rig.in.record_start(&record), SL_OK);
    const sl_input_device pad = rig.add(10);
    rig.axis(pad, 20, SL_INPUT_GAMEPAD_LEFT_Y, 30000);
    rig.in.begin_retrace(50);
    rig.in.begin_tick(100);
    REQUIRE_EQ(rig.in.record_stop(), SL_OK);
    const size_t size = sink.bytes.size();

    // A prefix that ends within the header or the start block is refused. A longer one is a recording cut short,
    // within a record or after one, and holds the ticks whose TICK it has whole.
    RecordHead head;
    REQUIRE_EQ(read_head(sink.bytes.data(), size, head), SL_OK);
    // The records: CONNECTION (2 bytes), AXIS (4: its value takes two), RETRACE (2), TICK (2), END. A prefix's
    // last whole record ends here, from the records' start.
    const size_t ends[] = {0, 0, 2, 2, 2, 2, 6, 6, 8, 8, 10};
    REQUIRE_EQ(head.records + std::size(ends), size);
    for (size_t n = 0; n < size; ++n) {
        const sl_result result = rig.in.replay_start(sink.bytes.data(), n);
        CHECK_EQ(result, n < head.records ? SL_ERROR_INVALID_ARGUMENT : SL_OK);
        if (result != SL_OK)
            continue;
        RecordCounts counts;
        REQUIRE_EQ(check_records({sink.bytes.data(), n}, head, counts), SL_OK);
        CHECK(!counts.complete);
        CHECK_EQ(counts.ticks, uint64_t{n == size - 1 ? 1u : 0u});
        CHECK_EQ(counts.retraces, uint64_t{n >= size - 3 ? 1u : 0u});
        CHECK_EQ(counts.end, head.records + ends[n - head.records]);
        rig.in.begin_tick(0);
        CHECK_EQ(rig.in.replay_active(), n == size - 1); // its one tick, when it has it
        rig.in.replay_stop();
    }
    CHECK_EQ(rig.in.replay_start(nullptr, size), SL_ERROR_INVALID_ARGUMENT);

    Vector<uint8_t> copy;
    REQUIRE(copy.assign(sink.bytes.data(), size));
    copy[0] = 'X';
    CHECK_EQ(rig.in.replay_start(copy.data(), size), SL_ERROR_INVALID_ARGUMENT);
    copy[0] = 'S';
    copy[4] = 3;
    CHECK_EQ(rig.in.replay_start(copy.data(), size), SL_ERROR_UNSUPPORTED);
    copy[4] = 2;
    copy[6] = 3;
    CHECK_EQ(rig.in.replay_start(copy.data(), size), SL_ERROR_UNSUPPORTED);
    copy[6] = 2;
    REQUIRE(copy.push_back(0));
    CHECK_EQ(rig.in.replay_start(copy.data(), size + 1), SL_ERROR_INVALID_ARGUMENT); // after END
    // A marker past the events before it.
    copy[size - 2] = 9;
    CHECK_EQ(rig.in.replay_start(copy.data(), size), SL_ERROR_INVALID_ARGUMENT);

    CHECK_EQ(rig.in.replay_start(sink.bytes.data(), size), SL_OK);
    rig.in.begin_retrace(0);
    // 30000 / 32767 = 0.9156 down: (0.9156 - 0.08) / 0.87 * 100.80 = 96.8 counts.
    CHECK_EQ(rig.retrace(0).axes[SL_INPUT_GC_AXIS_STICK_Y], -97);
    rig.in.begin_tick(0);
    CHECK(rig.in.replay_active());
    rig.in.begin_tick(0);
    CHECK(!rig.in.replay_active());
    rig.in.replay_stop();
}

TEST_CASE("a failed write fails the recording") {
    Rig rig;
    Sink sink;
    sink.fail = true;
    const sl_input_record_desc record = sink.desc();
    REQUIRE_EQ(rig.in.record_start(&record), SL_OK);
    rig.in.begin_tick(0);
    CHECK_EQ(rig.in.record_stop(), SL_ERROR_IO);
    const sl_input_record_desc none{};
    CHECK_EQ(rig.in.record_start(&none), SL_ERROR_INVALID_ARGUMENT);
}

// ---- Saves in a recording ---------------------------------------------------------------------------------------

namespace {

// The library with input, and memory stores closed at the end, so the next case starts clean.
struct Library {
    Vector<sl_save_store> stores;
    Library() {
        sl_init_desc init{};
        init.log_level = SL_LOG_WARN;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    }
    ~Library() {
        for (const sl_save_store store : stores)
            sl_save_store_close(store);
        sl_shutdown();
    }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    sl_save_store memory_store() {
        sl_save_store_desc desc{};
        desc.flags = SL_SAVE_STORE_MEMORY;
        sl_save_store store{};
        REQUIRE_EQ(sl_save_store_open(&desc, &store), SL_OK);
        REQUIRE(stores.push_back(store));
        return store;
    }
};

void write_save(sl_save_store store, const char* name, const char* data) {
    const sl_save_section section{"game", 1, data, std::strlen(data)};
    sl_save_write_desc desc{};
    desc.name = name;
    desc.sections = &section;
    desc.section_count = 1;
    REQUIRE_EQ(sl_save_write(store, &desc), SL_OK);
}

std::vector<uint8_t> exported(sl_save_store store, const char* name) {
    size_t size = 0;
    REQUIRE_EQ(sl_save_export(store, name, nullptr, 0, &size), SL_OK);
    std::vector<uint8_t> bytes(size);
    REQUIRE_EQ(sl_save_export(store, name, bytes.data(), bytes.size(), &size), SL_OK);
    return bytes;
}

std::vector<std::string> names(sl_save_store store) {
    std::vector<std::string> out;
    REQUIRE_EQ(sl_save_list(
                   store,
                   [](void* user, const char* name) {
                       static_cast<std::vector<std::string>*>(user)->push_back(name);
                       return 0;
                   },
                   &out),
               SL_OK);
    return out;
}

// A recording of no ticks with `store`'s saves, zero for none.
std::vector<uint8_t> record_saves(sl_save_store store) {
    Sink sink;
    sl_input_record_desc record = sink.desc();
    record.saves = store;
    REQUIRE_EQ(sl_input_record_start(&record), SL_OK);
    REQUIRE_EQ(sl_input_record_stop(), SL_OK); // no runtime: it ends at once
    return {sink.bytes.begin(), sink.bytes.end()};
}

void put_varint(std::vector<uint8_t>& out, uint64_t v) {
    for (; v >= 0x80; v >>= 7)
        out.push_back(static_cast<uint8_t>(v | 0x80));
    out.push_back(static_cast<uint8_t>(v));
}

// Where a recording's SAVE chunk starts, at its id, or the bytes' size when it has none.
size_t saves_chunk(const std::vector<uint8_t>& bytes) {
    return static_cast<size_t>(std::search(bytes.begin(), bytes.end(), std::begin(chunk_saves), std::end(chunk_saves)) -
                               bytes.begin());
}

} // namespace

TEST_CASE("the saves chunk's bytes") {
    Library library;
    const sl_save_store store = library.memory_store();
    write_save(store, "beta", "second");
    write_save(store, "alpha", "first");
    const std::vector<uint8_t> alpha = exported(store, "alpha");
    const std::vector<uint8_t> beta = exported(store, "beta");

    // SAVE: the count, then each save in sl_save_list's byte order, its name and its container bytes as strings.
    std::vector<uint8_t> body;
    put_varint(body, 2);
    const std::pair<std::string_view, const std::vector<uint8_t>*> saves[] = {{"alpha", &alpha}, {"beta", &beta}};
    for (const auto& [name, container] : saves) {
        put_varint(body, name.size());
        body.insert(body.end(), name.begin(), name.end());
        put_varint(body, container->size());
        body.insert(body.end(), container->begin(), container->end());
    }
    std::vector<uint8_t> expected(std::begin(chunk_saves), std::end(chunk_saves));
    put_varint(expected, body.size());
    expected.insert(expected.end(), body.begin(), body.end());

    const std::vector<uint8_t> bytes = record_saves(store);
    const size_t at = saves_chunk(bytes);
    REQUIRE(at + expected.size() < bytes.size());
    CHECK(std::equal(expected.begin(), expected.end(), bytes.begin() + static_cast<ptrdiff_t>(at)));
    CHECK_EQ(bytes[at + expected.size()], uint8_t{0x00}); // the last chunk, then END
    sl_input_replay_info info{};
    REQUIRE_EQ(sl_input_replay_read_info(bytes.data(), bytes.size(), &info), SL_OK);
    CHECK_EQ(info.has_saves, 1);
    CHECK_EQ(info.save_count, 2u);

    // An empty store: a count of 0. No store: no chunk.
    const std::vector<uint8_t> empty = record_saves(library.memory_store());
    const uint8_t none[] = {'S', 'A', 'V', 'E', 1, 0, 0x00};
    REQUIRE(empty.size() > sizeof none);
    CHECK(std::memcmp(empty.data() + empty.size() - sizeof none, none, sizeof none) == 0);
    REQUIRE_EQ(sl_input_replay_read_info(empty.data(), empty.size(), &info), SL_OK);
    CHECK_EQ(info.has_saves, 1);
    CHECK_EQ(info.save_count, 0u);
    const std::vector<uint8_t> storeless = record_saves({});
    CHECK_EQ(saves_chunk(storeless), storeless.size());
    REQUIRE_EQ(sl_input_replay_read_info(storeless.data(), storeless.size(), &info), SL_OK);
    CHECK_EQ(info.has_saves, 0);
    CHECK_EQ(info.save_count, 0u);

    // A store the list refuses fails the start, with nothing written and no recording.
    const sl_save_store closed = library.memory_store();
    sl_save_store_close(closed);
    library.stores.pop_back();
    Sink sink;
    sl_input_record_desc record = sink.desc();
    record.saves = closed;
    CHECK(sl_input_record_start(&record) != SL_OK);
    CHECK(sink.bytes.empty());
    CHECK_EQ(sl_input_record_stop(), SL_ERROR_NOT_FOUND); // none is running
}

TEST_CASE("a recording's saves import") {
    Library library;
    const sl_save_store store = library.memory_store();
    write_save(store, "alpha", "first");
    write_save(store, "beta", "second");
    write_save(store, "beta", "second, again"); // the newest copy is recorded
    const std::vector<uint8_t> bytes = record_saves(store);

    const sl_save_store seeded = library.memory_store();
    REQUIRE_EQ(sl_input_replay_import_saves(bytes.data(), bytes.size(), seeded), SL_OK);
    CHECK(names(seeded) == names(store));
    CHECK(exported(seeded, "alpha") == exported(store, "alpha"));
    CHECK(exported(seeded, "beta") == exported(store, "beta"));
    sl_save save{};
    REQUIRE_EQ(sl_save_load(seeded, "beta", &save, nullptr), SL_OK);
    sl_save_release(save);

    // No SAVE chunk; not a recording.
    const std::vector<uint8_t> storeless = record_saves({});
    CHECK_EQ(sl_input_replay_import_saves(storeless.data(), storeless.size(), seeded), SL_ERROR_NOT_FOUND);
    const uint8_t junk[] = {'S', 'L', 'I', 'X', 2, 0, 1, 0};
    CHECK_EQ(sl_input_replay_import_saves(junk, sizeof junk, seeded), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_replay_import_saves(nullptr, 0, seeded), SL_ERROR_INVALID_ARGUMENT);

    // A chunk whose saves run past it, by a count of 3, is refused by the reader and the import.
    const size_t at = saves_chunk(bytes);
    REQUIRE(at < bytes.size());
    size_t count_at = at + 4;
    while (bytes[count_at] & 0x80)
        ++count_at;
    ++count_at;
    REQUIRE_EQ(bytes[count_at], uint8_t{2});
    std::vector<uint8_t> bad = bytes;
    bad[count_at] = 3;
    sl_input_replay_info info{};
    CHECK_EQ(sl_input_replay_read_info(bad.data(), bad.size(), &info), SL_ERROR_INVALID_ARGUMENT);
    const sl_save_store untouched = library.memory_store();
    CHECK_EQ(sl_input_replay_import_saves(bad.data(), bad.size(), untouched), SL_ERROR_INVALID_ARGUMENT);
    CHECK(names(untouched).empty());

    // A container the store refuses: the saves before it are imported, and the store's error returned.
    bad = bytes;
    bad[bad.size() - 2] ^= 0xFF; // in beta's container, the last save's, before END
    const sl_save_store partial = library.memory_store();
    const sl_result refused = sl_input_replay_import_saves(bad.data(), bad.size(), partial);
    CHECK(refused != SL_OK);
    CHECK(refused != SL_ERROR_NOT_FOUND);
    CHECK(names(partial) == std::vector<std::string>{"alpha"});
}

TEST_CASE("a script's close") {
    Library library;
    sl_input_script_error error{};
    const char refused[] = "0 0 add gamepad\n4 close now\n";
    const sl_input_script_desc bad{refused, sizeof refused - 1, {}};
    CHECK_EQ(sl_input_script_load(&bad, &error), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(error.line, 2u);
    CHECK(error.message && std::strcmp(error.message, "close takes nothing after it") == 0);
    CHECK_EQ(sl_input_script_is_loaded(), 0);
    // Not a device step: a script of a close alone loads.
    const char script[] = "4 close\n";
    const sl_input_script_desc good{script, sizeof script - 1, {}};
    CHECK_EQ(sl_input_script_load(&good, &error), SL_OK);
    CHECK_EQ(sl_input_script_is_loaded(), 1);
}

// ---- Overflow, threads and allocation -------------------------------------------------------------------------

TEST_CASE("a full queue delays changes, keeping the latest state") {
    sl_input_desc desc{};
    desc.event_capacity = 4;
    Rig rig(desc);
    const sl_input_device pad = rig.add(0); // connection: 1 event
    for (int32_t i = 0; i < 40; ++i)
        rig.axis(pad, 10 + static_cast<uint64_t>(i), SL_INPUT_GAMEPAD_LEFT_X, i * 800);
    rig.button(pad, 60, SL_INPUT_GAMEPAD_SOUTH, true);
    for (int i = 0; i < 20; ++i) {
        rig.in.begin_tick(1000);
        rig.in.update();
    }
    const sl_input_gc_pad p = rig.pad();
    CHECK_EQ(p.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
    CHECK_EQ(p.stick_x, int8_t{101}); // 39 * 800 = 31200, past the saturation
}

TEST_CASE("the main side and the game side run on different threads") {
    Rig rig;
    const sl_input_device pad = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 9, SL_INPUT_DEVICE_CAN_RUMBLE);
    constexpr uint64_t events = 20000;
    std::atomic<uint64_t> produced{0};
    std::atomic<bool> done{false};
    std::atomic<uint64_t> pressed{0};

    std::thread game([&] {
        while (!done.load(std::memory_order_acquire)) {
            const uint64_t now = produced.load(std::memory_order_acquire);
            rig.in.begin_retrace(now);
            rig.in.begin_tick(now);
            sl_input_state s{};
            (void)rig.in.read(0, SL_INPUT_VIEW_TICK, &s);
            pressed.fetch_add(s.pressed ? 1 : 0, std::memory_order_relaxed);
            (void)rig.in.rumble(0, (now & 1) ? SL_INPUT_RUMBLE_START : SL_INPUT_RUMBLE_STOP);
        }
    });
    for (uint64_t i = 1; i <= events; ++i) {
        rig.button(pad, i, SL_INPUT_GAMEPAD_SOUTH, (i & 1) != 0);
        rig.axis(pad, i, SL_INPUT_GAMEPAD_LEFT_X, static_cast<int32_t>(i % 32768));
        produced.store(i, std::memory_order_release);
        if (i % 64 == 0)
            rig.in.update();
    }
    // Give the game thread a chance to run before stopping it: on a loaded CI worker, done can be set before the
    // thread is ever scheduled, making the check below flake even though the handoff itself works.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (pressed.load(std::memory_order_relaxed) == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    done.store(true, std::memory_order_release);
    game.join();
    CHECK(pressed.load(std::memory_order_relaxed) > 0);

    // Everything sent arrives.
    for (int i = 0; i < 8; ++i) {
        rig.in.update();
        rig.in.begin_tick(events);
    }
    const sl_input_gc_pad p = rig.pad();
    CHECK_EQ(p.buttons, uint16_t{0}); // the last event released it
    CHECK_EQ(p.stick_x, int8_t{61});  // 20000 / 32767 = 0.6104: (0.6104 - 0.08) / 0.87 * 100.80 = 61.45
}

TEST_CASE("steady state does not allocate") {
    Rig rig;
    const sl_input_device pad = rig.add(0, SL_INPUT_DEVICE_GAMEPAD, 0, SL_INPUT_DEVICE_CAN_RUMBLE);
    const sl_input_device kb = rig.add(0, SL_INPUT_DEVICE_KEYBOARD);
    static uint8_t buffer[1 << 16];
    static size_t used = 0;
    const sl_input_record_desc record{.write =
                                          [](void*, const void* data, size_t size) {
                                              if (used + size > sizeof buffer)
                                                  return 0;
                                              std::memcpy(buffer + used, data, size);
                                              used += size;
                                              return 1;
                                          },
                                      .user = nullptr,
                                      .port_data = nullptr,
                                      .port_data_size = 0,
                                      .saves = {}};
    sl_mem_thread_reset();
    REQUIRE_EQ(rig.in.record_start(&record), SL_OK);
    for (uint64_t i = 0; i < 2000; ++i) {
        rig.button(pad, i * 10, static_cast<uint16_t>(i % 4), (i & 2) != 0);
        rig.axis(pad, i * 10 + 1, SL_INPUT_GAMEPAD_LEFT_Y, static_cast<int32_t>(i * 13 % 65535) - 32767);
        rig.key(kb, i * 10 + 2, SL_INPUT_KEY_SPACE, (i & 4) != 0);
        if (i % 3 == 0)
            rig.in.begin_retrace(i * 10);
        if (i % 9 == 0) {
            rig.in.begin_tick(i * 10);
            (void)rig.in.rumble(0, (i & 8) ? SL_INPUT_RUMBLE_START : SL_INPUT_RUMBLE_STOP);
        }
        rig.in.update();
    }
    REQUIRE_EQ(rig.in.record_stop(), SL_OK);
    CHECK_EQ(sl_mem_thread_allocations(), uint64_t{0});
    CHECK(used > 1000);
    REQUIRE_EQ(rig.in.replay_start(buffer, used), SL_OK);
    for (int i = 0; i < 300; ++i) {
        rig.in.begin_retrace(0);
        rig.in.begin_tick(0);
    }
    CHECK_EQ(sl_mem_thread_allocations(), uint64_t{0});
}

TEST_CASE("shared seating: keyboard and first gamepad share player 1 while extra controllers join co-op") {
    Rig rig;
    REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_SHARED, 0), SL_OK);
    CHECK_EQ(rig.in.seating(), SL_INPUT_SEATING_SHARED);

    // Gamepad 1 arrives first, then keyboard arrives: keyboard ALSO joins Port 0 (no single-player lockout!).
    const sl_input_device pad1 = rig.add(1, SL_INPUT_DEVICE_GAMEPAD, 1001);
    const sl_input_device kb = rig.add(2, SL_INPUT_DEVICE_KEYBOARD, 2001);
    const sl_input_device pad2 = rig.add(3, SL_INPUT_DEVICE_GAMEPAD, 1002);
    CHECK_EQ(rig.in.device_port(pad1), 0u);
    CHECK_EQ(rig.in.device_port(kb), 0u);
    CHECK_EQ(rig.in.device_port(pad2), 1u);
    CHECK_EQ(rig.in.port_device_count(0), 2u);
    CHECK_EQ(rig.in.port_device_count(1), 1u);

    // Both keyboard and Gamepad 1 drive Player 1 simultaneously; Gamepad 2 drives Player 2.
    rig.key(kb, 4, SL_INPUT_KEY_SPACE, true);
    rig.button(pad1, 4, SL_INPUT_GAMEPAD_WEST, true);
    rig.button(pad2, 4, SL_INPUT_GAMEPAD_SOUTH, true);
    rig.in.begin_tick(10);
    CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_A | SL_INPUT_GC_BUTTON_B});
    CHECK_EQ(rig.pad(1).buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
}

TEST_CASE("controller type detection, manual override, native labels, and presets round-trip") {
    sonar::test::TempDir tmp("input_presets");
    sl_init_desc init{};
    init.log_level = SL_LOG_WARN;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    const std::string tmp_path = tmp.str();
    sl_fs_desc fs{};
    fs.user_root = tmp_path.c_str();
    REQUIRE_EQ(sl_fs_init(&fs), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);

    // Name heuristics auto-detect PlayStation & Switch when controller_type is UNKNOWN.
    sl_input_device_desc ps_desc{};
    ps_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
    ps_desc.backend_id = 10;
    ps_desc.persistent_id = 10;
    ps_desc.name = "Sony DualSense Wireless Controller";
    const sl_input_device ps = sl_input_device_add(&ps_desc, 0);
    REQUIRE(ps.id != 0);

    sl_input_device_info info{};
    REQUIRE_EQ(sl_input_device_get_info(ps, &info), SL_OK);
    CHECK_EQ(info.detected_type, SL_INPUT_CONTROLLER_PLAYSTATION);
    CHECK_EQ(info.controller_type, SL_INPUT_CONTROLLER_PLAYSTATION);
    CHECK_EQ(std::string(sl_input_controller_type_name(info.controller_type)), "PlayStation");
    CHECK_EQ(std::string(sl_input_button_label(SL_INPUT_CONTROLLER_PLAYSTATION, SL_INPUT_GAMEPAD_SOUTH)), "Cross");
    CHECK_EQ(std::string(sl_input_button_label(SL_INPUT_CONTROLLER_XBOX, SL_INPUT_GAMEPAD_SOUTH)), "A");
    CHECK_EQ(std::string(sl_input_button_label(SL_INPUT_CONTROLLER_NINTENDO_SWITCH, SL_INPUT_GAMEPAD_SOUTH)), "B");
    CHECK_EQ(std::string(sl_input_axis_label(SL_INPUT_CONTROLLER_PLAYSTATION, SL_INPUT_GAMEPAD_LEFT_TRIGGER)), "L2");

    // Manual override changes effective controller_type while preserving detected_type.
    REQUIRE_EQ(sl_input_device_set_controller_type(ps, SL_INPUT_CONTROLLER_GAMECUBE), SL_OK);
    REQUIRE_EQ(sl_input_device_get_info(ps, &info), SL_OK);
    CHECK_EQ(info.detected_type, SL_INPUT_CONTROLLER_PLAYSTATION);
    CHECK_EQ(info.controller_type, SL_INPUT_CONTROLLER_GAMECUBE);
    // Reset to auto with UNKNOWN.
    REQUIRE_EQ(sl_input_device_set_controller_type(ps, SL_INPUT_CONTROLLER_UNKNOWN), SL_OK);
    REQUIRE_EQ(sl_input_device_get_info(ps, &info), SL_OK);
    CHECK_EQ(info.controller_type, SL_INPUT_CONTROLLER_PLAYSTATION);

    // Built-in presets list and apply.
    sl_input_preset_info presets[16]{};
    const uint32_t builtin_count = sl_input_preset_list(SL_INPUT_PROFILE_GAMECUBE, presets, 16);
    CHECK(builtin_count >= 5u);
    REQUIRE_EQ(sl_input_device_apply_preset(ps, "GameCube Positional", 0), SL_OK);
    sl_input_binding got[SL_INPUT_MAX_BINDINGS];
    sl_input_profile prof = SL_INPUT_PROFILE_NONE;
    const uint32_t bound = sl_input_device_get_bindings(ps, &prof, got, SL_INPUT_MAX_BINDINGS);
    CHECK_EQ(prof, SL_INPUT_PROFILE_GAMECUBE);
    CHECK(bound > 0u);

    // Save custom user preset, verify it lists, loads, applies, and deletes.
    REQUIRE_EQ(sl_input_preset_save("My PSO Layout", SL_INPUT_PROFILE_GAMECUBE, got, bound), SL_OK);
    const uint32_t after_save = sl_input_preset_list(SL_INPUT_PROFILE_GAMECUBE, presets, 16);
    CHECK_EQ(after_save, builtin_count + 1);
    sl_input_binding loaded[SL_INPUT_MAX_BINDINGS];
    uint32_t loaded_count = 0;
    REQUIRE_EQ(
        sl_input_preset_load("My PSO Layout", SL_INPUT_PROFILE_GAMECUBE, loaded, SL_INPUT_MAX_BINDINGS, &loaded_count),
        SL_OK);
    CHECK_EQ(loaded_count, bound);
    const uint32_t expected_defaults = sl_input_default_bindings_for_type(
        SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_CONTROLLER_PLAYSTATION, SL_INPUT_DEVICE_GAMEPAD, nullptr, 0);
    REQUIRE_EQ(sl_input_device_reset_bindings(ps, 0), SL_OK);
    CHECK_EQ(sl_input_device_get_bindings(ps, &prof, got, SL_INPUT_MAX_BINDINGS), expected_defaults);
    REQUIRE_EQ(sl_input_preset_delete("My PSO Layout"), SL_OK);
    CHECK_EQ(sl_input_preset_list(SL_INPUT_PROFILE_GAMECUBE, presets, 16), builtin_count);

    sl_shutdown();
}

TEST_CASE("device pulse rumble, shared seating Start rejoin, and independent identical controller persistence") {
    // 1. Pulse rumble starts, scales by strength, and expires cleanly at deadline.
    {
        struct RumbleLog {
            float last_intensity = -1.0f;
            int last_hard = -1;
            int calls = 0;
            static void fn(void* user, sl_input_device, uint64_t, float intensity, int hard_stop) {
                auto* log = static_cast<RumbleLog*>(user);
                log->last_intensity = intensity;
                log->last_hard = hard_stop;
                ++log->calls;
            }
        } log;
        sl_input_backend backend{};
        backend.rumble = RumbleLog::fn;
        backend.user = &log;
        sl_input_desc desc{};
        desc.backend = &backend;
        sonar::input::Input in;
        REQUIRE_EQ(in.init(&desc), SL_OK);
        sl_input_device_desc pad_desc{};
        pad_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
        pad_desc.caps = SL_INPUT_DEVICE_CAN_RUMBLE;
        pad_desc.backend_id = 42;
        pad_desc.persistent_id = 42;
        const sl_input_device pad = in.device_add(&pad_desc, 0);
        REQUIRE(pad.id != 0);
        REQUIRE_EQ(in.port_set_rumble_strength(0, 0.5f), SL_OK);
        REQUIRE_EQ(in.device_pulse_rumble(pad, 0.8f, 150, 1000000000ull), SL_OK);
        CHECK_EQ(log.calls, 1);
        CHECK(std::fabs(log.last_intensity - 0.4f) < 1e-5f);
        // Before expiry: stays on.
        in.update(1100000000ull);
        CHECK_EQ(log.calls, 1);
        // At/after expiry: turns off.
        in.update(1150000000ull);
        CHECK_EQ(log.calls, 2);
        CHECK_EQ(log.last_intensity, 0.0f);
        CHECK_EQ(in.device_pulse_rumble(pad, 0.5f, 0, 1200000000ull), SL_ERROR_INVALID_ARGUMENT);
    }

    // 2. In shared seating, an unassigned device rejoins the next free port on Start / Enter.
    {
        Rig rig;
        REQUIRE_EQ(rig.in.set_seating(SL_INPUT_SEATING_SHARED, 0), SL_OK);
        const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD, 10);
        const sl_input_device pad1 = rig.add(2, SL_INPUT_DEVICE_GAMEPAD, 11);
        const sl_input_device pad2 = rig.add(3, SL_INPUT_DEVICE_GAMEPAD, 12);
        CHECK_EQ(rig.in.device_port(kb), 0u);
        CHECK_EQ(rig.in.device_port(pad1), 0u);
        CHECK_EQ(rig.in.device_port(pad2), 1u);
        // Pad 2 drops out to unassigned, then presses Start to rejoin Port 1.
        REQUIRE_EQ(rig.in.device_set_port(pad2, SL_INPUT_PORT_NONE, 4), SL_OK);
        CHECK_EQ(rig.in.device_port(pad2), SL_INPUT_PORT_NONE);
        rig.button(pad2, 5, SL_INPUT_GAMEPAD_START, true);
        CHECK_EQ(rig.in.device_port(pad2), 1u);
        // Keyboard drops out, then presses Return to claim Port 2 (lowest empty port).
        REQUIRE_EQ(rig.in.device_set_port(kb, SL_INPUT_PORT_NONE, 6), SL_OK);
        rig.key(kb, 7, SL_INPUT_KEY_RETURN, true);
        CHECK_EQ(rig.in.device_port(kb), 2u);
    }

    // 3. Two identical controllers (same product GUID, distinct persistent_id) persist presets & types independently.
    {
        sl_init_desc init{};
        init.log_level = SL_LOG_WARN;
        init.flags = SL_INIT_NO_LOG_FILE;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
        REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
        REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);

        sl_input_device_desc p1_desc{};
        p1_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
        p1_desc.backend_id = 1;
        p1_desc.persistent_id = 0x1111222233334444ull;
        p1_desc.name = "DualSense Wireless Controller";
        p1_desc.product = "030000004c050000e60c000000016800";

        sl_input_device_desc p2_desc = p1_desc;
        p2_desc.backend_id = 2;
        p2_desc.persistent_id = 0x5555666677778888ull;

        const sl_input_device pad1 = sl_input_device_add(&p1_desc, 1);
        const sl_input_device pad2 = sl_input_device_add(&p2_desc, 2);
        REQUIRE(pad1.id != 0);
        REQUIRE(pad2.id != 0);

        REQUIRE_EQ(sl_input_device_apply_preset(pad1, "Modern (Xbox / PS)", 3), SL_OK);
        REQUIRE_EQ(sl_input_device_apply_preset(pad2, "Nintendo Switch", 4), SL_OK);
        REQUIRE_EQ(sl_input_device_set_controller_type(pad1, SL_INPUT_CONTROLLER_PLAYSTATION), SL_OK);
        REQUIRE_EQ(sl_input_device_set_controller_type(pad2, SL_INPUT_CONTROLLER_NINTENDO_SWITCH), SL_OK);

        char saved[8192];
        size_t saved_len = 0;
        REQUIRE_EQ(sl_settings_save_text(saved, sizeof saved, &saved_len), SL_OK);
        sl_shutdown();

        // Restart and reconnect in reverse order: each controller restores its own preset & type.
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_settings_load_text(saved, saved_len, nullptr), SL_OK);
        REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
        REQUIRE_EQ(sl_input_settings_bind(), SL_OK);
        REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PLUG, 0), SL_OK);

        const sl_input_device pad2_back = sl_input_device_add(&p2_desc, 10);
        const sl_input_device pad1_back = sl_input_device_add(&p1_desc, 11);
        sl_input_device_info i1{}, i2{};
        REQUIRE_EQ(sl_input_device_get_info(pad1_back, &i1), SL_OK);
        REQUIRE_EQ(sl_input_device_get_info(pad2_back, &i2), SL_OK);
        CHECK_EQ(i1.controller_type, SL_INPUT_CONTROLLER_PLAYSTATION);
        CHECK_EQ(i2.controller_type, SL_INPUT_CONTROLLER_NINTENDO_SWITCH);

        // Press South on both: Modern maps South->A, Switch maps South->B.
        const sl_input_event ev_down{12, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, 1};
        REQUIRE_EQ(sl_input_device_event(pad2_back, &ev_down), SL_OK);
        REQUIRE_EQ(sl_input_device_event(pad1_back, &ev_down), SL_OK);
        sl_input_begin_tick(20);
        sl_input_gc_pad g0{}, g1{};
        REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &g0), SL_OK);
        REQUIRE_EQ(sl_input_gc_read(1, SL_INPUT_VIEW_TICK, &g1), SL_OK);
        CHECK_EQ(g0.buttons, uint16_t{SL_INPUT_GC_BUTTON_B}); // pad2_back on port 0 = Switch
        CHECK_EQ(g1.buttons, uint16_t{SL_INPUT_GC_BUTTON_A}); // pad1_back on port 1 = Modern
        sl_shutdown();
    }
}

TEST_CASE("sl_input_split_shared_port: activity retention, keyboard+mouse pairing, no-ops, and shared script routing") {
    // 1. Uninitialized returns SL_ERROR_NOT_INITIALIZED and clears outputs.
    {
        sl_input_device moved{99};
        uint32_t target = 7;
        CHECK_EQ(sl_input_split_shared_port(0, 0, &moved, &target), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(moved.id, 0u);
        CHECK_EQ(target, SL_INPUT_PORT_NONE);
    }

    // 2. Single device, keyboard+mouse alone, lone mouse+gamepad, invalid port, and no free port are clean no-ops.
    {
        sl_init_desc init{};
        init.log_level = SL_LOG_ERROR;
        init.flags = SL_INIT_NO_LOG_FILE;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
        REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_SHARED, 0), SL_OK);

        sl_input_device moved{99};
        uint32_t target = 7;
        CHECK_EQ(sl_input_split_shared_port(4, 1, &moved, &target), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_input_split_shared_port(0, 1, &moved, &target), SL_ERROR_NOT_FOUND);

        auto add_dev = [](sl_input_device_kind kind, uint64_t bid) {
            sl_input_device_desc d{};
            d.kind = kind;
            d.backend_id = bid;
            d.persistent_id = bid;
            return sl_input_device_add(&d, 1);
        };
        const sl_input_device mouse = add_dev(SL_INPUT_DEVICE_MOUSE, 10);
        const sl_input_device pad1 = add_dev(SL_INPUT_DEVICE_GAMEPAD, 11);
        REQUIRE(mouse.id != 0);
        REQUIRE(pad1.id != 0);
        CHECK_EQ(sl_input_device_get_port(mouse), 0u);
        CHECK_EQ(sl_input_device_get_port(pad1), 0u);
        // Lone mouse without a keyboard does not form a splittable group.
        CHECK_EQ(sl_input_split_shared_port(0, 2, &moved, &target), SL_ERROR_NOT_FOUND);

        // Remove pad1, add keyboard -> Keyboard + Mouse alone is 1 group -> no split.
        REQUIRE_EQ(sl_input_device_remove(pad1, 3), SL_OK);
        const sl_input_device kb = add_dev(SL_INPUT_DEVICE_KEYBOARD, 12);
        REQUIRE(kb.id != 0);
        CHECK_EQ(sl_input_split_shared_port(0, 4, &moved, &target), SL_ERROR_NOT_FOUND);

        // Add gamepad back (same persistent_id to reclaim Port 0) -> Keyboard + Mouse + Gamepad sharing Port 0 with no
        // presses yet: tie-breaker keeps Keyboard + Mouse on Port 0 and moves Gamepad to Port 1.
        const sl_input_device pad = add_dev(SL_INPUT_DEVICE_GAMEPAD, 11);
        REQUIRE(pad.id != 0);
        CHECK_EQ(sl_input_device_get_port(pad), 0u);
        REQUIRE_EQ(sl_input_split_shared_port(0, 5, &moved, &target), SL_OK);
        CHECK_EQ(moved.id, pad.id);
        CHECK_EQ(target, 1u);
        CHECK_EQ(sl_input_device_get_port(kb), 0u);
        CHECK_EQ(sl_input_device_get_port(mouse), 0u);
        CHECK_EQ(sl_input_device_get_port(pad), 1u);

        // Put pad back on Port 0, press a gamepad button more recently than keyboard:
        // Gamepad stays on Port 0, BOTH Keyboard AND Mouse move together to Port 1.
        REQUIRE_EQ(sl_input_device_set_port(pad, 0, 6), SL_OK);
        const sl_input_event kb_down{10, SL_INPUT_EVENT_KEY, SL_INPUT_KEY_SPACE, 1};
        const sl_input_event kb_up{11, SL_INPUT_EVENT_KEY, SL_INPUT_KEY_SPACE, 0};
        const sl_input_event pad_down{20, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, 1};
        const sl_input_event pad_up{21, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, 0};
        REQUIRE_EQ(sl_input_device_event(kb, &kb_down), SL_OK);
        REQUIRE_EQ(sl_input_device_event(kb, &kb_up), SL_OK);
        REQUIRE_EQ(sl_input_device_event(pad, &pad_down), SL_OK);
        REQUIRE_EQ(sl_input_device_event(pad, &pad_up), SL_OK);
        REQUIRE_EQ(sl_input_split_shared_port(0, 22, &moved, &target), SL_OK);
        CHECK_EQ(moved.id, kb.id);
        CHECK_EQ(target, 1u);
        CHECK_EQ(sl_input_device_get_port(pad), 0u);
        CHECK_EQ(sl_input_device_get_port(kb), 1u);
        CHECK_EQ(sl_input_device_get_port(mouse), 1u);

        // Put kb + mouse back on Port 0, click mouse more recently than gamepad -> kb+mouse stay on Port 0, pad moves.
        REQUIRE_EQ(sl_input_device_set_port(kb, 0, 23), SL_OK);
        REQUIRE_EQ(sl_input_device_set_port(mouse, 0, 23), SL_OK);
        const sl_input_event m_down{30, SL_INPUT_EVENT_MOUSE_BUTTON, 1, 1};
        const sl_input_event m_up{31, SL_INPUT_EVENT_MOUSE_BUTTON, 1, 0};
        REQUIRE_EQ(sl_input_device_event(mouse, &m_down), SL_OK);
        REQUIRE_EQ(sl_input_device_event(mouse, &m_up), SL_OK);
        REQUIRE_EQ(sl_input_split_shared_port(0, 32, &moved, &target), SL_OK);
        CHECK_EQ(moved.id, pad.id);
        CHECK_EQ(target, 1u);
        CHECK_EQ(sl_input_device_get_port(kb), 0u);
        CHECK_EQ(sl_input_device_get_port(mouse), 0u);
        CHECK_EQ(sl_input_device_get_port(pad), 1u);

        // Fill all 4 ports (pad2 shares Port 0 with kb+mouse, pad is on Port 1, pad3 on Port 2, pad4 on Port 3)
        // so no free port remains -> SL_ERROR_NOT_FOUND even though Port 0 is shared.
        const sl_input_device pad2 = add_dev(SL_INPUT_DEVICE_GAMEPAD, 14);
        const sl_input_device pad3 = add_dev(SL_INPUT_DEVICE_GAMEPAD, 15);
        const sl_input_device pad4 = add_dev(SL_INPUT_DEVICE_GAMEPAD, 16);
        REQUIRE(pad2.id != 0);
        REQUIRE(pad3.id != 0);
        REQUIRE(pad4.id != 0);
        CHECK_EQ(sl_input_device_get_port(pad2), 0u);
        CHECK_EQ(sl_input_device_get_port(pad3), 2u);
        CHECK_EQ(sl_input_device_get_port(pad4), 3u);
        CHECK_EQ(sl_input_split_shared_port(0, 34, &moved, &target), SL_ERROR_NOT_FOUND);

        // Two gamepads sharing Port 0 (pad2 and pad4) while Port 3 is free: most recently active stays on Port 0.
        REQUIRE_EQ(sl_input_device_remove(kb, 35), SL_OK);
        REQUIRE_EQ(sl_input_device_remove(mouse, 35), SL_OK);
        REQUIRE_EQ(sl_input_device_set_port(pad4, 0, 36), SL_OK);
        const sl_input_event p4_down{40, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_START, 1};
        const sl_input_event p4_up{41, SL_INPUT_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_START, 0};
        REQUIRE_EQ(sl_input_device_event(pad4, &p4_down), SL_OK);
        REQUIRE_EQ(sl_input_device_event(pad4, &p4_up), SL_OK);
        REQUIRE_EQ(sl_input_split_shared_port(0, 42, &moved, &target), SL_OK);
        CHECK_EQ(moved.id, pad2.id);
        CHECK_EQ(target, 3u);
        CHECK_EQ(sl_input_device_get_port(pad4), 0u);
        CHECK_EQ(sl_input_device_get_port(pad2), 3u);

        sl_shutdown();
    }

    // 3. Default keyboard Cancel/Back binds Q, Backspace, and Escape to GC B.
    {
        Rig rig;
        const sl_input_device kb = rig.add(1, SL_INPUT_DEVICE_KEYBOARD);
        for (uint16_t key :
             {uint16_t{SL_INPUT_KEY_Q}, uint16_t{SL_INPUT_KEY_BACKSPACE}, uint16_t{SL_INPUT_KEY_ESCAPE}}) {
            static uint64_t t = 10;
            rig.key(kb, t, key, true);
            rig.in.begin_tick(t + 1);
            CHECK_EQ(rig.pad(0).buttons, uint16_t{SL_INPUT_GC_BUTTON_B});
            rig.key(kb, t + 2, key, false);
            rig.in.begin_tick(t + 3);
            CHECK_EQ(rig.pad(0).buttons, 0u);
            t += 10;
        }
    }

    // 4. `seats shared` script pumps lazily so mid-run sl_input_split_shared_port routes later steps to the new port.
    {
        sl_init_desc init{};
        init.log_level = SL_LOG_ERROR;
        init.flags = SL_INIT_NO_LOG_FILE;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
        const char script[] = "seats shared\n"
                              "0 0 add keyboard\n"
                              "0 1 add gamepad\n"
                              "1 0 press space\n"
                              "2 0 release space\n"
                              "4 1 press south\n"
                              "5 1 release south\n";
        const sl_input_script_desc sdesc{script, sizeof script - 1, {60, 1}};
        REQUIRE_EQ(sl_input_script_load(&sdesc, nullptr), SL_OK);
        CHECK_EQ(sl_input_get_seating(), SL_INPUT_SEATING_SHARED);
        sl_input_device devs[2]{};
        REQUIRE_EQ(sl_input_device_list(devs, 2), 2u);
        CHECK_EQ(sl_input_device_get_port(devs[0]), 0u);
        CHECK_EQ(sl_input_device_get_port(devs[1]), 0u);

        // Advance to retrace 2: keyboard pressed Space on Port 0, gamepad has not pressed yet.
        const uint64_t t2 = sl_rate_time_ns(sl_rate{60, 1}, 2);
        sl_input_begin_tick(t2);
        CHECK_EQ(sl_input_port_is_connected(0, SL_INPUT_VIEW_TICK), 1);
        CHECK_EQ(sl_input_port_is_connected(1, SL_INPUT_VIEW_TICK), 0);

        // Mid-run split keeps active keyboard on Port 0 and moves gamepad to Port 1.
        sl_input_device moved{};
        uint32_t target = SL_INPUT_PORT_NONE;
        REQUIRE_EQ(sl_input_split_shared_port(0, t2, &moved, &target), SL_OK);
        CHECK_EQ(moved.id, devs[1].id);
        CHECK_EQ(target, 1u);

        // Advance to retrace 4: gamepad's scripted `press south` lands on Port 1, not Port 0.
        const uint64_t t4 = sl_rate_time_ns(sl_rate{60, 1}, 4);
        sl_input_begin_tick(t4);
        sl_input_gc_pad p0{}, p1{};
        REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &p0), SL_OK);
        REQUIRE_EQ(sl_input_gc_read(1, SL_INPUT_VIEW_TICK, &p1), SL_OK);
        CHECK_EQ(p0.connected, 1);
        CHECK_EQ(p0.buttons, 0u);
        CHECK_EQ(p1.connected, 1);
        CHECK_EQ(p1.buttons, uint16_t{SL_INPUT_GC_BUTTON_A});
        sl_shutdown();
    }
}

TEST_CASE("port-registered presets, custom control labels, effective bindings, and Escape seating work") {
    sl_init_desc init{};
    init.log_level = SL_LOG_ERROR;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);

    // Custom control labels override built-in labels and clear back to built-in when NULL/empty.
    const uint16_t ctrl_start = SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START);
    CHECK_EQ(std::string(sl_input_control_label(SL_INPUT_PROFILE_GAMECUBE, ctrl_start)), "Start");
    REQUIRE_EQ(sl_input_set_control_label(SL_INPUT_PROFILE_GAMECUBE, ctrl_start, "Start (Main Menu)"), SL_OK);
    CHECK_EQ(std::string(sl_input_control_label(SL_INPUT_PROFILE_GAMECUBE, ctrl_start)), "Start (Main Menu)");
    REQUIRE_EQ(sl_input_set_control_label(SL_INPUT_PROFILE_GAMECUBE, ctrl_start, nullptr), SL_OK);
    CHECK_EQ(std::string(sl_input_control_label(SL_INPUT_PROFILE_GAMECUBE, ctrl_start)), "Start");

    // Cannot overwrite a fixed library preset name.
    const sl_input_binding custom_kb[] = {
        {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A), 0, {{SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_DOWN}}},
        {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_B), 0, {{SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_LEFT}}},
        {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START), 0, {{SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_ESCAPE}}},
    };
    CHECK_EQ(sl_input_register_preset("Keyboard Standard", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD,
                                      custom_kb, 3, 1),
             SL_ERROR_INVALID_ARGUMENT);

    // Registering a default keyboard preset makes it the recommended keyboard layout and protects it as read-only.
    REQUIRE_EQ(sl_input_register_preset("PSO PC", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD, custom_kb, 3, 1),
               SL_OK);
    sl_input_preset_info presets[16]{};
    const uint32_t preset_count = sl_input_preset_list(SL_INPUT_PROFILE_GAMECUBE, presets, 16);
    REQUIRE(preset_count >= 1u);
    CHECK_EQ(std::string(presets[0].name), "PSO PC");
    CHECK_EQ(presets[0].builtin, 1);
    CHECK_EQ(presets[0].device_kind, SL_INPUT_DEVICE_KEYBOARD);
    CHECK_EQ(sl_input_preset_save("PSO PC", SL_INPUT_PROFILE_GAMECUBE, custom_kb, 3), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_input_preset_delete("PSO PC"), SL_ERROR_INVALID_ARGUMENT);

    sl_input_binding loaded[SL_INPUT_MAX_BINDINGS]{};
    uint32_t loaded_count = 0;
    REQUIRE_EQ(sl_input_preset_load("PSO PC", SL_INPUT_PROFILE_GAMECUBE, loaded, SL_INPUT_MAX_BINDINGS, &loaded_count),
               SL_OK);
    CHECK_EQ(loaded_count, 3u);
    CHECK_EQ(sl_input_default_bindings_for_type(SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_CONTROLLER_UNKNOWN,
                                                SL_INPUT_DEVICE_KEYBOARD, loaded, SL_INPUT_MAX_BINDINGS),
             3u);

    // Escape claims a keyboard seat in SL_INPUT_SEATING_PRESS mode, and sl_input_device_get_effective_bindings works.
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    sl_input_device_desc kb_desc{};
    kb_desc.kind = SL_INPUT_DEVICE_KEYBOARD;
    kb_desc.backend_id = 1;
    const sl_input_device kb = sl_input_device_add(&kb_desc, 0);
    REQUIRE(kb.id != 0);
    CHECK_EQ(sl_input_device_get_port(kb), SL_INPUT_PORT_NONE);

    REQUIRE_EQ(sl_input_device_apply_preset(kb, "PSO PC", 5), SL_OK);
    CHECK_EQ(sl_input_device_get_effective_bindings(kb, loaded, SL_INPUT_MAX_BINDINGS), 3u);

    sl_input_event ev{};
    ev.time_ns = 10;
    ev.type = SL_INPUT_EVENT_KEY;
    ev.code = SL_INPUT_KEY_ESCAPE;
    ev.value = 1;
    REQUIRE_EQ(sl_input_device_event(kb, &ev), SL_OK);
    CHECK_EQ(sl_input_device_get_port(kb), 0u);
    sl_input_begin_tick(11);
    sl_input_gc_pad pad{};
    REQUIRE_EQ(sl_input_gc_read(0, SL_INPUT_VIEW_TICK, &pad), SL_OK);
    CHECK_EQ(pad.buttons, uint16_t{SL_INPUT_GC_BUTTON_START});

    // sl_shutdown clears registered presets and custom control labels.
    sl_shutdown();
    CHECK(sl_input_default_bindings_for_type(SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_CONTROLLER_UNKNOWN,
                                             SL_INPUT_DEVICE_KEYBOARD, loaded, SL_INPUT_MAX_BINDINGS) > 3u);
}
