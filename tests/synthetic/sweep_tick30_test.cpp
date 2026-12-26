// SPDX-License-Identifier: GPL-3.0-or-later
// The frame-rate sweep on the tick30 test program: the same input sequence at every presentation rate
// gives the same simulation state and the same recorded frame per tick (requirement 1), live and replayed, and
// presented images never step back in simulation time. Deterministic mode runs the rates in virtual time; one uncapped
// run uses the host's.
#include "scene.h"

#include "sl_test.hpp"

#include <sonar/input.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

constexpr uint32_t ticks = 120; // four seconds of simulation, four turns of the input script

struct Rate {
    const char* name;
    sl_rate rate;
};

constexpr Rate rates[] = {
    {"30 Hz", {30, 1}},   {"60 Hz", {60, 1}},   {"90 Hz", {90, 1}},   {"120 Hz", {120, 1}},
    {"144 Hz", {144, 1}}, {"240 Hz", {240, 1}}, {"360 Hz", {360, 1}}, {"interpolation off", {0, 0}},
};

std::unique_ptr<tick30_result> run(sl_rate rate, const tick30_result* replay = nullptr, int record = 0) {
    tick30_options options{};
    options.ticks = ticks;
    options.present_rate = rate;
    options.deterministic = 1;
    options.record = record;
    if (replay) {
        options.replay = replay->recording;
        options.replay_size = replay->recording_size;
    }
    auto result = std::make_unique<tick30_result>();
    CHECK_EQ(tick30_run(&options, result.get()), SL_OK);
    return result;
}

uint64_t fnv1a(const uint8_t* data, size_t size) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; ++i)
        h = (h ^ data[i]) * 0x100000001b3ull;
    return h;
}

// A recording's hash with its build id removed from the PROG chunk: the id names the test's own build (and is absent
// on non-ELF hosts), and nothing else in a deterministic run's recording depends on the host.
uint64_t recording_hash(const tick30_result& r) {
    std::vector<uint8_t> bytes(r.recording, r.recording + r.recording_size);
    sl_input_replay_info info;
    CHECK_EQ(sl_input_replay_read_info(bytes.data(), bytes.size(), &info), SL_OK);
    static constexpr uint8_t prog_tag[4] = {'P', 'R', 'O', 'G'};
    const auto prog = std::search(bytes.begin(), bytes.end(), prog_tag, prog_tag + 4);
    CHECK(prog != bytes.end());
    if (prog != bytes.end() && info.build_id_size != 0) {
        size_t len_pos = static_cast<size_t>(prog - bytes.begin()) + 4;
        uint64_t len = 0;
        size_t len_bytes = 0;
        for (uint32_t shift = 0; shift < 64 && len_pos + len_bytes < bytes.size(); shift += 7) {
            const uint8_t b = bytes[len_pos + len_bytes++];
            len |= static_cast<uint64_t>(b & 0x7fu) << shift;
            if (!(b & 0x80u))
                break;
        }
        CHECK(len >= info.build_id_size);
        const size_t body_pos = len_pos + len_bytes;
        const size_t id_pos = body_pos + static_cast<size_t>(len) - info.build_id_size;
        CHECK(id_pos + info.build_id_size <= bytes.size());
        CHECK(std::equal(info.build_id, info.build_id + info.build_id_size,
                         bytes.begin() + static_cast<std::ptrdiff_t>(id_pos)));
        bytes.erase(bytes.begin() + static_cast<std::ptrdiff_t>(id_pos),
                    bytes.begin() + static_cast<std::ptrdiff_t>(id_pos + info.build_id_size));
        std::vector<uint8_t> new_len;
        uint64_t v = len - info.build_id_size;
        do {
            uint8_t b = static_cast<uint8_t>(v & 0x7fu);
            v >>= 7;
            if (v)
                b = static_cast<uint8_t>(b | 0x80u);
            new_len.push_back(b);
        } while (v);
        bytes.erase(bytes.begin() + static_cast<std::ptrdiff_t>(len_pos),
                    bytes.begin() + static_cast<std::ptrdiff_t>(len_pos + len_bytes));
        bytes.insert(bytes.begin() + static_cast<std::ptrdiff_t>(len_pos), new_len.begin(), new_len.end());
    }
    return fnv1a(bytes.data(), bytes.size());
}

// The first tick whose state hash differs, or count when none does.
uint32_t first_difference(const tick30_result& a, const tick30_result& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        if (a.hashes[i] != b.hashes[i])
            return i;
    return count;
}

// The first tick whose frame hash differs, or count when none does.
uint32_t first_frame_difference(const tick30_result& a, const tick30_result& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        if (a.frame_hashes[i] != b.frame_hashes[i])
            return i;
    return count;
}

void check_presentation(const Rate& r, const tick30_result& result) {
    CHECK_EQ(result.backward, 0u);
    CHECK_EQ(result.render_problems, 0u);
    CHECK(result.alpha_min >= 0.0);
    CHECK(result.alpha_max <= 1.0);
    if (r.rate.num == 0) {
        // Interpolation off: one image per tick, each the current tick's state.
        CHECK_EQ(result.presents, ticks);
        CHECK_EQ(result.alpha_min, 1.0);
        return;
    }
    // The simulated span is ticks / (30000 / 1001) seconds; each rate presents that many seconds' images, give or
    // take the one on either end.
    const double expected = ticks * 1001.0 / 30000.0 * r.rate.num / r.rate.den;
    CHECK(result.presents + 2 >= static_cast<uint32_t>(expected));
    CHECK(result.presents <= static_cast<uint32_t>(expected) + 2);
    if (r.rate.num > 30)
        CHECK(result.alpha_min < 0.5); // images between ticks really are interpolated
}

} // namespace

TEST_CASE("the same input gives the same simulation at every presentation rate") {
    const auto reference = run(rates[1].rate, nullptr, 1);
    REQUIRE_EQ(reference->tick_count, ticks + 1);
    CHECK_EQ(reference->dropped, 0u);
    // The script's presses all count: one tap inside a single retrace, a press on a tick's deadline, a hold, a
    // tap of 1 ms, per turn.
    CHECK_EQ(reference->presses, 4u * 4u);
    CHECK(reference->recording_size > 0);
    check_presentation(rates[1], *reference);

    for (const Rate& r : rates) {
        const auto live = run(r.rate);
        const uint32_t differs = first_difference(*reference, *live, ticks + 1);
        if (differs <= ticks)
            std::printf("  %s: live input first differs at tick %u\n", r.name, differs);
        const uint32_t frame_differs = first_frame_difference(*reference, *live, ticks + 1);
        if (frame_differs <= ticks)
            std::printf("  %s: the recorded frame first differs at tick %u\n", r.name, frame_differs);
        CHECK_EQ(live->tick_count, ticks + 1);
        CHECK_EQ(differs, ticks + 1);
        CHECK_EQ(frame_differs, ticks + 1);
        CHECK_EQ(live->presses, reference->presses);
        check_presentation(r, *live);

        const auto replayed = run(r.rate, reference.get());
        const uint32_t replay_differs = first_difference(*reference, *replayed, ticks + 1);
        if (replay_differs <= ticks)
            std::printf("  %s: the replay first differs at tick %u\n", r.name, replay_differs);
        CHECK_EQ(replay_differs, ticks + 1);
        CHECK_EQ(first_frame_difference(*reference, *replayed, ticks + 1), ticks + 1);
    }
}

TEST_CASE("uncapped presentation in real time simulates the same ticks") {
    constexpr uint32_t real_ticks = 20;
    const auto reference = run(rates[1].rate);
    tick30_options options{};
    options.ticks = real_ticks;
    options.uncapped = 1;
    auto result = std::make_unique<tick30_result>();
    REQUIRE_EQ(tick30_run(&options, result.get()), SL_OK);
    CHECK(result->presents > real_ticks);
    CHECK_EQ(result->backward, 0u);
    if (result->dropped) {
        // The host stalled past the catch-up limit, so simulation slowed and the deadlines moved: nothing to compare.
        std::printf("  uncapped: the host dropped %u ticks; skipped the comparison\n", result->dropped);
        return;
    }
    CHECK_EQ(first_difference(*reference, *result, real_ticks + 1), real_ticks + 1);
    CHECK_EQ(first_frame_difference(*reference, *result, real_ticks + 1), real_ticks + 1);

    // Virtual time moves only to deadlines, and an uncapped loop has none.
    options.deterministic = 1;
    CHECK_EQ(tick30_run(&options, result.get()), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("the reference run is the same on every host") {
    // Deterministic mode takes nothing from the host, and contraction is off, so every host and
    // compiler gives these values, the recording's apart from its build id. A change to the scene, the input
    // script, the recording format or the library's API version changes them on purpose: update them in the same
    // commit. The frame hash changes with the scene's frame too, and with the null render sink's encoding.
    constexpr uint64_t final_state = 0xd0e9706a62baa6f3ull;
    constexpr uint64_t final_frame = 0x80b743cb1630ef3full;
    constexpr uint64_t recording = 0xa69a653882b67d65ull;
    const auto reference = run(rates[1].rate, nullptr, 1);
    REQUIRE_EQ(reference->tick_count, ticks + 1);
    CHECK_EQ(reference->hashes[ticks], final_state);
    CHECK_EQ(reference->frame_hashes[ticks], final_frame);
    CHECK_EQ(recording_hash(*reference), recording);
}
