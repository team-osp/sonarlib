// SPDX-License-Identifier: GPL-3.0-or-later
#include "runtime/window.hpp"

#include "fs/host_io.hpp"
#include "input/input.hpp"
#include "render/render.hpp"
#include "runtime/present_delay.hpp"
#include "runtime/runtime.hpp"
#include "runtime/settings.hpp"

#include <gpu/device.hpp>
#include <gpu/types.hpp>
#include <platform/platform.hpp>

#include <sonar/base/sized.h>
#include <sonar/dev/input_script.h>
#include <sonar/dev/render.h>
#include <sonar/dev/window.h>
#include <sonar/fs.h>
#include <sonar/log.h>
#include <sonar/rate.h>
#include <sonar/time.h>
#include <sonar/runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <mutex>
#include <span>

namespace sonar {

bool file_dialog_active();
void cancel_file_dialog();

namespace {

constexpr const char* log_module = "window";

static_assert(Pacer::swap_fifo == platform::swap_fifo && Pacer::swap_mailbox == platform::swap_mailbox &&
                  Pacer::swap_immediate == platform::swap_immediate,
              "the presenter and the platform number swap modes alike");

// Events taken from the platform per poll, and the most polls per pump: a pump always ends, even under a flood.
constexpr uint32_t poll_batch = 32;
constexpr uint32_t max_polls = 64;
// A virtual window's largest side: the largest 2D texture GPUs guarantee.
constexpr uint32_t max_virtual_size = 16384;
// The smallest a platform window is resized to, in screen coordinates (sl_window_create): drivers and compositors
// misbehave around swapchains rebuilt at a few pixels, and the game cannot be seen there anyway.
constexpr uint32_t min_width = 320, min_height = 240;
// A window icon's largest side (sl_window_set_icon).
constexpr uint32_t max_icon_size = 16384;
// A window's farthest coordinate from 0 either way (SL_WINDOW_AT_POSITION, sl_window_set_position): well clear of
// the values the platform reserves for "centered" and "undefined".
constexpr int32_t max_coordinate = 16777216;

bool valid_coordinate(int32_t value) { return value >= -max_coordinate && value <= max_coordinate; }

platform::WindowMode to_platform(sl_window_mode mode) {
    switch (mode) {
    case SL_WINDOW_BORDERLESS: return platform::WindowMode::borderless;
    case SL_WINDOW_EXCLUSIVE: return platform::WindowMode::exclusive;
    case SL_WINDOW_WINDOWED:
    default: return platform::WindowMode::windowed;
    }
}

sl_window_mode from_platform(platform::WindowMode mode) {
    switch (mode) {
    case platform::WindowMode::borderless: return SL_WINDOW_BORDERLESS;
    case platform::WindowMode::exclusive: return SL_WINDOW_EXCLUSIVE;
    case platform::WindowMode::windowed:
    default: return SL_WINDOW_WINDOWED;
    }
}

bool valid_mode(sl_window_mode mode) {
    return mode == SL_WINDOW_WINDOWED || mode == SL_WINDOW_BORDERLESS || mode == SL_WINDOW_EXCLUSIVE;
}

bool valid_pacing(sl_window_pacing pacing) {
    return pacing == SL_WINDOW_PACING_VSYNC || pacing == SL_WINDOW_PACING_MAILBOX ||
           pacing == SL_WINDOW_PACING_IMMEDIATE || pacing == SL_WINDOW_PACING_LIMITER;
}

// A limit is a rate or {0, 0}.
bool valid_limit(sl_rate rate) { return sl_rate_is_valid(rate) || (rate.num == 0 && rate.den == 0); }

// The route sl_ui_init installs; outside the WindowSystem, so it outlives one.
const EventRoute* g_route = nullptr;

// What the render module says of its frames (window_frame_submitted and the rest), for wait_for_frame.
struct FrameSignal {
    std::mutex mutex;
    std::condition_variable changed;
    bool running = false;   // the render module runs
    uint64_t submitted = 0; // the latest frame's serial
    uint64_t resolved = 0;  // the latest serial sl_render_present resolved
    uint64_t ticks_without_frame = 0;
    PresentDelay delay; // how far into their ticks the latest frames came
};

FrameSignal& frame_signal() {
    static FrameSignal signal;
    return signal;
}

// The longest wait for a frame, so the window still pumps when no tick ends: when the tick thread waits on the
// main thread, say.
constexpr uint64_t max_frame_wait_ns = 100'000'000;
// How often a wait for a frame looks at the runtime again, which a pause or a stop leaves standing still.
constexpr auto frame_wait_slice = std::chrono::milliseconds(5);

// The video settings (sl_window_settings_bind). Handles are looked up by key on each use rather than kept, since
// sl_shutdown forgets every registration and its watches; a key that is not registered means unbound.
namespace video_key {
constexpr const char* mode = "sonar.video.mode";
constexpr const char* pacing = "sonar.video.pacing";
constexpr const char* frame_limit = "sonar.video.frame_limit";
constexpr const char* interpolation = "sonar.video.interpolation";
constexpr const char* present_delay = "sonar.video.present_delay";
constexpr const char* smooth_motion = "sonar.video.smooth_motion";
constexpr const char* widescreen = "sonar.video.widescreen";
constexpr const char* hdr = "sonar.video.hdr";
constexpr const char* hdr_paper_white = "sonar.video.hdr_paper_white";
constexpr const char* hdr_peak_brightness = "sonar.video.hdr_peak_brightness";
constexpr const char* hdr_contrast = "sonar.video.hdr_contrast";
constexpr const char* hdr_vibrancy = "sonar.video.hdr_vibrancy";
constexpr const char* render_scale = "sonar.video.render_scale";
constexpr const char* dynamic_resolution = "sonar.video.dynamic_resolution";
constexpr const char* ui_scale = "sonar.video.ui_scale";
constexpr const char* antialiasing = "sonar.video.antialiasing";
constexpr const char* upscale = "sonar.video.upscale";
constexpr const char* sharpen = "sonar.video.sharpen";
constexpr const char* sharpness = "sonar.video.sharpness";
constexpr const char* supersampling = "sonar.video.supersampling";
constexpr const char* msaa = "sonar.video.msaa";
constexpr const char* specialized_shaders = "sonar.video.specialized_shaders";
constexpr const char* exact_materials = "sonar.video.exact_materials";
constexpr const char* smooth_text = "sonar.video.smooth_text";
constexpr const char* smooth_cutouts = "sonar.video.smooth_cutouts";
constexpr const char* texture_packs = "sonar.video.texture_packs";
constexpr const char* mipmaps = "sonar.video.mipmaps";
constexpr const char* anisotropy = "sonar.video.anisotropy";
constexpr const char* lod_bias = "sonar.video.lod_bias";
constexpr const char* bloom = "sonar.video.bloom";
constexpr const char* ambient_occlusion = "sonar.video.ambient_occlusion";
constexpr const char* bounce_lighting = "sonar.video.bounce_lighting";
constexpr const char* vibrancy = "sonar.video.vibrancy";
constexpr const char* pixel_lighting = "sonar.video.pixel_lighting";
constexpr const char* made_normals = "sonar.video.made_normals";
constexpr const char* added_lights = "sonar.video.added_lights";
constexpr const char* improved_effects = "sonar.video.improved_effects";
constexpr const char* effect_scatter_bias = "sonar.video.effect_scatter_bias";
constexpr const char* effect_emission_exposure = "sonar.video.effect_emission_exposure";
constexpr const char* effect_ambient_floor = "sonar.video.effect_ambient_floor";
constexpr const char* effect_debug_view = "sonar.video.effect_debug_view";
constexpr const char* effect_no_dither = "sonar.video.effect_no_dither";
constexpr const char* shadows = "sonar.video.shadows";
constexpr const char* reflections = "sonar.video.reflections";
constexpr const char* draw_distance = "sonar.video.draw_distance";
constexpr const char* backend = "sonar.video.backend";
constexpr const char* preset = "sonar.video.preset";
} // namespace video_key

// Improved effects (Stage 3) is parked as experimental WIP while visual and menu conflicts are reworked.
// The underlying renderer/shader code remains intact so it can be re-enabled cleanly later.
constexpr bool improved_effects_enabled = false;
constexpr const char* improved_effects_wip_note =
    "Experimental WIP: temporarily disabled while visual and menu conflicts are reworked";

// Where a remembering window was left (SL_WINDOW_REMEMBER): hidden settings, saved with the rest, which create
// registers and each of its frame_begins records.
namespace window_key {
constexpr const char* width = "sonar.window.width";
constexpr const char* height = "sonar.window.height";
constexpr const char* x = "sonar.window.x";
constexpr const char* y = "sonar.window.y";
constexpr const char* placed = "sonar.window.placed";
constexpr const char* maximized = "sonar.window.maximized";
constexpr const char* display = "sonar.window.display";
} // namespace window_key
// The largest remembered side, in screen coordinates: past any display's.
constexpr int64_t max_remembered_side = 65536;
// The most displays a remembering window looks among.
constexpr uint32_t max_remembered_displays = 16;

// Choices are the enums' values in order.
constexpr const char* mode_names[] = {"windowed", "borderless", "exclusive"};
constexpr const char* pacing_names[] = {"vsync", "mailbox", "immediate", "limiter"};
static_assert(SL_WINDOW_WINDOWED == 0 && SL_WINDOW_BORDERLESS == 1 && SL_WINDOW_EXCLUSIVE == 2);
static_assert(SL_WINDOW_PACING_VSYNC == 0 && SL_WINDOW_PACING_MAILBOX == 1 && SL_WINDOW_PACING_IMMEDIATE == 2 &&
              SL_WINDOW_PACING_LIMITER == 3);
constexpr uint32_t mode_count = std::size(mode_names);
constexpr uint32_t pacing_count = std::size(pacing_names);
constexpr int64_t max_frame_limit = 1000;
constexpr int64_t max_render_scale = 16; // sl_render_set_scale's
constexpr int64_t min_ui_scale = 50;     // sl_render_set_ui_scale's, in percent
constexpr int64_t max_ui_scale = 150;    // of what stands at a corner; the rest stops at the game's size
constexpr int64_t game_ui_scale = 100;   // the default, the game's own size
// The picture's choices, read by name (read_choice): each list is its enum's values in order, the first its default.
constexpr const char* antialiasing_names[] = {"off", "smaa", "smaa_ultra"};
constexpr const char* upscale_names[] = {"bilinear", "point", "sharp_bilinear", "area", "bicubic", "fsr1"};
constexpr const char* sharpen_names[] = {"off", "rcas"};
static_assert(SL_ANTIALIAS_NONE == 0 && SL_ANTIALIAS_SMAA == 1 && SL_ANTIALIAS_SMAA_ULTRA == 2);
static_assert(SL_UPSCALE_BILINEAR == 0 && SL_UPSCALE_POINT == 1 && SL_UPSCALE_SHARP_BILINEAR == 2 &&
              SL_UPSCALE_AREA == 3 && SL_UPSCALE_BICUBIC == 4 && SL_UPSCALE_FSR1 == 5);
static_assert(SL_SHARPEN_NONE == 0 && SL_SHARPEN_RCAS == 1);
constexpr uint32_t antialiasing_count = std::size(antialiasing_names);
constexpr uint32_t upscale_count = std::size(upscale_names);
constexpr uint32_t sharpen_count = std::size(sharpen_names);
constexpr int64_t min_sharpness = 1; // sl_post_desc's sharpness, in percent; its 0, the default, is not offered
constexpr int64_t max_sharpness = 100;
constexpr int64_t default_sharpness = 87;
constexpr int64_t max_supersampling = 4; // a side
// sonar.video.msaa's choices, read by name (read_choice), and the samples a pixel each is: the first its default.
constexpr const char* msaa_names[] = {"off", "2x", "4x", "8x"};
constexpr uint32_t msaa_samples[] = {1, 2, 4, 8};
constexpr uint32_t msaa_count = std::size(msaa_names);
static_assert(std::size(msaa_samples) == msaa_count);
// sonar.video.anisotropy's, read by name, and the samples each is, 0 off: the first its default.
constexpr const char* anisotropy_names[] = {"off", "2x", "4x", "8x", "16x"};
constexpr uint32_t anisotropy_samples[] = {0, 2, 4, 8, 16};
constexpr uint32_t anisotropy_count = std::size(anisotropy_names);
static_assert(std::size(anisotropy_samples) == anisotropy_count);
constexpr int64_t max_lod_bias = 200; // sonar.video.lod_bias's, in hundredths of a level either way
// sonar.video.bloom's, read by name, from the least strength to the most, and the level each is: the first its default.
constexpr const char* bloom_names[] = {"off", "faint", "subtle", "strong"};
constexpr sl_bloom bloom_levels[] = {SL_BLOOM_OFF, SL_BLOOM_FAINT, SL_BLOOM_SUBTLE, SL_BLOOM_STRONG};
constexpr uint32_t bloom_count = std::size(bloom_names);
static_assert(std::size(bloom_levels) == bloom_count);
// sonar.video.shadows's, read by name, from none to the most cascades and texels and then rays, and the level each
// is: the first its default, the last rays (window_shadows_rays_chosen).
constexpr const char* shadows_names[] = {"off", "low", "medium", "high", "rays"};
constexpr sl_shadows shadows_levels[] = {SL_SHADOWS_OFF, SL_SHADOWS_LOW, SL_SHADOWS_MEDIUM, SL_SHADOWS_HIGH,
                                         SL_SHADOWS_RAYS};
constexpr uint32_t shadows_count = std::size(shadows_names);
static_assert(std::size(shadows_levels) == shadows_count && shadows_levels[shadows_count - 1] == SL_SHADOWS_RAYS);
// sonar.video.reflections's, read by name, and the choice each is: the first, the default, the last rays
// (window_reflections_rays_chosen).
constexpr const char* reflections_names[] = {"off", "planar", "screen", "rays"};
constexpr sl_reflections reflections_modes[] = {SL_REFLECTIONS_OFF, SL_REFLECTIONS_PLANAR, SL_REFLECTIONS_SCREEN,
                                                SL_REFLECTIONS_RAYS};
constexpr uint32_t reflections_count = std::size(reflections_names);
static_assert(std::size(reflections_modes) == reflections_count &&
              reflections_modes[reflections_count - 1] == SL_REFLECTIONS_RAYS);
// sonar.video.draw_distance's, read by name, and the factor on the game's distances each is
// (sl_render_get_draw_distance): the first, the game's own, its default.
constexpr const char* draw_distance_names[] = {"game", "far_plane"};
constexpr float draw_distance_factors[] = {1.0f, INFINITY};
constexpr uint32_t draw_distance_count = std::size(draw_distance_names);
static_assert(std::size(draw_distance_factors) == draw_distance_count);

// sonar.video.backend's choices per platform: Auto first, then the platform's native SDL_GPU drivers, then OpenGL.
#if defined(SL_PLATFORM_CONSOLE)
constexpr const char* backend_names[] = {"auto", "gl1"};
constexpr const char* backend_labels[] = {"Auto", "Fixed GL1"};
#elif defined(_WIN32)
constexpr const char* backend_names[] = {"auto", "direct3d12", "vulkan", "opengl"};
constexpr const char* backend_labels[] = {"Auto", "D3D12", "Vulkan", "OpenGL"};
#elif defined(__APPLE__)
constexpr const char* backend_names[] = {"auto", "metal", "opengl"};
constexpr const char* backend_labels[] = {"Auto", "Metal", "OpenGL"};
#else
constexpr const char* backend_names[] = {"auto", "vulkan", "opengl"};
constexpr const char* backend_labels[] = {"Auto", "Vulkan", "OpenGL"};
#endif
constexpr uint32_t backend_count = std::size(backend_names);
static_assert(std::size(backend_labels) == backend_count);

const char* driver_display_name(const char* driver) {
    if (!driver || !driver[0])
        return "None";
    if (std::strcmp(driver, "vulkan") == 0)
        return "Vulkan";
    if (std::strcmp(driver, "direct3d12") == 0)
        return "Direct3D 12";
    if (std::strcmp(driver, "metal") == 0)
        return "Metal";
    if (std::strcmp(driver, "pvr") == 0)
        return "Dreamcast PowerVR2 (KOS)";
    if (std::strcmp(driver, "gldc") == 0)
        return "Dreamcast GLdc";
    if (std::strcmp(driver, "vitagl") == 0)
        return "PS Vita vitaGL";
    if (std::strcmp(driver, "gl1") == 0)
        return "OpenGL 1.2";
    if (std::strcmp(driver, "opengl") == 0)
        return "OpenGL";
    if (std::strcmp(driver, "opengles") == 0)
        return "OpenGL ES";
    return driver;
}

// What the overlay shows for the choices, and what each costs the GPU: the band its share of a frame's GPU time falls
// in, measured on a reference scene against the same scene with the setting off.
constexpr sl_setting_cost cost_unknown = SL_SETTING_COST_UNKNOWN;
constexpr sl_setting_cost cost_free = SL_SETTING_COST_FREE;
constexpr sl_setting_cost cost_light = SL_SETTING_COST_LIGHT;
constexpr sl_setting_cost cost_moderate = SL_SETTING_COST_MODERATE;
constexpr sl_setting_cost cost_heavy = SL_SETTING_COST_HEAVY;
constexpr sl_setting_cost cost_saves = SL_SETTING_COST_SAVES;
constexpr const char* antialiasing_labels[] = {"Off", "SMAA", "SMAA ultra"};
constexpr sl_setting_cost antialiasing_costs[] = {cost_free, cost_heavy, cost_heavy};
constexpr const char* upscale_labels[] = {"Bilinear", "Point", "Sharp bilinear", "Area", "Bicubic", "FSR 1"};
constexpr sl_setting_cost upscale_costs[] = {cost_free,     cost_free,     cost_free,
                                             cost_moderate, cost_moderate, cost_moderate};
constexpr const char* sharpen_labels[] = {"Off", "RCAS"};
constexpr sl_setting_cost sharpen_costs[] = {cost_free, cost_moderate};
constexpr const char* msaa_labels[] = {"Off", "2\u00d7", "4\u00d7", "8\u00d7"};
constexpr sl_setting_cost msaa_costs[] = {cost_free, cost_heavy, cost_heavy, cost_heavy};
constexpr const char* anisotropy_labels[] = {"Off", "2\u00d7", "4\u00d7", "8\u00d7", "16\u00d7"};
constexpr sl_setting_cost bloom_costs[] = {cost_free, cost_heavy, cost_heavy, cost_heavy};
static_assert(std::size(antialiasing_labels) == antialiasing_count &&
              std::size(antialiasing_costs) == antialiasing_count);
static_assert(std::size(upscale_labels) == upscale_count && std::size(upscale_costs) == upscale_count);
static_assert(std::size(sharpen_labels) == sharpen_count && std::size(sharpen_costs) == sharpen_count);
static_assert(std::size(msaa_labels) == msaa_count && std::size(msaa_costs) == msaa_count);
static_assert(std::size(anisotropy_labels) == anisotropy_count);
static_assert(std::size(bloom_costs) == bloom_count);
constexpr sl_setting_cost shadows_costs[] = {cost_free, cost_heavy, cost_heavy, cost_heavy, cost_heavy};
static_assert(std::size(shadows_costs) == shadows_count);
constexpr sl_setting_cost reflections_costs[] = {cost_free, cost_heavy, cost_moderate, cost_heavy};
static_assert(std::size(reflections_costs) == reflections_count);
// Not measured: what the far plane adds is the port's draws of what the game hid, which depends on the scene.
constexpr const char* draw_distance_labels[] = {"Game's", "Far plane"};
constexpr sl_setting_cost draw_distance_costs[] = {cost_free, cost_unknown};
static_assert(std::size(draw_distance_labels) == draw_distance_count &&
              std::size(draw_distance_costs) == draw_distance_count);
constexpr const char* times = "\u00d7";

// sonar.video.preset's levels, read by name (window.h), ordered from lightest to heaviest. custom, the last, is
// chosen by nothing and changes nothing.
constexpr const char* preset_names[] = {"original", "performance", "standard", "enhanced", "ultra", "rays", "custom"};
constexpr const char* preset_labels[] = {"Original", "Performance", "Standard", "Enhanced",
                                         "Ultra",    "Ray traced",  "Custom"};
constexpr uint32_t preset_count = std::size(preset_names);
static_assert(std::size(preset_labels) == preset_count);
constexpr uint32_t preset_standard = 2;
constexpr uint32_t preset_custom = preset_count - 1;
// The settings a level sets, and only these: the picture's quality, draw distance, filtering, lighting, shadows,
// reflections, post effects, and the shape and frame blending that original takes back to the console's. Presets
// never alter user preferences for texture packs or UI scale.
constexpr const char* preset_members[] = {
    video_key::render_scale,      video_key::dynamic_resolution,
    video_key::supersampling,     video_key::msaa,
    video_key::smooth_cutouts,    video_key::antialiasing,
    video_key::upscale,           video_key::sharpen,
    video_key::sharpness,         video_key::mipmaps,
    video_key::anisotropy,        video_key::lod_bias,
    video_key::widescreen,        video_key::interpolation,
    video_key::smooth_motion,     video_key::smooth_text,
    video_key::draw_distance,     video_key::bloom,
    video_key::ambient_occlusion, video_key::bounce_lighting,
    video_key::vibrancy,          video_key::pixel_lighting,
    video_key::made_normals,      video_key::added_lights,
    video_key::improved_effects,  video_key::shadows,
    video_key::reflections,
};
constexpr uint32_t preset_member_count = std::size(preset_members);
static_assert(preset_member_count == 27 && preset_member_count <= 32); // WindowSystem::preset_overrode_'s bits
// Whether a level sets its member m.
constexpr bool preset_sets(uint32_t, uint32_t m) { return m < preset_member_count; }
// A level's value for one of its settings: a bool's or an int's, or a choice's name, read by name.
struct PresetChange {
    const char* key;
    int64_t value;
    const char* choice;
};
// Original: the console's picture, each thing the library adds off, by value, whatever a port's default; the
// sharpness, which nothing uses with sharpening off, at its default. Never touches texture_packs or ui_scale.
constexpr PresetChange preset_original_changes[] = {
    {video_key::render_scale, 1, nullptr},
    {video_key::dynamic_resolution, 0, nullptr},
    {video_key::supersampling, 1, nullptr},
    {video_key::msaa, 0, "off"},
    {video_key::smooth_cutouts, 0, nullptr},
    {video_key::antialiasing, 0, "off"},
    {video_key::upscale, 0, "bilinear"},
    {video_key::sharpen, 0, "off"},
    {video_key::mipmaps, 0, nullptr},
    {video_key::anisotropy, 0, "off"},
    {video_key::lod_bias, 0, nullptr},
    {video_key::widescreen, 0, nullptr},
    {video_key::interpolation, 0, nullptr},
    {video_key::smooth_motion, 0, nullptr},
    {video_key::smooth_text, 0, nullptr},
    {video_key::draw_distance, 0, "game"},
    {video_key::bloom, 0, "off"},
    {video_key::ambient_occlusion, 0, nullptr},
    {video_key::bounce_lighting, 0, nullptr},
    {video_key::vibrancy, 0, nullptr},
    {video_key::pixel_lighting, 0, nullptr},
    {video_key::made_normals, 0, nullptr},
    {video_key::added_lights, 0, nullptr},
    {video_key::improved_effects, 0, nullptr},
    {video_key::shadows, 0, "off"},
    {video_key::reflections, 0, "off"},
};
// Performance: lightweight widescreen for low-end / integrated GPUs and high-refresh play, adding dynamic resolution
// scaling and generated mipmaps (less shimmer and lower distant texture bandwidth) with zero post or shadow passes.
constexpr PresetChange preset_performance_changes[] = {
    {video_key::dynamic_resolution, 1, nullptr},
    {video_key::mipmaps, 1, nullptr},
};
// Enhanced: high-impact, fast visual upgrades without MSAA, heavy post pyramids, or extra scene passes.
constexpr PresetChange preset_enhanced_changes[] = {
    {video_key::antialiasing, 0, "smaa"},  {video_key::mipmaps, 1, nullptr},
    {video_key::anisotropy, 0, "8x"},      {video_key::smooth_text, 1, nullptr},
    {video_key::vibrancy, 1, nullptr},     {video_key::pixel_lighting, 1, nullptr},
    {video_key::made_normals, 1, nullptr}, {video_key::added_lights, 1, nullptr},
    {video_key::shadows, 0, "low"},
};
// Ultra: full rasterized enhancements using SMAA ultra (no redundant MSAA), 16x anisotropy, extended draw distance,
// faint bloom, ambient occlusion, bounce lighting, medium shadow cascades, and screen reflections.
constexpr PresetChange preset_ultra_changes[] = {
    {video_key::antialiasing, 0, "smaa_ultra"}, {video_key::mipmaps, 1, nullptr},
    {video_key::anisotropy, 0, "16x"},          {video_key::smooth_text, 1, nullptr},
    {video_key::draw_distance, 0, "far_plane"}, {video_key::bloom, 0, "faint"},
    {video_key::ambient_occlusion, 1, nullptr}, {video_key::bounce_lighting, 1, nullptr},
    {video_key::vibrancy, 1, nullptr},          {video_key::pixel_lighting, 1, nullptr},
    {video_key::made_normals, 1, nullptr},      {video_key::added_lights, 1, nullptr},
    {video_key::shadows, 0, "medium"},          {video_key::reflections, 0, "screen"},
};
// Ray traced: Ultra upgraded with hardware ray-traced shadows and ray-traced reflections.
constexpr PresetChange preset_rays_changes[] = {
    {video_key::antialiasing, 0, "smaa_ultra"},
    {video_key::mipmaps, 1, nullptr},
    {video_key::anisotropy, 0, "16x"},
    {video_key::smooth_text, 1, nullptr},
    {video_key::draw_distance, 0, "far_plane"},
    {video_key::bloom, 0, "faint"},
    {video_key::ambient_occlusion, 1, nullptr},
    {video_key::bounce_lighting, 1, nullptr},
    {video_key::vibrancy, 1, nullptr},
    {video_key::pixel_lighting, 1, nullptr},
    {video_key::made_normals, 1, nullptr},
    {video_key::added_lights, 1, nullptr},
    {video_key::shadows, 0, "rays"},
    {video_key::reflections, 0, "rays"},
};
// Each level but custom: its settings at their registered defaults but for these. Standard is every default: the
// library's own picture, with nothing added.
constexpr std::span<const PresetChange> preset_levels[] = {
    preset_original_changes, preset_performance_changes, {},
    preset_enhanced_changes, preset_ultra_changes,       preset_rays_changes,
};
static_assert(std::size(preset_levels) == preset_custom);
// Original draws at the console's resolution; performance lowers resolution while the GPU misses its frame target;
// standard is the defaults; enhanced, ultra and rays layer progressively richer lighting, shadows and reflections.
constexpr sl_setting_cost preset_costs[] = {cost_saves, cost_saves, cost_free,   cost_moderate,
                                            cost_heavy, cost_heavy, cost_unknown};
static_assert(std::size(preset_costs) == preset_count);

// The fullscreen keys, and the modifier keys' first and last, as HID usages: left Ctrl, Shift, Alt and GUI, then
// the right ones.
constexpr uint32_t key_return = 40;
constexpr uint32_t key_f11 = 68;
constexpr uint32_t key_keypad_enter = 88;
constexpr uint32_t key_left_ctrl = 224;
constexpr uint32_t key_right_gui = 231;

// SL_WINDOW_MOD_* for the modifier keys held, a bit for each from the left Ctrl's.
uint32_t modifiers(uint32_t held) {
    const uint32_t either = (held | held >> 4) & 0xF;
    return ((either & 1) ? SL_WINDOW_MOD_CTRL : 0) | ((either & 2) ? SL_WINDOW_MOD_SHIFT : 0) |
           ((either & 4) ? SL_WINDOW_MOD_ALT : 0) | ((either & 8) ? SL_WINDOW_MOD_GUI : 0);
}

// SDL's mouse buttons 1 (left), 2 (middle), 3 (right), 4 and 5, as the overlay numbers them.
constexpr uint32_t ui_mouse_buttons[] = {0, 2, 1, 3, 4};

// The route's wants bit for a kind of device.
uint32_t wants_bit(sl_input_device_kind kind) {
    switch (kind) {
    case SL_INPUT_DEVICE_KEYBOARD: return SL_UI_WANTS_KEYBOARD;
    case SL_INPUT_DEVICE_MOUSE: return SL_UI_WANTS_MOUSE;
    default: return SL_UI_WANTS_GAMEPAD;
    }
}

bool same(sl_setting a, sl_setting b) { return a.id != 0 && a.id == b.id; }

// The settings watch. Video settings apply at a presented frame, or at a load, both on the main thread.
void video_watch(void*, sl_setting setting) {
    if (WindowSystem* windows = window_system())
        windows->video_changed(setting);
}

// How the overlay shows a setting (sl_setting_desc's presentation): zeroed, as its names and numbers.
struct Look {
    const char* const* labels = nullptr;
    sl_setting_cost cost = SL_SETTING_COST_UNKNOWN;
    const sl_setting_cost* costs = nullptr;
    const char* unit = nullptr;
    const char* zero = nullptr;
};

void apply_look(sl_setting_desc& desc, const Look& look) {
    desc.choice_labels = look.labels;
    desc.gpu_cost = look.cost;
    desc.choice_costs = look.costs;
    desc.unit = look.unit;
    desc.zero_label = look.zero;
}

sl_result register_choice(const char* key, const char* label, const char* const* names, uint32_t count,
                          uint32_t default_index, const char* help = nullptr, const Look& look = {}) {
    sl_setting_desc desc{};
    apply_look(desc, look);
    desc.key = key;
    desc.type = SL_SETTING_CHOICE;
    desc.apply = SL_SETTING_APPLY_FRAME;
    desc.label = label;
    desc.help = help;
    desc.choices = names;
    desc.choice_count = count;
    desc.default_int = default_index;
    sl_setting setting;
    return sl_settings_register(&desc, &setting);
}

// Registers a video setting that is on or off.
sl_result register_bool(const char* key, const char* label, const char* help, bool on = true, const Look& look = {}) {
    sl_setting_desc desc{};
    apply_look(desc, look);
    desc.key = key;
    desc.type = SL_SETTING_BOOL;
    desc.apply = SL_SETTING_APPLY_FRAME;
    desc.label = label;
    desc.help = help;
    desc.default_int = on ? 1 : 0;
    sl_setting setting;
    return sl_settings_register(&desc, &setting);
}

// Registers a video setting that is a whole number.
sl_result register_int(const char* key, const char* label, const char* help, int64_t default_int, int64_t min_int,
                       int64_t max_int, const Look& look = {}) {
    sl_setting_desc desc{};
    apply_look(desc, look);
    desc.key = key;
    desc.type = SL_SETTING_INT;
    desc.apply = SL_SETTING_APPLY_FRAME;
    desc.label = label;
    desc.help = help;
    desc.default_int = default_int;
    desc.min_int = min_int;
    desc.max_int = max_int;
    sl_setting setting;
    return sl_settings_register(&desc, &setting);
}

// Registers each video setting not registered yet, so a bind after a failed one keeps what that one registered
// and registers the rest.
sl_result register_video_settings(sl_window_mode mode, sl_window_pacing pacing, int64_t frame_limit) {
    if (!sl_settings_find(video_key::mode).id) {
        const sl_result result =
            register_choice(video_key::mode, "Window mode", mode_names, mode_count, static_cast<uint32_t>(mode));
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::pacing).id) {
        const sl_result result = register_choice(video_key::pacing, "Frame pacing", pacing_names, pacing_count,
                                                 static_cast<uint32_t>(pacing));
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::frame_limit).id) {
        sl_setting_desc desc{};
        desc.key = video_key::frame_limit;
        desc.type = SL_SETTING_INT;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.label = "Frame limit";
        desc.help = "The limiter's rate in Hz; 0 follows the display's refresh rate";
        desc.default_int = frame_limit;
        desc.min_int = 0;
        desc.max_int = max_frame_limit;
        desc.unit = " Hz";
        desc.zero_label = "Display";
        sl_setting setting;
        const sl_result result = sl_settings_register(&desc, &setting);
        if (result != SL_OK)
            return result;
    }
#if defined(SL_PLATFORM_CONSOLE)
    constexpr bool default_interpolation = false;
#else
    constexpr bool default_interpolation = true;
#endif
    if (!sl_settings_find(video_key::interpolation).id) {
        const sl_result result = register_bool(
            video_key::interpolation, "Frame interpolation",
            "Blends the game's last two frames at each present; off shows each frame once, as the game drew it",
            default_interpolation);
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::present_delay).id) {
        const sl_result result = register_bool(
            video_key::present_delay, "Presentation delay",
            "While frames blend, shows them a few milliseconds later, by the time the game takes to make each one, so "
            "no present waits for a frame; off holds the latest frame while the next is made, a small stutter",
            default_interpolation);
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::smooth_motion).id) {
        const sl_result result = register_bool(
            video_key::smooth_motion, "Smooth motion",
            "While frames blend, carries a looping motion that starts over, as of gates and lights, on to its last "
            "pose and in from its first, and blends menus, HUD and chat balloons; off holds the new pose for the "
            "whole frame, a small hitch at each loop, and steps the 2D at each tick",
            default_interpolation);
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::widescreen).id) {
        const sl_result result =
            register_bool(video_key::widescreen, "Widescreen",
                          "Widens the game to the window's shape; off keeps the console's 4:3, with bars at the sides",
                          true, Look{nullptr, cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::hdr).id) {
        const sl_result result =
            register_bool(video_key::hdr, "HDR output",
                          "Outputs high dynamic range (scRGB or HDR10) when the display and GPU driver support it, "
                          "expanding bright lights, emissives and highlights above SDR paper white",
                          false, Look{nullptr, cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::hdr_paper_white).id) {
        const sl_result result =
            register_int(video_key::hdr_paper_white, "HDR paper white",
                         "Game reference white brightness in nits when HDR is enabled (UI stays at SDR desktop white)",
                         220, 80, 600, {.cost = cost_free, .unit = " nits"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::hdr_peak_brightness).id) {
        const sl_result result =
            register_int(video_key::hdr_peak_brightness, "HDR peak brightness",
                         "Maximum highlight luminance in nits for lights, speculars and emissives in HDR", 800, 300,
                         2000, {.cost = cost_free, .unit = " nits"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::hdr_contrast).id) {
        const sl_result result = register_int(video_key::hdr_contrast, "HDR contrast",
                                              "Dynamic-range contrast shaping for the game image in HDR", 35, 0, 100,
                                              {.cost = cost_free, .unit = "%"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::hdr_vibrancy).id) {
        const sl_result result = register_int(video_key::hdr_vibrancy, "HDR vibrancy",
                                              "Wide-gamut color richness boost for the game image in HDR", 25, 0, 100,
                                              {.cost = cost_free, .unit = "%"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::render_scale).id) {
        const sl_result result = register_int(video_key::render_scale, "Render scale",
                                              "0 follows the window's size; 1 is the console's resolution", 0, 0,
                                              max_render_scale, {.cost = cost_heavy, .unit = times, .zero = "Window"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::dynamic_resolution).id) {
        const sl_result result = register_bool(video_key::dynamic_resolution, "Dynamic resolution",
                                               "Lowers the resolution while the GPU cannot keep up with the display, "
                                               "and raises it back as it can, never above the render scale",
                                               false, {.cost = cost_saves});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::ui_scale).id) {
        const sl_result result = register_int(video_key::ui_scale, "UI scale",
                                              "The size of menus, text and HUD, in percent of the game's own; "
                                              "above 100 only the HUD in the corners grows",
                                              game_ui_scale, min_ui_scale, max_ui_scale, {.unit = "%"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::antialiasing).id) {
        const sl_result result = register_choice(video_key::antialiasing, "Anti-aliasing", antialiasing_names,
                                                 antialiasing_count, 0, "Smooths edges after the frame is drawn",
                                                 {.labels = antialiasing_labels, .costs = antialiasing_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::upscale).id) {
        const sl_result result = register_choice(video_key::upscale, "Scaling filter", upscale_names, upscale_count, 0,
                                                 "How the frame is scaled to the window's size",
                                                 {.labels = upscale_labels, .costs = upscale_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::sharpen).id) {
        const sl_result result = register_choice(video_key::sharpen, "Sharpening", sharpen_names, sharpen_count, 0,
                                                 "Sharpens the frame after it is scaled",
                                                 {.labels = sharpen_labels, .costs = sharpen_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::sharpness).id) {
        const sl_result result =
            register_int(video_key::sharpness, "Sharpness", "The strength of sharpening, in percent", default_sharpness,
                         min_sharpness, max_sharpness, {.cost = cost_free, .unit = "%"});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::supersampling).id) {
        const sl_result result = register_int(
            video_key::supersampling, "Supersampling",
            "Draws the game at this many times the window's resolution a side and averages it down; 1 is off", 1, 1,
            max_supersampling, {.cost = cost_heavy, .unit = times});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::msaa).id) {
        const sl_result result =
            register_choice(video_key::msaa, "Multisampling", msaa_names, msaa_count, 0,
                            "Smooths the edges of shapes as they are drawn, with this many samples a pixel",
                            {.labels = msaa_labels, .costs = msaa_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::specialized_shaders).id) {
        const sl_result result =
            register_bool(video_key::specialized_shaders, "Specialized shaders",
                          "Draws each material with a shader made for it, compiled in the background; off is a "
                          "temporary fallback, to be removed, that draws them all with one general shader",
                          true, {.cost = cost_saves});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::exact_materials).id) {
        const sl_result result =
            register_bool(video_key::exact_materials, "Exact materials",
                          "Computes each material's colors in the GameCube's 8-bit steps, as the original does; off "
                          "computes them in floats, which costs the GPU less and differs by a level or two",
                          false, {.cost = cost_light});
        if (result != SL_OK)
            return result;
    }
    // The samples multisampling draws anyway, on the edges a material's alpha cuts: nothing without them.
    if (!sl_settings_find(video_key::smooth_cutouts).id) {
        const sl_result result =
            register_bool(video_key::smooth_cutouts, "Smooth cutouts",
                          "Smooths the edges a texture cuts inside a shape, as of leaves, fences and grates, with "
                          "multisampling's samples; changes nothing while multisampling is off",
                          true, {.cost = cost_light});
        if (result != SL_OK)
            return result;
    }
    // Sixteen texture reads for each one a text draw makes, and on text draws alone.
    if (!sl_settings_find(video_key::smooth_text).id) {
        const sl_result result =
            register_bool(video_key::smooth_text, "Smooth text",
                          "Draws the game's text from a smooth curve through its font's pixels, where the original "
                          "blends the nearest four: sharper letters at high resolutions; reads sixteen pixels for each "
                          "one, on text alone",
                          false, {.cost = cost_light});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::texture_packs).id) {
        const sl_result result =
            register_bool(video_key::texture_packs, "Texture packs",
                          "Draws the game's textures from Dolphin texture packs in the textures folder, where one "
                          "holds them; off draws the original textures",
                          false, {.cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::mipmaps).id) {
        const sl_result result = register_bool(
            video_key::mipmaps, "Generated mipmaps",
            "Gives each texture made without smaller levels, the game's or a pack's, the rest of them, which far and "
            "slanted surfaces are drawn from: less shimmer, and less for the GPU to read; off draws them as they are",
            false, {.cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::anisotropy).id) {
        const sl_result result =
            register_choice(video_key::anisotropy, "Anisotropic filtering", anisotropy_names, anisotropy_count, 0,
                            "Keeps textures sharp on surfaces seen at a slant, with up to this many samples a pixel",
                            {.labels = anisotropy_labels, .cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::lod_bias).id) {
        const sl_result result =
            register_int(video_key::lod_bias, "LOD bias",
                         "Moves which of a texture's levels is drawn, in hundredths of a level: below 0 sharper, "
                         "above 0 softer",
                         0, -max_lod_bias, max_lod_bias, {.cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::bloom).id) {
        const sl_result result =
            register_choice(video_key::bloom, "Bloom", bloom_names, bloom_count, 0,
                            "Makes the scene's bright parts glow into what is around them, by this much",
                            {.cost = cost_heavy, .costs = bloom_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::ambient_occlusion).id) {
        const sl_result result =
            register_bool(video_key::ambient_occlusion, "Ambient occlusion",
                          "Darkens the scene's corners and creases and the ground under things, where less light "
                          "would reach",
                          false, {.cost = cost_heavy});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::bounce_lighting).id) {
        const sl_result result =
            register_bool(video_key::bounce_lighting, "Bounce lighting",
                          "Bounces indirect colored light from sunlit floors, glowing panels, lava and the surrounding "
                          "room onto nearby walls, overhangs and characters",
                          false, {.cost = cost_moderate});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::vibrancy).id) {
        const sl_result result =
            register_bool(video_key::vibrancy, "Vibrancy",
                          "Adds subtle filmic contrast, saturation-protected color vibrancy, and hue-preserving "
                          "highlight roll-off to the 3D scene while keeping the 2D HUD untouched",
                          false, {.cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::pixel_lighting).id) {
        const sl_result result =
            register_bool(video_key::pixel_lighting, "Per-pixel lighting",
                          "Lights each pixel by the game's own lights, where the original lights each corner of a "
                          "shape and blends between them; smoother highlights and spots, for a little more GPU",
                          false, {.cost = cost_moderate});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::made_normals).id) {
        const sl_result result =
            register_bool(video_key::made_normals, "Made normals",
                          "Creates surface normals and texture-derived surface relief for shapes the game made "
                          "without them, letting per-pixel lighting, added lights, specular highlights and reflections "
                          "catch prelit walls and floors",
                          false, {.cost = cost_free});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::added_lights).id) {
        const sl_result result = register_bool(
            video_key::added_lights, "Added lights",
            "Adds dynamic point lights from glowing map fixtures, console lights and host scene lights onto walls, "
            "floors and characters, with soft-depth blending on intersecting particles",
            false, {.cost = cost_moderate});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::improved_effects).id) {
        const sl_result result = register_bool(
            video_key::improved_effects, "Improved effects (Experimental WIP)",
            "Experimental WIP (temporarily disabled): upgrades effects with HDR accumulation, volumetric shading and "
            "smooth upsampling. Dynamic lights on effects remain under Added lights",
            false, {.cost = cost_moderate});
        if (result != SL_OK)
            return result;
    }
    if constexpr (!improved_effects_enabled) {
        if (const sl_setting setting = sl_settings_find(video_key::improved_effects); setting.id)
            (void)sl_settings_set_available(setting, 0, improved_effects_wip_note);
    }
    if (!sl_settings_find(video_key::effect_scatter_bias).id) {
        sl_setting_desc desc{};
        desc.key = video_key::effect_scatter_bias;
        desc.type = SL_SETTING_FLOAT;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.default_float = 0.0;
        desc.min_float = -1.0;
        desc.max_float = 1.0;
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::effect_emission_exposure).id) {
        sl_setting_desc desc{};
        desc.key = video_key::effect_emission_exposure;
        desc.type = SL_SETTING_FLOAT;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.default_float = 0.15;
        desc.min_float = 0.0;
        desc.max_float = 1.0;
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::effect_ambient_floor).id) {
        sl_setting_desc desc{};
        desc.key = video_key::effect_ambient_floor;
        desc.type = SL_SETTING_FLOAT;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.default_float = 0.0;
        desc.min_float = 0.0;
        desc.max_float = 0.25;
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::effect_debug_view).id) {
        sl_setting_desc desc{};
        desc.key = video_key::effect_debug_view;
        desc.type = SL_SETTING_INT;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.default_int = 0;
        desc.min_int = 0;
        desc.max_int = 10;
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::effect_no_dither).id) {
        sl_setting_desc desc{};
        desc.key = video_key::effect_no_dither;
        desc.type = SL_SETTING_BOOL;
        desc.apply = SL_SETTING_APPLY_FRAME;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.default_int = 0;
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::shadows).id) {
        const sl_result result = register_choice(
            video_key::shadows, "Shadows", shadows_names, shadows_count, 0,
            "Things cast shadows from the sun or the brightest far light, on themselves and what is under them, in "
            "place of the game's round ones; higher is sharper and reaches farther, for more GPU. Rays trace each "
            "shadow toward the light instead of drawing maps, on a build and GPU with ray queries; without them, "
            "medium maps are drawn and the choice says why",
            {.cost = cost_heavy, .costs = shadows_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::reflections).id) {
        const sl_result result = register_choice(
            video_key::reflections, "Reflections", reflections_names, reflections_count, 0,
            "Water and glossy floors, walls and characters reflect the scene as strongly as their materials give; "
            "planar mirrors the largest flat floor or water plane, for more GPU; screen reflects what the screen and "
            "a live 360-degree probe show, for less. Rays trace each reflection through the scene geometry and "
            "surroundings on a build and GPU with ray queries; without them, screen reflections are drawn instead",
            {.cost = cost_heavy, .costs = reflections_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::draw_distance).id) {
        const sl_result result = register_choice(
            video_key::draw_distance, "Draw distance", draw_distance_names, draw_distance_count, 0,
            "How far the game draws what it hides by its distance, such as enemies, boxes and marks on the ground: "
            "at the game's own distances, or out to the far edge of the view. Only the picture changes; the game "
            "plays as it does with the game's",
            {.labels = draw_distance_labels, .cost = cost_unknown, .costs = draw_distance_costs});
        if (result != SL_OK)
            return result;
    }
    if (!sl_settings_find(video_key::backend).id) {
        const sl_result result = register_choice(
            video_key::backend, "Graphics backend", backend_names, backend_count, 0,
            "Graphics API used to render the game; switches live without restarting. Auto chooses the platform's "
            "native backend (Vulkan, Metal, or Direct3D 12) and falls back to OpenGL",
            {.labels = backend_labels, .cost = cost_unknown});
        if (result != SL_OK)
            return result;
        if (!gpu::has_gl_backend()) {
            const sl_setting s = sl_settings_find(video_key::backend);
            for (uint32_t i = 0; i < backend_count; ++i)
                if (std::strcmp(backend_names[i], "opengl") == 0)
                    (void)sl_settings_set_choice_available(s, i, 0, "This build was configured without OpenGL");
        }
    }
    // Last, so its settings are there to read; applied at once, as it applies nothing itself, and never saved.
    if (sl_settings_find(video_key::preset).id)
        return SL_OK;
    sl_setting_desc desc{};
    desc.key = video_key::preset;
    desc.type = SL_SETTING_CHOICE;
    desc.apply = SL_SETTING_APPLY_NOW;
    desc.flags = SL_SETTING_TRANSIENT;
    desc.label = "Preset";
    desc.help = "Sets the picture's quality and effects together: original as the console shows the game, at its "
                "resolution and shape with nothing added; performance adding dynamic resolution scaling and generated "
                "mipmaps for modest GPUs; standard the clean widescreen picture at the window's size; enhanced adding "
                "SMAA, 8x anisotropy, smooth text, vibrancy, per-pixel and dynamic lighting, and low shadows; ultra "
                "stepping up to SMAA ultra, 16x anisotropy, far draw distance, faint bloom, ambient occlusion, bounce "
                "lighting, medium shadows and screen reflections; ray traced enabling ray-traced shadows and "
                "reflections; custom is any other mix. Texture packs and UI scale are never changed by presets";
    desc.choices = preset_names;
    desc.choice_labels = preset_labels;
    desc.choice_count = preset_count;
    // Standard: every setting at its default, which a reset of the preset, as a settings page's, gives back.
    desc.default_int = preset_standard;
    desc.gpu_cost = cost_heavy;
    desc.choice_costs = preset_costs;
    sl_setting setting;
    return sl_settings_register(&desc, &setting);
}

// The level a preset's name is, or preset_count for a name the window system does not know.
uint32_t preset_level(const char* name) {
    for (uint32_t i = 0; name && i < preset_count; ++i)
        if (!std::strcmp(name, preset_names[i]))
            return i;
    return preset_count;
}

// The value a level, not custom, gives one of the preset's settings in *out, as the setting's info has its target:
// a bool's 0 or 1, an int, a choice's index. The level's change for it, else its default; also the default for a
// change the setting cannot take, a name its list lacks or a number outside its range, as a port's own registration
// may make. False for a setting that is not registered or is not a bool, an int or a choice.
bool preset_value(uint32_t level, const char* key, sl_setting setting, const sl_setting_info& info, int64_t* out) {
    if (!setting.id || !settings_default_int(setting, out))
        return false;
    for (const PresetChange& change : preset_levels[level]) {
        if (std::strcmp(change.key, key))
            continue;
        if (change.choice) {
            for (uint32_t i = 0; info.type == SL_SETTING_CHOICE && i < info.choice_count; ++i)
                if (const char* name = sl_settings_get_choice_name(setting, i);
                    name && !std::strcmp(name, change.choice))
                    *out = i;
        } else if (info.type == SL_SETTING_BOOL ||
                   (info.type == SL_SETTING_INT && change.value >= info.min_int && change.value <= info.max_int)) {
            *out = change.value;
        }
    }
    return true;
}

// Whether each of the level's registered settings has the level's value as its target.
bool preset_matches(uint32_t level) {
    for (uint32_t m = 0; m < preset_member_count; ++m) {
        if (!preset_sets(level, m))
            continue;
        const char* const key = preset_members[m];
        const sl_setting setting = sl_settings_find(key);
        sl_setting_info info{};
        int64_t value;
        if (setting.id && sl_settings_get_info(setting, &info) == SL_OK &&
            preset_value(level, key, setting, info, &value) && info.target_int != value)
            return false;
    }
    return true;
}

// "key=value" for sl_settings_override, the value as sl_settings_set_text reads it; false when it does not fit.
bool override_text(char (&out)[128], const char* key, sl_setting setting, const sl_setting_info& info, int64_t value) {
    int written;
    if (info.type == SL_SETTING_CHOICE) {
        const char* const name = sl_settings_get_choice_name(setting, static_cast<uint32_t>(value));
        if (!name)
            return false;
        written = std::snprintf(out, sizeof out, "%s=%s", key, name);
    } else if (info.type == SL_SETTING_BOOL) {
        written = std::snprintf(out, sizeof out, "%s=%s", key, value ? "true" : "false");
    } else {
        written = std::snprintf(out, sizeof out, "%s=%" PRId64, key, value);
    }
    return written > 0 && static_cast<size_t>(written) < sizeof out;
}

// A picture setting's chosen name as its place in `names`, the mode's value: 0, the list's first, for a name that
// is not in it and for a setting that is not registered. A port that registered the setting first may list fewer
// modes, or list them in another order.
uint32_t read_choice(sl_setting setting, const char* const* names, uint32_t count) {
    const char* const name =
        setting.id ? sl_settings_get_choice_name(setting, sl_settings_get_choice(setting)) : nullptr;
    for (uint32_t i = 0; name && i < count; ++i)
        if (!std::strcmp(name, names[i]))
            return i;
    return 0;
}

// A limiter's rate in whole Hz, rounded, at most max_frame_limit; 0 for none.
int64_t whole_hz(sl_rate rate) {
    if (!sl_rate_is_valid(rate))
        return 0;
    const uint64_t hz = (uint64_t{rate.num} + rate.den / 2) / rate.den;
    return static_cast<int64_t>(std::min<uint64_t>(hz, max_frame_limit));
}

// An input event as the overlay takes it; false for one it has no event for.
bool to_ui(const sl_input_event& event, sl_ui_event& out) {
    out = sl_ui_event{};
    out.code = event.code;
    out.down = event.value != 0 ? 1 : 0;
    switch (event.type) {
    case SL_INPUT_EVENT_KEY: out.type = SL_UI_EVENT_KEY; return true;
    case SL_INPUT_EVENT_MOUSE_BUTTON:
        if (event.code < 1 || event.code > 5)
            return false;
        out.type = SL_UI_EVENT_MOUSE_BUTTON;
        out.code = ui_mouse_buttons[static_cast<uint32_t>(event.code) - 1u];
        return true;
    case SL_INPUT_EVENT_GAMEPAD_BUTTON: out.type = SL_UI_EVENT_GAMEPAD_BUTTON; return true;
    case SL_INPUT_EVENT_GAMEPAD_AXIS: {
        const bool trigger =
            event.code == SL_INPUT_GAMEPAD_LEFT_TRIGGER || event.code == SL_INPUT_GAMEPAD_RIGHT_TRIGGER;
        out.type = SL_UI_EVENT_GAMEPAD_AXIS;
        out.down = 0;
        out.x = std::clamp(static_cast<float>(event.value) / 32767.0f, trigger ? 0.0f : -1.0f, 1.0f);
        return true;
    }
    default: return false;
    }
}

// Host clock times become the runtime's: each keeps its age as of host_now, measured back from rt_now. Before the
// runtime runs every time is 0, its start, so an event then holds back no later one (input's times only grow).
struct TimeMap {
    uint64_t host_now;
    uint64_t rt_now;

    static TimeMap now() {
        const uint64_t host = sl_time_now_ns();
        return {host, sl_runtime_is_running() ? sl_runtime_time_ns() : 0};
    }
    uint64_t operator()(uint64_t host_ns) const {
        const uint64_t age = host_now - std::min(host_ns, host_now);
        return rt_now - std::min(age, rt_now);
    }
};

// window_display()'s, as one value for any thread: bit 63 says there is a display and bit 62 is
// sonar.video.widescreen, over the height from bit 31 and the width from bit 0, 31 bits each.
std::atomic<uint64_t> g_display{0};
constexpr uint64_t display_set = uint64_t{1} << 63;
constexpr uint64_t display_widescreen = uint64_t{1} << 62;
constexpr uint64_t display_side = (uint64_t{1} << 31) - 1;

void set_display(uint32_t width, uint32_t height, bool widescreen) {
    g_display.store(display_set | (widescreen ? display_widescreen : 0) | (height & display_side) << 31 |
                        (width & display_side),
                    std::memory_order_release);
}

// window_draw_distance()'s, for any thread: the bound window's sonar.video.draw_distance, from the bind and then each
// frame_begin of that window. 1, the game's, with no window bound.
std::atomic<float> g_draw_distance{1.0f};

void set_draw_distance(float factor) { g_draw_distance.store(factor, std::memory_order_release); }

// With no window bound: no display, and the game's draw distance.
void clear_display() {
    g_display.store(0, std::memory_order_release);
    set_draw_distance(1.0f);
}

// Registers a sonar.window setting unless it is registered: hidden, and applied at once, as the window records it.
sl_result register_remembered(const char* key, sl_setting_type type, int64_t default_int = 0, int64_t min_int = 0,
                              int64_t max_int = 0) {
    if (sl_settings_find(key).id)
        return SL_OK;
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = type;
    desc.flags = SL_SETTING_HIDDEN;
    desc.default_int = default_int;
    desc.min_int = min_int;
    desc.max_int = max_int;
    sl_setting setting;
    return sl_settings_register(&desc, &setting);
}

bool contains(const DisplayArea& d, int64_t x, int64_t y) {
    return x >= d.x && x < int64_t{d.x} + d.width && y >= d.y && y < int64_t{d.y} + d.height;
}

// The edge at `edge`, moved as little as keeps a side of `side` whole on a display's side from `start` of `length`.
int32_t keep_on(int32_t edge, int32_t start, uint32_t length, uint32_t side) {
    const int64_t last = int64_t{start} + length - std::min(side, length);
    return static_cast<int32_t>(std::clamp<int64_t>(edge, start, last));
}

} // namespace

WindowPlace remembered_place(const RememberedPlace& saved, const DisplayArea* displays, uint32_t display_count,
                             const WindowPlace& asked, const char** why) {
    const char* reason = nullptr;
    WindowPlace place = asked;
    place.maximized = saved.maximized;
    const auto find = [&](auto&& match) -> const DisplayArea* {
        for (uint32_t i = 0; i < display_count; ++i)
            if (match(displays[i]))
                return &displays[i];
        return nullptr;
    };
    // The display: the one the middle of the remembered place is on, so a window dragged partly off its display's
    // edge still counts, else the remembered name's, else the asked one.
    const DisplayArea* at = nullptr;
    if (saved.placed) {
        const int64_t middle_x = int64_t{saved.x} + saved.width / 2, middle_y = int64_t{saved.y} + saved.height / 2;
        at = find([&](const DisplayArea& d) { return contains(d, middle_x, middle_y); });
        if (!at)
            reason = "its place is off every display";
    }
    const DisplayArea* target = at;
    if (!target && saved.display && saved.display[0]) {
        target = find([&](const DisplayArea& d) { return d.name && std::strcmp(d.name, saved.display) == 0; });
        if (!target && !reason)
            reason = "its display is not connected";
    }
    if (target && target->id != asked.display) {
        place.display = target->id;
        place.positioned = false; // the asked corner is the asked display's
    }
    if (!target)
        target = find([&](const DisplayArea& d) { return d.id == asked.display; });
    // The size: the remembered one when it fits; else the asked one, made smaller, keeping its shape, when it does
    // not fit either.
    const auto fits = [&](uint32_t width, uint32_t height) {
        return !target || (width <= target->width && height <= target->height);
    };
    if (saved.width && saved.height && fits(saved.width, saved.height)) {
        place.width = saved.width;
        place.height = saved.height;
    } else if (saved.width && saved.height) {
        if (!reason)
            reason = "its size is bigger than its display";
        if (!fits(place.width, place.height) && place.width && place.height) {
            const double scale = 0.9 * std::min(static_cast<double>(target->width) / place.width,
                                                static_cast<double>(target->height) / place.height);
            place.width = std::max<uint32_t>(static_cast<uint32_t>(place.width * scale), 1);
            place.height = std::max<uint32_t>(static_cast<uint32_t>(place.height * scale), 1);
        }
    }
    // The corner: the remembered one, kept whole on its display.
    if (at) {
        place.positioned = true;
        place.x = keep_on(saved.x, at->x, at->width, place.width);
        place.y = keep_on(saved.y, at->y, at->height, place.height);
    }
    if (why)
        *why = reason;
    return place;
}

float window_draw_distance() { return g_draw_distance.load(std::memory_order_acquire); }

bool window_shadows_rays_chosen() { return settings_chosen(video_key::shadows, shadows_names[shadows_count - 1]); }

bool window_reflections_rays_chosen() {
    return settings_chosen(video_key::reflections, reflections_names[reflections_count - 1]);
}

uint32_t window_reflections_chosen() {
    for (uint32_t i = 1; i < reflections_count; ++i)
        if (settings_chosen(video_key::reflections, reflections_names[i]))
            return reflections_modes[i];
    return SL_REFLECTIONS_OFF;
}

uint32_t window_shadows_chosen() {
    for (uint32_t i = 1; i < shadows_count; ++i)
        if (settings_chosen(video_key::shadows, shadows_names[i]))
            return shadows_levels[i];
    return SL_SHADOWS_OFF;
}

uint32_t window_lighting_chosen() {
    uint32_t flags = 0;
    if (settings_chosen_bool(video_key::pixel_lighting))
        flags |= SL_LIGHTING_PER_PIXEL;
    if (settings_chosen_bool(video_key::made_normals))
        flags |= SL_LIGHTING_MADE_NORMALS;
    if (settings_chosen_bool(video_key::added_lights))
        flags |= SL_LIGHTING_ADDED;
    if constexpr (improved_effects_enabled) {
        if (settings_chosen_bool(video_key::improved_effects))
            flags |= SL_LIGHTING_IMPROVED_EFFECTS;
    }
    return flags;
}

bool window_mipmaps_chosen() { return settings_chosen_bool(video_key::mipmaps); }

uint32_t window_anisotropy_chosen() {
    for (uint32_t i = 1; i < anisotropy_count; ++i)
        if (settings_chosen(video_key::anisotropy, anisotropy_names[i]))
            return anisotropy_samples[i];
    return 0;
}

uint32_t window_msaa_chosen() {
    for (uint32_t i = 1; i < msaa_count; ++i)
        if (settings_chosen(video_key::msaa, msaa_names[i]))
            return msaa_samples[i];
    return 1;
}

bool window_smooth_cutouts_chosen() { return settings_chosen_bool(video_key::smooth_cutouts, true); }

bool window_bounce_chosen() { return settings_chosen_bool(video_key::bounce_lighting); }

bool window_display(WindowDisplay* out) {
    const uint64_t display = g_display.load(std::memory_order_acquire);
    if (!(display & display_set))
        return false;
    if (out) {
        out->width = static_cast<uint32_t>(display & display_side);
        out->height = static_cast<uint32_t>(display >> 31 & display_side);
        out->widescreen = (display & display_widescreen) != 0;
    }
    return true;
}

void set_event_route(const EventRoute* route) { g_route = route; }
const EventRoute* installed_event_route() { return g_route; }

void window_frames_start() {
    FrameSignal& f = frame_signal();
    std::lock_guard lock(f.mutex);
    f.running = true;
    f.submitted = 0;
    f.resolved = 0;
    f.ticks_without_frame = 0;
    f.delay.clear();
}

void window_frames_stop() {
    FrameSignal& f = frame_signal();
    {
        std::lock_guard lock(f.mutex);
        f.running = false;
    }
    f.changed.notify_all();
}

void window_frame_submitted(uint64_t serial) {
    // How far into its tick the frame came, which the presentation delay follows; asked outside the signal's lock, as
    // wait_for_frame asks the runtime. An unpaced run's virtual time stands still while a tick runs, so there it is 0.
    double fraction = 0.0;
    const bool timed = runtime_tick_fraction(sl_time_now_ns(), &fraction);
    FrameSignal& f = frame_signal();
    {
        std::lock_guard lock(f.mutex);
        f.submitted = serial;
        if (timed)
            f.delay.submitted(fraction);
    }
    f.changed.notify_all();
}

void window_frame_resolved(uint64_t serial) {
    FrameSignal& f = frame_signal();
    std::lock_guard lock(f.mutex);
    f.resolved = std::max(f.resolved, serial);
}

void window_tick_without_frame() {
    FrameSignal& f = frame_signal();
    {
        std::lock_guard lock(f.mutex);
        ++f.ticks_without_frame;
    }
    f.changed.notify_all();
}

bool WindowSystem::overlay_visible() { return g_route && g_route->visible && g_route->visible() != 0; }

// ---- The surface target ---------------------------------------------------------------------------------------------

void WindowSystem::SurfaceTarget::reset() {
    modes_ = window_ ? platform::surface_swap_modes(window_) : Pacer::swap_immediate;
}

bool WindowSystem::SurfaceTarget::set_swap(uint32_t swap) {
    return window_ ? platform::surface_set_swap(window_, swap) : swap == Pacer::swap_immediate;
}

bool WindowSystem::SurfaceTarget::present() { return window_ ? platform::surface_present(window_) : true; }

// ---- Lifetime -------------------------------------------------------------------------------------------------------

sl_result WindowSystem::init(const sl_window_init_desc& desc) {
    if (desc.flags & ~SL_WINDOW_INIT_NO_FULLSCREEN_KEYS) {
        SL_ERROR(log_module, "sl_window_init_desc.flags 0x%x has unknown flags", desc.flags);
        return SL_ERROR_INVALID_ARGUMENT;
    }
    const sl_result result = platform::init(desc.video_driver);
    if (result != SL_OK)
        return result;
    fullscreen_keys_ = (desc.flags & SL_WINDOW_INIT_NO_FULLSCREEN_KEYS) == 0;
    initialized_ = true;
    quit_ = false;
    // Before the first poll, so a pad present at start comes as the gamepad its mapping makes it.
    load_mappings();
    // Input that is already running gets the devices at the first pump, which drains.
    input_generation_ = 0;
    pump_rule_.reset();
    return SL_OK;
}

void WindowSystem::shutdown() {
    if (!initialized_)
        return;
    const uint64_t now = TimeMap::now().rt_now;
    for (Device& d : devices_) {
        if (d.backend_id && d.input.id)
            sl_input_device_remove(d.input, now);
        d = Device{};
    }
    for (Joystick& j : joysticks_)
        j = Joystick{};
    windows_.for_each([](uint32_t, Window& w) {
        w.swapchain.detach();
        if (!w.is_virtual)
            platform::destroy_window(w.id);
    });
    windows_.clear();
    if (pointer_hidden_)
        platform::show_pointer(true);
    pointer_hidden_ = false;
    bound_ = sl_window{0};
    remember_ = sl_window{0};
    remembered_ = Remembered{};
    following_ = false;
    clear_display();
    preset_overrode_ = 0;
    last_fullscreen_ = SL_WINDOW_BORDERLESS;
    wants_ = 0;
    mods_ = 0;
    hook_ = nullptr;
    hook_user_ = nullptr;
    pointer_hook_ = nullptr;
    pointer_hook_user_ = nullptr;
    wheel_hook_ = nullptr;
    wheel_hook_user_ = nullptr;
    relative_mouse_ = false;
    relative_mouse_applied_ = false;
    cancel_file_dialog();
    platform::shutdown();
    default_gpu_ = image_device_ = nullptr;
    image_ = nullptr;
    overlay_ = nullptr;
    initialized_ = false;
}

// ---- Displays -------------------------------------------------------------------------------------------------------

uint32_t WindowSystem::display_list(sl_display* out, uint32_t capacity) const {
    // Display ids are 32-bit, so the platform writes straight into the handles.
    static_assert(sizeof(sl_display) == sizeof(uint32_t));
    uint32_t ids[16];
    const uint32_t count = platform::displays(ids, 16);
    for (uint32_t i = 0; out && i < capacity && i < count && i < 16; ++i)
        out[i] = sl_display{ids[i]};
    return count;
}

sl_result WindowSystem::display_info(sl_display display, sl_display_info* out) const {
    if (!out || !SL_SIZED_CHECK(sl_display_info, out))
        return SL_ERROR_INVALID_ARGUMENT;
    platform::DisplayInfo info;
    if (!platform::display_info(display.id, &info))
        return SL_ERROR_NOT_FOUND;
    sl_display_info value{};
    static_assert(sizeof(value.name) == sizeof(info.name));
    std::memcpy(value.name, info.name, sizeof(value.name));
    value.x = info.x;
    value.y = info.y;
    value.width = info.width;
    value.height = info.height;
    value.pixel_width = info.pixel_width;
    value.pixel_height = info.pixel_height;
    value.refresh_rate = info.refresh;
    value.content_scale = info.content_scale;
    value.vrr = static_cast<sl_display_vrr>(info.vrr);
    SL_SIZED_WRITE(sl_display_info, out, value);
    return SL_OK;
}

// ---- Windows --------------------------------------------------------------------------------------------------------

sl_window WindowSystem::create(const sl_window_desc& desc) {
    const bool is_virtual = (desc.flags & SL_WINDOW_VIRTUAL) != 0;
    if (!valid_mode(desc.mode) || !valid_pacing(desc.pacing) || !valid_limit(desc.frame_limit) ||
        !valid_limit(desc.refresh_rate) ||
        (desc.flags & ~(SL_WINDOW_NO_HIGH_DPI | SL_WINDOW_FIXED_SIZE | SL_WINDOW_VIRTUAL | SL_WINDOW_AT_POSITION |
                        SL_WINDOW_MAXIMIZED | SL_WINDOW_REMEMBER)) != 0 ||
        ((desc.flags & SL_WINDOW_AT_POSITION) && (!valid_coordinate(desc.x) || !valid_coordinate(desc.y)))) {
        SL_ERROR(log_module, "invalid window descriptor");
        return {0};
    }
    const uint32_t width = desc.width ? desc.width : 1280;
    const uint32_t height = desc.height ? desc.height : desc.width ? desc.width * 3 / 4 : 960;
    if (is_virtual && (width > max_virtual_size || height > max_virtual_size || !height)) {
        SL_ERROR(log_module, "a virtual window of %u x %u pixels", width, height);
        return {0};
    }
    platform::DisplayInfo display;
    const uint32_t display_id = desc.display.id ? desc.display.id : platform::primary_display();
    if (!is_virtual && !platform::display_info(display_id, &display)) {
        SL_ERROR(log_module, "no display %u", display_id);
        return {0};
    }
    if (windows_.size() == SL_WINDOW_MAX) {
        SL_ERROR(log_module, "%u windows are open already", SL_WINDOW_MAX);
        return {0};
    }
    uint32_t platform_id = 0;
    bool remembers = false;
    platform::WindowDesc created_pd{};
    if (!is_virtual) {
        WindowPlace place{display_id,
                          width,
                          height,
                          (desc.flags & SL_WINDOW_AT_POSITION) != 0,
                          desc.x,
                          desc.y,
                          (desc.flags & SL_WINDOW_MAXIMIZED) != 0};
        sl_window_mode mode = desc.mode;
        if (desc.flags & SL_WINDOW_REMEMBER)
            remembers = remembered(place, mode);
        created_pd.title = desc.title ? desc.title : "sonarlib";
        created_pd.width = place.width;
        created_pd.height = place.height;
        created_pd.min_width = std::min({width, place.width, min_width});
        created_pd.min_height = std::min({height, place.height, min_height});
        created_pd.mode = to_platform(mode);
        created_pd.display = place.display;
        created_pd.high_dpi = (desc.flags & SL_WINDOW_NO_HIGH_DPI) == 0;
        created_pd.resizable = (desc.flags & SL_WINDOW_FIXED_SIZE) == 0;
        created_pd.positioned = place.positioned;
        created_pd.maximized = place.maximized;
#if defined(__linux__)
        // On Linux (Wayland/X11), GlDevice presents via an embedded native child surface on a standard SDL_Window so
        // live Vulkan <-> OpenGL switches never destroy, reopen, or move the top-level window. FixedSink (GL 1.2)
        // draws straight to the SDL window's GL backbuffer.
        created_pd.opengl = custom_present_ != nullptr;
#else
        created_pd.opengl =
            (default_gpu_ != nullptr && default_gpu_->caps().backend == gpu::Backend::gl) || custom_present_ != nullptr;
#endif
        created_pd.x = place.x;
        created_pd.y = place.y;
        platform_id = platform::create_window(created_pd);
        if (!platform_id)
            return {0};
    }
    const uint32_t id = windows_.create(platform_id);
    Window* w = windows_.get(id);
    if (!w) {
        if (platform_id)
            platform::destroy_window(platform_id);
        return {0};
    }
    if (is_virtual) {
        w->is_virtual = true;
        w->width = width;
        w->height = height;
        w->refresh = sl_rate_is_valid(desc.refresh_rate) ? desc.refresh_rate : sl_rate{60, 1};
        w->vrr = SL_DISPLAY_VRR_OFF;
    } else {
        (void)w->title.assign(created_pd.title);
        w->min_width = created_pd.min_width;
        w->min_height = created_pd.min_height;
        w->high_dpi = created_pd.high_dpi;
        w->resizable = created_pd.resizable;
        w->opengl = created_pd.opengl;
    }
    // A new window has no surface to release before its swapchain claims it.
    if (default_gpu_) {
        sl_result attached = is_virtual ? w->swapchain.attach_offscreen(*default_gpu_, width, height)
                                        : w->swapchain.attach(*default_gpu_, platform::native_window(platform_id));
        if (attached != SL_OK && !is_virtual && default_gpu_->caps().backend == gpu::Backend::gl && !w->opengl) {
            if (recreate_platform_window(*w, true)) {
                platform_id = w->id;
                attached = w->swapchain.attach(*default_gpu_, platform::native_window(platform_id));
            }
        }
        if (attached != SL_OK) {
            const char* env_backend = std::getenv("SONAR_GPU_BACKEND");
            const bool env_forces_sdlgpu = env_backend && std::strcmp(env_backend, "sdlgpu") == 0;
            if (!is_virtual && default_gpu_->caps().backend != gpu::Backend::gl && gpu::has_gl_backend() &&
                !env_forces_sdlgpu && render_can_fallback_to_gl()) {
                SL_WARN(log_module,
                        "window %u: primary GPU backend could not claim window (%s); falling back to OpenGL",
                        platform_id, sl_result_string(attached));
                if (render_switch_backend(SL_GPU_BACKEND_GL, nullptr) == SL_OK) {
                    w = windows_.get(id);
                    platform_id = w ? w->id : 0;
                }
            }
            if (w && !w->swapchain.attached())
                SL_WARN(log_module, "%s %u: no swapchain, it presents through its surface",
                        is_virtual ? "virtual window" : "window", is_virtual ? id : platform_id);
        } else if (!is_virtual) {
            std::snprintf(w->last_driver, sizeof w->last_driver, "%s", default_gpu_->caps().driver);
        }
    }
    if (!w->swapchain.attached())
        w->surface.reset();
    else if (default_gpu_ == image_device_)
        w->swapchain.set_image(image_, overlay_);
    w->pacing = desc.pacing;
    w->frame_limit = desc.frame_limit;
    if (remembers)
        remember_ = sl_window{id};
    refresh_display(*w, true);
    // A window opened while the route wants the keyboard takes text from the start.
    if (!is_virtual && (wants_ & SL_UI_WANTS_KEYBOARD))
        platform::text_input(platform_id, true);
    return {id};
}

void WindowSystem::destroy(sl_window window) {
    if (Window* w = windows_.get(window)) {
        w->swapchain.detach();
        if (!w->is_virtual)
            platform::destroy_window(w->id);
        windows_.destroy(window);
        if (remember_.id == window.id)
            remember_ = sl_window{0};
        if (bound_.id == window.id) {
            bound_ = sl_window{0};
            following_ = false;
            clear_display();
        }
    }
}

sl_result WindowSystem::set_mode(sl_window window, sl_window_mode mode, sl_display display) {
    Window* w = windows_.get(window);
    if (!w || !valid_mode(mode))
        return SL_ERROR_INVALID_ARGUMENT;
    if (w->is_virtual)
        return SL_ERROR_UNSUPPORTED;
    platform::DisplayInfo info;
    if (display.id && !platform::display_info(display.id, &info))
        return SL_ERROR_NOT_FOUND;
    const sl_result result = platform::set_window_mode(w->id, to_platform(mode), display.id);
    refresh_display(*w, false);
    if (result == SL_OK && window.id == bound_.id)
        fullscreen_taken(mode);
    return result;
}

sl_result WindowSystem::set_size(sl_window window, uint32_t width, uint32_t height) {
    Window* w = windows_.get(window);
    if (!w || !width || !height)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!w->is_virtual)
        return platform::set_window_size(w->id, width, height); // a request: info shows what the window took
    if (width > max_virtual_size || height > max_virtual_size)
        return SL_ERROR_INVALID_ARGUMENT;
    if (width == w->width && height == w->height)
        return SL_OK;
    // The image first: when the device cannot make it, the window keeps its size and image.
    if (w->swapchain.attached())
        if (const sl_result result = w->swapchain.resize_offscreen(width, height); result != SL_OK)
            return result;
    w->width = width;
    w->height = height;
    return SL_OK;
}

sl_result WindowSystem::set_position(sl_window window, int32_t x, int32_t y) {
    Window* w = windows_.get(window);
    if (!w || !valid_coordinate(x) || !valid_coordinate(y))
        return SL_ERROR_INVALID_ARGUMENT;
    if (w->is_virtual)
        return SL_ERROR_UNSUPPORTED;
    return platform::set_window_position(w->id, x, y); // a request: info shows where the window went
}

sl_result WindowSystem::set_icon(sl_window window, uint32_t width, uint32_t height, const void* pixels, size_t stride) {
    Window* w = windows_.get(window);
    if (!stride)
        stride = size_t{width} * 4;
    if (!w || !pixels || !width || !height || width > max_icon_size || height > max_icon_size ||
        stride < size_t{width} * 4)
        return SL_ERROR_INVALID_ARGUMENT;
    if (w->is_virtual)
        return SL_ERROR_UNSUPPORTED;
    const sl_result res = platform::set_window_icon(w->id, width, height, pixels, stride);
    if (res == SL_OK) {
        const size_t row_bytes = size_t{width} * 4;
        if (w->icon_pixels.resize(row_bytes * height)) {
            const auto* src = static_cast<const uint8_t*>(pixels);
            for (uint32_t y = 0; y < height; ++y)
                std::memcpy(w->icon_pixels.data() + size_t{y} * row_bytes, src + size_t{y} * stride, row_bytes);
            w->icon_width = width;
            w->icon_height = height;
        }
    }
    return res;
}

bool WindowSystem::remembered(WindowPlace& place, sl_window_mode& mode) {
    if (register_remembered(window_key::width, SL_SETTING_INT, 0, 0, max_remembered_side) != SL_OK ||
        register_remembered(window_key::height, SL_SETTING_INT, 0, 0, max_remembered_side) != SL_OK ||
        register_remembered(window_key::x, SL_SETTING_INT, 0, -max_coordinate, max_coordinate) != SL_OK ||
        register_remembered(window_key::y, SL_SETTING_INT, 0, -max_coordinate, max_coordinate) != SL_OK ||
        register_remembered(window_key::placed, SL_SETTING_BOOL) != SL_OK ||
        register_remembered(window_key::maximized, SL_SETTING_BOOL, place.maximized ? 1 : 0) != SL_OK ||
        register_remembered(window_key::display, SL_SETTING_STRING) != SL_OK) {
        SL_WARN(log_module, "the sonar.window settings cannot be registered: the window opens as asked, and is not "
                            "remembered");
        return false;
    }
    Remembered r{};
    r.width = static_cast<uint32_t>(sl_settings_get_int(sl_settings_find(window_key::width)));
    r.height = static_cast<uint32_t>(sl_settings_get_int(sl_settings_find(window_key::height)));
    r.x = static_cast<int32_t>(sl_settings_get_int(sl_settings_find(window_key::x)));
    r.y = static_cast<int32_t>(sl_settings_get_int(sl_settings_find(window_key::y)));
    r.placed = sl_settings_get_bool(sl_settings_find(window_key::placed)) != 0;
    r.maximized = sl_settings_get_bool(sl_settings_find(window_key::maximized)) != 0;
    if (sl_settings_get_string(sl_settings_find(window_key::display), r.name, sizeof r.name, nullptr) != SL_OK)
        r.name[0] = '\0'; // no display's name is that long: none connected has it
    remembered_ = r;
    // The displays now connected, the primary first.
    uint32_t ids[max_remembered_displays];
    platform::DisplayInfo infos[max_remembered_displays];
    DisplayArea areas[max_remembered_displays];
    uint32_t count = 0;
    const uint32_t connected = std::min(platform::displays(ids, max_remembered_displays), max_remembered_displays);
    for (uint32_t i = 0; i < connected; ++i)
        if (platform::display_info(ids[i], &infos[i]))
            areas[count++] =
                DisplayArea{ids[i], infos[i].name, infos[i].x, infos[i].y, infos[i].width, infos[i].height};
    const RememberedPlace saved{r.width, r.height, r.x, r.y, r.placed, r.maximized, r.name};
    const char* why = nullptr;
    place = remembered_place(saved, areas, count, place, &why);
    // The mode the player chose, so the window opens in it rather than switching after it opened.
    for (uint32_t m = 0; m < mode_count; ++m)
        if (settings_chosen(video_key::mode, mode_names[m])) {
            mode = static_cast<sl_window_mode>(m);
            break;
        }
    const char* on = "";
    for (uint32_t i = 0; i < count; ++i)
        if (areas[i].id == place.display)
            on = areas[i].name;
    if (!r.width && !r.placed && !r.name[0])
        SL_INFO(log_module, "a remembering window opens as asked, %u x %u on %s: nothing is remembered yet",
                place.width, place.height, on);
    else if (why)
        SL_INFO(log_module, "a remembering window opens at %u x %u on %s, not as remembered: %s", place.width,
                place.height, on, why);
    else
        SL_INFO(log_module, "a remembering window opens as remembered, %u x %u%s on %s", place.width, place.height,
                place.maximized ? " maximized" : "", on);
    return true;
}

void WindowSystem::remember_place(const sl_window_info& now, bool placed) {
    // Its windowed size and place, and whether maximized; neither while fullscreen or minimized, nor its size and
    // place while maximized: unmaximized, it goes back to them.
    if (now.minimized)
        return;
    Remembered& r = remembered_;
    if (now.mode == SL_WINDOW_WINDOWED) {
        if (!now.maximized && now.width && now.height && (now.width != r.width || now.height != r.height)) {
            r.width = now.width;
            r.height = now.height;
            (void)sl_settings_set_int(sl_settings_find(window_key::width), r.width);
            (void)sl_settings_set_int(sl_settings_find(window_key::height), r.height);
        }
        if (!now.maximized && placed && (!r.placed || now.x != r.x || now.y != r.y) && valid_coordinate(now.x) &&
            valid_coordinate(now.y)) {
            r.x = now.x;
            r.y = now.y;
            r.placed = true;
            (void)sl_settings_set_int(sl_settings_find(window_key::x), r.x);
            (void)sl_settings_set_int(sl_settings_find(window_key::y), r.y);
            (void)sl_settings_set_bool(sl_settings_find(window_key::placed), 1);
        }
        if ((now.maximized != 0) != r.maximized) {
            r.maximized = now.maximized != 0;
            (void)sl_settings_set_bool(sl_settings_find(window_key::maximized), r.maximized ? 1 : 0);
        }
    }
    // Its display, in any mode, by name: ids last only while the platform runs. Looked up when it changes.
    if (now.display.id && now.display.id != r.display) {
        r.display = now.display.id;
        platform::DisplayInfo d;
        if (platform::display_info(now.display.id, &d) && std::strcmp(d.name, r.name) != 0) {
            std::memcpy(r.name, d.name, sizeof r.name);
            r.name[sizeof r.name - 1] = '\0';
            (void)sl_settings_set_string(sl_settings_find(window_key::display), r.name);
        }
    }
}

void WindowSystem::fullscreen_taken(sl_window_mode mode) {
    if (mode == SL_WINDOW_BORDERLESS || mode == SL_WINDOW_EXCLUSIVE)
        last_fullscreen_ = mode;
}

sl_result WindowSystem::info(sl_window window, sl_window_info* out, bool* placed) {
    const Window* w = windows_.get(window);
    if (!w || !out || !SL_SIZED_CHECK(sl_window_info, out))
        return SL_ERROR_INVALID_ARGUMENT;
    platform::WindowState state{};
    if (w->is_virtual) {
        state.width = state.pixel_width = w->width;
        state.height = state.pixel_height = w->height;
        state.pixel_density = 1.0f;
        state.mode = platform::WindowMode::windowed;
        state.focused = true;
    } else if (!platform::window_state(w->id, &state)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    sl_window_info value{};
    value.width = state.width;
    value.height = state.height;
    value.pixel_width = state.pixel_width;
    value.pixel_height = state.pixel_height;
    value.pixel_density = state.pixel_density;
    value.mode = from_platform(state.mode);
    value.display = sl_display{w->display};
    value.refresh_rate = w->refresh;
    value.vrr = w->vrr;
    value.pacing = w->pacing;
    value.frame_limit = w->pacer.plan().limit;
    value.focused = state.focused ? 1 : 0;
    value.minimized = state.minimized ? 1 : 0;
    value.close_requested = w->close_requested ? 1 : 0;
    value.present_wait = w->swap == Pacer::swap_fifo ? 1 : 0;
    value.x = state.x;
    value.y = state.y;
    value.maximized = state.maximized ? 1 : 0;
    SL_SIZED_WRITE(sl_window_info, out, value);
    if (placed)
        *placed = state.placed;
    return SL_OK;
}

WindowSystem::Window* WindowSystem::find_platform_window(uint32_t id) {
    Window* found = nullptr;
    windows_.for_each([&](uint32_t, Window& w) {
        if (id && w.id == id)
            found = &w;
    });
    return found;
}

void WindowSystem::refresh_display(Window& w, bool force) {
    if (w.is_virtual) { // its display never changes
        if (force)
            replan(w);
        return;
    }
    platform::WindowState state;
    uint32_t display = platform::window_state(w.id, &state) ? state.display : 0;
    if (!display)
        display = w.display;
    platform::DisplayInfo info{};
    const bool known = display && platform::display_info(display, &info);
    const sl_rate refresh = known ? info.refresh : sl_rate{0, 0};
    const bool changed = display != w.display || !sl_rate_equal(refresh, w.refresh) ||
                         sl_rate_is_valid(refresh) != sl_rate_is_valid(w.refresh);
    w.display = display;
    w.refresh = refresh;
    w.vrr = known ? static_cast<sl_display_vrr>(info.vrr) : SL_DISPLAY_VRR_UNKNOWN;
    if (changed || force)
        replan(w);
}

void WindowSystem::replan(Window& w) {
    PresentTarget& target = custom_present_ ? *custom_present_ : w.target();
    const Pacer::Plan plan = Pacer::plan(w.pacing, target.swap_modes(), w.frame_limit, w.refresh);
    if (plan.swap != w.swap) {
        if (!target.set_swap(plan.swap))
            SL_WARN(log_module, "window %u: the target refused swap mode %u", w.id, plan.swap);
        w.swap = plan.swap;
    }
    w.pacer.set_plan(plan);
}

// ---- Events ---------------------------------------------------------------------------------------------------------

WindowSystem::Device* WindowSystem::find_device(uint64_t backend_id) {
    for (Device& d : devices_)
        if (d.backend_id == backend_id)
            return &d;
    return nullptr;
}

bool WindowSystem::Held::record(const sl_input_event& event) {
    const uint32_t code = event.code;
    switch (event.type) {
    case SL_INPUT_EVENT_KEY: {
        if (code >= SL_INPUT_KEY_COUNT)
            return false;
        const uint64_t bit = uint64_t{1} << (code % 64);
        keys[code / 64] = event.value ? keys[code / 64] | bit : keys[code / 64] & ~bit;
        return true;
    }
    case SL_INPUT_EVENT_GAMEPAD_BUTTON: {
        if (code >= SL_INPUT_GAMEPAD_BUTTON_COUNT)
            return false;
        const uint32_t bit = 1u << code;
        buttons = event.value ? buttons | bit : buttons & ~bit;
        return true;
    }
    case SL_INPUT_EVENT_GAMEPAD_AXIS:
        if (code >= axis_count)
            return false;
        axes[code] = event.value;
        return true;
    default: return false;
    }
}

void WindowSystem::attach(Device& d, uint64_t time_ns) {
    // A device script's devices are the only ones (input.h): the host's take no port.
    if (sl_input_script_is_loaded()) {
        d.input = sl_input_device{0};
        return;
    }
    sl_input_device_desc desc{};
    desc.kind = d.kind;
    desc.caps = d.caps;
    desc.backend_id = d.backend_id;
    desc.persistent_id = d.persistent_id;
    desc.name = d.name;
    desc.product = d.product;
    desc.controller_type = d.controller_type;
    // What the device holds starts again from what it joins input with.
    d.held = d.told = Held{};
    d.input = sl_input_device_add(&desc, time_ns);
    if (!d.input.id)
        return;
    input_mark_platform_device(d.input, time_ns);
    sl_input_event held[max_snapshot];
    const uint32_t count = platform::device_snapshot(d.backend_id, time_ns, held, max_snapshot);
    for (uint32_t i = 0; i < count; ++i) {
        sl_input_device_event(d.input, &held[i]);
        (void)d.held.record(held[i]);
        (void)d.told.record(held[i]);
    }
}

void WindowSystem::route_input(Device& d, const sl_input_event& event, uint64_t pump_ns) {
    const bool pressed = event.value != 0;
    if (event.type == SL_INPUT_EVENT_KEY && event.code >= key_left_ctrl && event.code <= key_right_gui) {
        const uint32_t bit = 1u << (event.code - key_left_ctrl);
        mods_ = pressed ? mods_ | bit : mods_ & ~bit;
    }
    // A press the hook or a fullscreen key takes goes nowhere else, and the device is not counted as holding it: its
    // release is harmless. The hook is copied first, as it may install another.
    const bool press = pressed && event.type != SL_INPUT_EVENT_GAMEPAD_AXIS;
    if (const sl_window_input_fn hook = hook_) {
        const sl_window_input_record record{event, d.input, d.kind, modifiers(mods_)};
        if (hook(hook_user_, &record) != 0 && press)
            return;
    }
    if (event.type == SL_INPUT_EVENT_KEY && fullscreen_keys_) {
        const bool alt = (modifiers(mods_) & SL_WINDOW_MOD_ALT) != 0;
        const bool fullscreen_key =
            event.code == key_f11 || (alt && (event.code == key_return || event.code == key_keypad_enter));
        if (pressed && fullscreen_key && windows_.get(bound_)) {
            (void)toggle_fullscreen();
            return;
        }
    }
    sl_ui_event ui;
    const bool to_route = to_ui(event, ui);
    if (to_route && d.kind == SL_INPUT_DEVICE_GAMEPAD && g_route && g_route->gamepad)
        g_route->gamepad(d.pad_family, d.pad_face);
    const bool taken = to_route && route(ui);
    // A release always reaches input, whatever the route did with it.
    const bool release = event.type != SL_INPUT_EVENT_GAMEPAD_AXIS && !pressed;
    if (d.input.id && (!taken || release)) {
        // A press may seat a device without a port: notify the player and briefly buzz a gamepad to identify it.
        const bool unseated = press && sl_input_device_get_port(d.input) == SL_INPUT_PORT_NONE;
        sl_input_device_event(d.input, &event);
        (void)d.told.record(event);
        if (unseated)
            if (const uint32_t port = sl_input_device_get_port(d.input); port != SL_INPUT_PORT_NONE) {
                notice(false, "%s is player %u", device_name(d), port + 1);
                if (d.kind == SL_INPUT_DEVICE_GAMEPAD)
                    (void)sl_input_device_pulse_rumble(d.input, 0.55f, 140);
            }
    }
    if (taken)
        follow_wants(pump_ns);
    // A press or motion the route took counts as held only while the route takes the device's input, so catching
    // up never hands input what the route took: the toggle key's press that hides the overlay stays the overlay's.
    if (!taken || release || (wants_ & wants_bit(d.kind)))
        (void)d.held.record(event);
}

bool WindowSystem::route(const sl_ui_event& event) { return g_route && g_route->handle(event) != 0; }

void WindowSystem::follow_wants(uint64_t time_ns) {
    const uint32_t wants = g_route ? g_route->wants() : 0;
    const uint32_t changed = wants ^ wants_;
    wants_ = wants;
    // Starting to take a device's input, input lets go of what it was told the device holds; stopping, it is told
    // what the device holds now.
    const auto follow = [&](sl_input_device_kind kind) {
        const uint32_t bit = wants_bit(kind);
        if (!(changed & bit))
            return;
        const bool taken = (wants & bit) != 0;
        for (Device& d : devices_)
            if (d.backend_id && d.kind == kind)
                tell(d, taken ? Held{} : d.held, time_ns);
    };
    if (changed & SL_UI_WANTS_KEYBOARD) {
        const bool on = (wants & SL_UI_WANTS_KEYBOARD) != 0;
        windows_.for_each([on](uint32_t, Window& w) {
            if (!w.is_virtual)
                platform::text_input(w.id, on);
        });
    }
    follow(SL_INPUT_DEVICE_KEYBOARD);
    follow(SL_INPUT_DEVICE_GAMEPAD);
}

void WindowSystem::tell(Device& d, const Held& target, uint64_t time_ns) {
    if (!d.input.id)
        return;
    const auto send = [&](sl_input_event_type type, uint32_t code, int32_t value) {
        const sl_input_event event{time_ns, static_cast<uint16_t>(type), static_cast<uint16_t>(code), value};
        sl_input_device_event(d.input, &event);
    };
    for (uint32_t word = 0; word < SL_INPUT_KEY_COUNT / 64; ++word)
        for (uint64_t diff = d.told.keys[word] ^ target.keys[word]; diff; diff &= diff - 1) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(diff));
            send(SL_INPUT_EVENT_KEY, word * 64 + bit, (target.keys[word] >> bit) & 1 ? 1 : 0);
        }
    for (uint32_t diff = d.told.buttons ^ target.buttons; diff; diff &= diff - 1) {
        const uint32_t button = static_cast<uint32_t>(std::countr_zero(diff));
        send(SL_INPUT_EVENT_GAMEPAD_BUTTON, button, (target.buttons >> button) & 1 ? 1 : 0);
    }
    for (uint32_t axis = 0; axis < Held::axis_count; ++axis)
        if (d.told.axes[axis] != target.axes[axis])
            send(SL_INPUT_EVENT_GAMEPAD_AXIS, axis, target.axes[axis]);
    d.told = target;
}

void WindowSystem::update_pointer() {
    bool hide = false;
    bool want_relative = false;
    if (const Window* w = windows_.get(bound_); w && !w->is_virtual && wants_ == 0 && !file_dialog_active()) {
        platform::WindowState state;
        hide = platform::window_state(w->id, &state) && state.mode != platform::WindowMode::windowed;
        want_relative = relative_mouse_;
    }
    if (const Window* w = windows_.get(bound_); w && !w->is_virtual && want_relative != relative_mouse_applied_) {
        relative_mouse_applied_ = want_relative;
        platform::set_relative_mouse(w->id, want_relative);
    }
    if (want_relative)
        hide = true;
    if (hide != pointer_hidden_) {
        pointer_hidden_ = hide;
        platform::show_pointer(!hide);
    }
}

sl_result WindowSystem::pump() {
    // Drained near a partition's deadline (PumpRule), and always while the overlay is shown, which answers each
    // present, while a native file dialog is active (Linux XDG Portal delivers via D-Bus / SDL events), or when input
    // started since the last pump. Now is the present's time on the runtime's clock. A pump that does not drain still
    // takes a device script's close, dispatches completed file dialogs, and runs input's update, as each pump did.
    const uint64_t generation = input_generation();
#if defined(SL_PLATFORM_CONSOLE)
    const bool force_drain = true;
#else
    const bool force_drain = generation != input_generation_ || overlay_visible() || file_dialog_active();
#endif
    if (!pump_rule_.drains(runtime_frame_time(sl_time_now_ns()), runtime_next_partition_deadline(), force_drain)) {
        window_dispatch_file_dialogs();
        take_script_requests();
        sl_input_update();
        return SL_OK;
    }
    // Input started, or started again, since the last pump: every device joins it.
    if (generation != input_generation_) {
        input_generation_ = generation;
        if (sl_input_is_initialized()) {
            const uint64_t now = TimeMap::now().rt_now;
            for (Device& d : devices_)
                if (d.backend_id)
                    attach(d, now);
        }
    }

    follow_wants(TimeMap::now().rt_now);

    platform::Event events[poll_batch];
    for (uint32_t poll = 0; poll < max_polls; ++poll) {
        const uint32_t count = platform::poll(events, poll_batch);
        // Sampled after the poll, so no event is younger than host_now.
        const TimeMap map = TimeMap::now();
        for (uint32_t i = 0; i < count; ++i) {
            const platform::Event& e = events[i];
            switch (e.kind) {
            case platform::EventKind::device_added: device_added(e, map.rt_now); break;
            case platform::EventKind::device_removed: device_removed(e.device, map.rt_now); break;
            case platform::EventKind::joystick_added: joystick_added(e); break;
            case platform::EventKind::joystick_removed: joystick_removed(e.device); break;
            case platform::EventKind::joystick_input: break;
            case platform::EventKind::input:
                if (Device* d = find_device(e.device)) {
                    sl_input_event event = e.input;
                    event.time_ns = map(event.time_ns);
                    route_input(*d, event, map.rt_now);
                }
                break;
            case platform::EventKind::pointer:
            case platform::EventKind::wheel:
            case platform::EventKind::text:
            case platform::EventKind::window_focus: {
                // The window system forgets the modifier keys when a window loses focus, as the overlay does its
                // own.
                if (e.kind == platform::EventKind::window_focus && !e.focused)
                    mods_ = 0;
                sl_ui_event ui{};
                if (e.kind == platform::EventKind::pointer) {
                    if ((wants_ & SL_UI_WANTS_MOUSE) == 0 && pointer_hook_ != nullptr)
                        pointer_hook_(pointer_hook_user_, e.x, e.y, e.dx, e.dy);
                    ui.type = SL_UI_EVENT_MOUSE_MOVE;
                    ui.x = e.x;
                    ui.y = e.y;
                } else if (e.kind == platform::EventKind::wheel) {
                    if ((wants_ & SL_UI_WANTS_MOUSE) == 0 && wheel_hook_ != nullptr)
                        wheel_hook_(wheel_hook_user_, e.x, e.y);
                    ui.type = SL_UI_EVENT_MOUSE_WHEEL;
                    ui.x = -e.x; // the overlay's x is positive left
                    ui.y = e.y;
                } else if (e.kind == platform::EventKind::text) {
                    ui.type = SL_UI_EVENT_TEXT;
                    ui.text = e.text;
                } else {
                    ui.type = SL_UI_EVENT_FOCUS;
                    ui.down = e.focused ? 1 : 0;
                }
                if (route(ui))
                    follow_wants(map.rt_now);
                break;
            }
            case platform::EventKind::window_close:
                if (Window* w = find_platform_window(e.window))
                    w->close_requested = true;
                break;
            case platform::EventKind::window_display:
                if (Window* w = find_platform_window(e.window))
                    refresh_display(*w, false);
                break;
            case platform::EventKind::displays_changed:
                windows_.for_each([this](uint32_t, Window& w) { refresh_display(w, false); });
                break;
            case platform::EventKind::quit: quit_ = true; break;
            }
        }
        if (count < poll_batch)
            break;
    }
    char drop_path[SL_FS_PATH_SIZE];
    uint32_t drop_window = 0;
    while (platform::poll_dropped_file(&drop_window, drop_path, sizeof drop_path)) {
        sl_ui_event ui{};
        ui.type = SL_UI_EVENT_DROP_FILE;
        ui.text = drop_path;
        if (route(ui))
            follow_wants(TimeMap::now().rt_now);
    }
    window_dispatch_file_dialogs();
    take_script_requests();
    update_pointer();
    sl_input_update();
    return SL_OK;
}

void WindowSystem::take_script_requests() {
    // A close step is the platform's quit (input.h); a size step a player's drag of the bound window's edge.
    if (input_take_script_close())
        quit_ = true;
    uint32_t width = 0, height = 0;
    if (input_take_script_size(width, height) && windows_.get(bound_))
        (void)set_size(bound_, width, height);
}

void WindowSystem::rumble(sl_input_device device, uint64_t backend_id, float intensity, bool hard_stop) {
    const Device* d = find_device(backend_id);
    if (backend_id && d && d->input.id == device.id)
        platform::rumble(backend_id, intensity, hard_stop);
}

// ---- Devices --------------------------------------------------------------------------------------------------------

void WindowSystem::notice(bool warn, const char* format, ...) {
    if (!g_route || !g_route->notice || sl_input_script_is_loaded())
        return;
    char text[160];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    g_route->notice(text, warn ? 1 : 0);
}

const char* WindowSystem::device_name(const Device& d) {
    if (d.name[0])
        return d.name;
    return d.kind == SL_INPUT_DEVICE_KEYBOARD ? "Keyboard" : d.kind == SL_INPUT_DEVICE_MOUSE ? "Mouse" : "Controller";
}

void WindowSystem::device_added(const platform::Event& e, uint64_t time_ns) {
    Device* d = find_device(e.device);
    if (!d)
        d = find_device(0);
    if (!d) {
        SL_WARN(log_module, "more than %u devices; ignoring one", max_devices);
        return;
    }
    const bool again = d->backend_id == e.device;
    if (again && d->input.id)
        sl_input_device_remove(d->input, time_ns);
    *d = Device{e.device, e.device_kind, e.caps, e.persistent_id};
    d->pad_family = static_cast<uint8_t>(e.pad.family);
    std::memcpy(d->pad_face, e.pad.face, sizeof d->pad_face);
    d->controller_type = e.controller_type;
    std::memcpy(d->name, e.name, sizeof d->name);
    d->name[sizeof d->name - 1] = '\0';
    std::memcpy(d->product, e.product, sizeof d->product);
    d->product[sizeof d->product - 1] = '\0';
    // A joystick a mapping made a gamepad comes back as one.
    for (Joystick& j : joysticks_)
        if (j.backend_id == e.device)
            j = Joystick{};
    attach(*d, time_ns);
    // The keyboard and the mouse are there from the start; a pad is news.
    if (d->kind != SL_INPUT_DEVICE_GAMEPAD || again)
        return;
    const uint32_t port = d->input.id ? sl_input_device_get_port(d->input) : SL_INPUT_PORT_NONE;
    if (port != SL_INPUT_PORT_NONE)
        notice(false, "%s connected: player %u", device_name(*d), port + 1);
    else if (d->input.id && sl_input_get_seating() != SL_INPUT_SEATING_PLUG)
        notice(false, "%s connected: press Start to join", device_name(*d));
    else
        notice(false, "%s connected", device_name(*d));
}

void WindowSystem::device_removed(uint64_t backend_id, uint64_t time_ns) {
    Device* d = find_device(backend_id);
    if (!d)
        return;
    const uint32_t port = d->input.id ? sl_input_device_get_port(d->input) : SL_INPUT_PORT_NONE;
    if (d->input.id)
        sl_input_device_remove(d->input, time_ns);
    if (d->kind == SL_INPUT_DEVICE_GAMEPAD) {
        if (port != SL_INPUT_PORT_NONE)
            notice(true, "%s disconnected: player %u", device_name(*d), port + 1);
        else
            notice(false, "%s disconnected", device_name(*d));
    }
    *d = Device{};
}

void WindowSystem::joystick_added(const platform::Event& e) {
    Joystick* j = nullptr;
    for (Joystick& entry : joysticks_)
        if (entry.backend_id == e.device || (!j && entry.backend_id == 0))
            j = &entry;
    if (!j) {
        SL_WARN(log_module, "more than %u unmapped joysticks; ignoring %s", max_joysticks, e.name);
        return;
    }
    *j = Joystick{e.device};
    std::memcpy(j->name, e.name, sizeof j->name);
    j->name[sizeof j->name - 1] = '\0';
    std::memcpy(j->product, e.product, sizeof j->product);
    j->product[sizeof j->product - 1] = '\0';
    j->buttons = e.joystick.buttons;
    j->axes = e.joystick.axes;
    j->hats = e.joystick.hats;
    notice(true, "%s has no controller mapping, so it does nothing", j->name[0] ? j->name : "A joystick");
}

void WindowSystem::joystick_removed(uint64_t backend_id) {
    for (Joystick& j : joysticks_)
        if (j.backend_id == backend_id)
            j = Joystick{};
}

void WindowSystem::load_mappings() {
    char dir[fs::max_host_path];
    size_t size = 0;
    if (sl_fs_user_dir(SL_USER_DIR_CONFIG, dir, sizeof dir, &size) != SL_OK)
        return;
    fs::PathBuf path;
    if (!(path.assign(dir, size) && path.append_raw("/gamecontrollerdb.txt", 21)))
        return;
    if (fs::host_stat(path.c_str()).kind != fs::HostKind::file)
        return;
    ByteBuffer text;
    if (fs::host_read_file(path.c_str(), text) != SL_OK) {
        SL_WARN(log_module, "cannot read %s", path.c_str());
        return;
    }
    const uint32_t added = platform::add_gamepad_mappings(reinterpret_cast<const char*>(text.data()), text.size());
    SL_INFO(log_module, "%s: %u gamepad mappings added", path.c_str(), added);
}

// ---- Video settings -------------------------------------------------------------------------------------------------

sl_result WindowSystem::settings_bind(sl_window window) {
    Window* w = windows_.get(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    // The defaults are the window's mode, pacing and limiter's rate as asked, when each setting is registered.
    sl_window_info now{};
    (void)info(window, &now);
    if (const sl_result result = register_video_settings(now.mode, w->pacing, whole_hz(w->frame_limit));
        result != SL_OK)
        return result;
    // Those the running sink cannot draw are marked unavailable, from now until the renderer stops.
    render_mark_video_settings();
    // Taken out and put back, the watch is installed once, though an earlier bind failed before installing it.
    (void)sl_settings_remove_watch(video_watch, nullptr);
    if (const sl_result result = sl_settings_add_watch(video_watch, nullptr); result != SL_OK)
        return result;
    if (bound_.id != window.id) {
        following_ = false; // until the new window's first frame
        clear_display();
    }
    bound_ = window;
    apply_video_mode();
    apply_video_pacing();
    apply_video_interpolation();
    apply_video_resolution();
    apply_video_picture();
    refresh_hdr_availability();
    apply_video_hdr();
    if (const sl_setting backend_s = sl_settings_find(video_key::backend); backend_s.id)
        backend_last_choice_ = sl_settings_get_choice(backend_s);
    // A preset on the command line, taken before it was registered, overrides its settings for the session. They are
    // the start's, as each named on the command line itself is: applied now, before the game makes what they change,
    // not at the first frame's start, after it made it.
    if (const sl_setting preset = sl_settings_find(video_key::preset); preset.id && sl_settings_is_overridden(preset)) {
        choose_preset();
        settings_apply(SL_SETTING_APPLY_FRAME);
    } else {
        follow_preset();
    }
    // The display, from the bind: a frame recorded before the window's first frame_begin asks for it too.
    if (info(window, &now) == SL_OK && now.pixel_width && now.pixel_height)
        set_display(now.pixel_width, now.pixel_height, widescreen_);
    set_draw_distance(draw_distance_);
    return SL_OK;
}

void WindowSystem::video_changed(sl_setting setting) {
    if (same(setting, sl_settings_find(video_key::mode)))
        apply_video_mode();
    else if (same(setting, sl_settings_find(video_key::pacing)) ||
             same(setting, sl_settings_find(video_key::frame_limit)))
        apply_video_pacing();
    else if (same(setting, sl_settings_find(video_key::interpolation)) ||
             same(setting, sl_settings_find(video_key::present_delay)) ||
             same(setting, sl_settings_find(video_key::smooth_motion)))
        apply_video_interpolation();
    else if (same(setting, sl_settings_find(video_key::widescreen)) ||
             same(setting, sl_settings_find(video_key::render_scale)) ||
             same(setting, sl_settings_find(video_key::dynamic_resolution)) ||
             same(setting, sl_settings_find(video_key::ui_scale)))
        apply_video_resolution();
    else if (same(setting, sl_settings_find(video_key::antialiasing)) ||
             same(setting, sl_settings_find(video_key::upscale)) ||
             same(setting, sl_settings_find(video_key::sharpen)) ||
             same(setting, sl_settings_find(video_key::sharpness)) ||
             same(setting, sl_settings_find(video_key::supersampling)) ||
             same(setting, sl_settings_find(video_key::msaa)) ||
             same(setting, sl_settings_find(video_key::specialized_shaders)) ||
             same(setting, sl_settings_find(video_key::exact_materials)) ||
             same(setting, sl_settings_find(video_key::smooth_text)) ||
             same(setting, sl_settings_find(video_key::smooth_cutouts)) ||
             same(setting, sl_settings_find(video_key::texture_packs)) ||
             same(setting, sl_settings_find(video_key::mipmaps)) ||
             same(setting, sl_settings_find(video_key::anisotropy)) ||
             same(setting, sl_settings_find(video_key::lod_bias)) ||
             same(setting, sl_settings_find(video_key::bloom)) ||
             same(setting, sl_settings_find(video_key::ambient_occlusion)) ||
             same(setting, sl_settings_find(video_key::bounce_lighting)) ||
             same(setting, sl_settings_find(video_key::vibrancy)) ||
             same(setting, sl_settings_find(video_key::pixel_lighting)) ||
             same(setting, sl_settings_find(video_key::made_normals)) ||
             same(setting, sl_settings_find(video_key::added_lights)) ||
             same(setting, sl_settings_find(video_key::improved_effects)) ||
             same(setting, sl_settings_find(video_key::effect_scatter_bias)) ||
             same(setting, sl_settings_find(video_key::effect_emission_exposure)) ||
             same(setting, sl_settings_find(video_key::effect_ambient_floor)) ||
             same(setting, sl_settings_find(video_key::effect_debug_view)) ||
             same(setting, sl_settings_find(video_key::effect_no_dither)) ||
             same(setting, sl_settings_find(video_key::shadows)) ||
             same(setting, sl_settings_find(video_key::reflections)) ||
             same(setting, sl_settings_find(video_key::draw_distance)))
        apply_video_picture();
    else if (same(setting, sl_settings_find(video_key::hdr)) ||
             same(setting, sl_settings_find(video_key::hdr_paper_white)) ||
             same(setting, sl_settings_find(video_key::hdr_peak_brightness)) ||
             same(setting, sl_settings_find(video_key::hdr_contrast)) ||
             same(setting, sl_settings_find(video_key::hdr_vibrancy)))
        apply_video_hdr();
    else if (same(setting, sl_settings_find(video_key::backend)))
        apply_video_backend();
    else if (same(setting, sl_settings_find(video_key::preset)))
        choose_preset();
    for (const char* key : preset_members)
        if (same(setting, sl_settings_find(key)))
            follow_preset();
}

void WindowSystem::choose_preset() {
    const sl_setting preset = sl_settings_find(video_key::preset);
    sl_setting_info info{};
    if (preset_writing_ || !preset.id || sl_settings_get_info(preset, &info) != SL_OK || info.type != SL_SETTING_CHOICE)
        return;
    const uint32_t level = preset_level(sl_settings_get_choice_name(preset, static_cast<uint32_t>(info.target_int)));
    if (level >= preset_custom)
        return;
    // Its settings are set together, and a setting a port registered to apply at once runs its watch meanwhile: the
    // preset follows them once, at the end.
    preset_writing_ = true;
    for (uint32_t m = 0; m < preset_member_count; ++m) {
        if (!preset_sets(level, m))
            continue;
        const char* const key = preset_members[m];
        const sl_setting setting = sl_settings_find(key);
        sl_setting_info member{};
        int64_t value;
        if (!setting.id || sl_settings_get_info(setting, &member) != SL_OK ||
            !preset_value(level, key, setting, member, &value))
            continue;
        if (info.overridden) {
            // For the session; a setting the command line names itself keeps its own value.
            char text[128];
            if ((member.overridden && !(preset_overrode_ & (1u << m))) ||
                !override_text(text, key, setting, member, value))
                continue;
            if (sl_settings_override(text) == SL_OK)
                preset_overrode_ |= 1u << m;
        } else if (member.target_int != value) {
            if (member.type == SL_SETTING_BOOL)
                (void)sl_settings_set_bool(setting, value != 0);
            else if (member.type == SL_SETTING_INT)
                (void)sl_settings_set_int(setting, value);
            else
                (void)sl_settings_set_choice(setting, static_cast<uint32_t>(value));
        }
    }
    preset_writing_ = false;
    follow_preset();
}

void WindowSystem::follow_preset() {
    const sl_setting preset = sl_settings_find(video_key::preset);
    sl_setting_info info{};
    if (preset_writing_ || !preset.id || sl_settings_get_info(preset, &info) != SL_OK || info.type != SL_SETTING_CHOICE)
        return;
    // By name, in the preset's own list, which a port that registered it first may shorten or reorder.
    uint32_t matched = info.choice_count, custom = info.choice_count;
    for (uint32_t i = 0; i < info.choice_count && matched == info.choice_count; ++i) {
        const uint32_t level = preset_level(sl_settings_get_choice_name(preset, i));
        if (level == preset_custom)
            custom = i;
        else if (level < preset_custom && preset_matches(level))
            matched = i;
    }
    if (matched == info.choice_count)
        matched = custom;
    if (matched == info.choice_count || matched == static_cast<uint64_t>(info.target_int))
        return;
    preset_writing_ = true;
    if (info.overridden) {
        // The override stays in effect over a stored choice, so the preset reads custom by overriding it again.
        char text[128];
        if (override_text(text, video_key::preset, preset, info, matched))
            (void)sl_settings_override(text);
    } else {
        (void)sl_settings_set_choice(preset, matched);
    }
    preset_writing_ = false;
}

void WindowSystem::apply_video_mode() {
    const Window* w = windows_.get(bound_);
    const sl_setting setting = sl_settings_find(video_key::mode);
    if (!w || !setting.id)
        return;
    const auto mode = static_cast<sl_window_mode>(sl_settings_get_choice(setting));
    platform::WindowState state{};
    if (!w->is_virtual && !platform::window_state(w->id, &state))
        return;
    // A mode the window cannot take is logged once, and the window keeps its own: the platform logs its refusals,
    // with their reason, and this the rest, such as a virtual window's.
    if (to_platform(mode) == state.mode) {
        fullscreen_taken(mode); // say, a window created in it
        return;
    }
    const sl_result result = set_mode(bound_, mode, sl_display{0});
    if (result != SL_OK && (w->is_virtual || result != SL_ERROR_UNSUPPORTED))
        SL_WARN(log_module, "%s %u: cannot take sonar.video.mode %s: %s", w->is_virtual ? "virtual window" : "window",
                w->is_virtual ? bound_.id : w->id, mode_names[static_cast<uint32_t>(mode)], sl_result_string(result));
}

void WindowSystem::apply_video_pacing() {
    const sl_setting pacing = sl_settings_find(video_key::pacing);
    const sl_setting limit = sl_settings_find(video_key::frame_limit);
    if (!windows_.get(bound_) || !pacing.id || !limit.id)
        return;
    const int64_t hz = sl_settings_get_int(limit);
    const sl_rate rate = hz > 0 ? sl_rate{static_cast<uint32_t>(hz), 1} : sl_rate{0, 0};
    (void)set_pacing(bound_, static_cast<sl_window_pacing>(sl_settings_get_choice(pacing)), rate);
}

void WindowSystem::apply_video_interpolation() {
    const sl_setting setting = sl_settings_find(video_key::interpolation);
    interpolate_ = setting.id ? sl_settings_get_bool(setting) != 0 : default_video_interpolation;
    const sl_setting delay = sl_settings_find(video_key::present_delay);
    present_delay_ = delay.id ? sl_settings_get_bool(delay) != 0 : default_video_interpolation;
    const sl_setting smooth = sl_settings_find(video_key::smooth_motion);
    smooth_motion_ = smooth.id ? sl_settings_get_bool(smooth) != 0 : default_video_interpolation;
}

void WindowSystem::apply_video_resolution() {
    const sl_setting widescreen = sl_settings_find(video_key::widescreen);
    const sl_setting scale = sl_settings_find(video_key::render_scale);
    widescreen_ = !widescreen.id || sl_settings_get_bool(widescreen) != 0;
    // A port that registered the setting first may give it another range.
    render_scale_ =
        scale.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(scale), 0, max_render_scale)) : 0;
    const sl_setting dynamic = sl_settings_find(video_key::dynamic_resolution);
    dynamic_resolution_ = dynamic.id && sl_settings_get_bool(dynamic) != 0;
    const sl_setting ui = sl_settings_find(video_key::ui_scale);
    ui_scale_ = ui.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(ui), min_ui_scale, max_ui_scale))
                      : static_cast<uint32_t>(game_ui_scale);
}

void WindowSystem::apply_video_picture() {
    const sl_setting sharpness = sl_settings_find(video_key::sharpness);
    const sl_setting factor = sl_settings_find(video_key::supersampling);
    post_.antialias = static_cast<sl_antialias>(
        read_choice(sl_settings_find(video_key::antialiasing), antialiasing_names, antialiasing_count));
    post_.upscale =
        static_cast<sl_upscale>(read_choice(sl_settings_find(video_key::upscale), upscale_names, upscale_count));
    post_.sharpen =
        static_cast<sl_sharpen>(read_choice(sl_settings_find(video_key::sharpen), sharpen_names, sharpen_count));
    // A port that registered either first may give it another range.
    post_.sharpness =
        static_cast<float>(std::clamp<int64_t>(sharpness.id ? sl_settings_get_int(sharpness) : default_sharpness,
                                               min_sharpness, max_sharpness)) /
        100.0f;
    supersampling_ =
        factor.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(factor), 1, max_supersampling)) : 1;
    samples_ = msaa_samples[read_choice(sl_settings_find(video_key::msaa), msaa_names, msaa_count)];
    const sl_setting specialized = sl_settings_find(video_key::specialized_shaders);
    specialized_shaders_ = !specialized.id || sl_settings_get_bool(specialized) != 0;
    const sl_setting exact = sl_settings_find(video_key::exact_materials);
    exact_materials_ = exact.id && sl_settings_get_bool(exact) != 0;
    const sl_setting smooth = sl_settings_find(video_key::smooth_text);
    smooth_text_ = smooth.id && sl_settings_get_bool(smooth) != 0;
    const sl_setting cutouts = sl_settings_find(video_key::smooth_cutouts);
    smooth_cutouts_ = !cutouts.id || sl_settings_get_bool(cutouts) != 0;
    const sl_setting packs = sl_settings_find(video_key::texture_packs);
    texture_packs_ = packs.id && sl_settings_get_bool(packs) != 0;
    const sl_setting mipmaps = sl_settings_find(video_key::mipmaps);
    mipmaps_ = mipmaps.id && sl_settings_get_bool(mipmaps) != 0;
    anisotropy_ =
        anisotropy_samples[read_choice(sl_settings_find(video_key::anisotropy), anisotropy_names, anisotropy_count)];
    // A port that registered it first may give it another range.
    const sl_setting bias = sl_settings_find(video_key::lod_bias);
    lod_bias_ =
        bias.id ? static_cast<int32_t>(std::clamp<int64_t>(sl_settings_get_int(bias), -max_lod_bias, max_lod_bias)) : 0;
    bloom_ = bloom_levels[read_choice(sl_settings_find(video_key::bloom), bloom_names, bloom_count)];
    const sl_setting occlusion = sl_settings_find(video_key::ambient_occlusion);
    occlusion_ = occlusion.id && sl_settings_get_bool(occlusion) != 0;
    const sl_setting bounce = sl_settings_find(video_key::bounce_lighting);
    bounce_ = bounce.id && sl_settings_get_bool(bounce) != 0;
    const sl_setting vib = sl_settings_find(video_key::vibrancy);
    vibrancy_ = vib.id && sl_settings_get_bool(vib) != 0;
    const sl_setting pixel_lighting = sl_settings_find(video_key::pixel_lighting);
    lighting_ = pixel_lighting.id && sl_settings_get_bool(pixel_lighting) != 0 ? SL_LIGHTING_PER_PIXEL : 0u;
    const sl_setting made_normals = sl_settings_find(video_key::made_normals);
    if (made_normals.id && sl_settings_get_bool(made_normals) != 0)
        lighting_ |= SL_LIGHTING_MADE_NORMALS;
    const sl_setting added_lights = sl_settings_find(video_key::added_lights);
    if (added_lights.id && sl_settings_get_bool(added_lights) != 0)
        lighting_ |= SL_LIGHTING_ADDED;
    if constexpr (improved_effects_enabled) {
        const sl_setting improved_effects = sl_settings_find(video_key::improved_effects);
        if (improved_effects.id && sl_settings_get_bool(improved_effects) != 0)
            lighting_ |= SL_LIGHTING_IMPROVED_EFFECTS;
    }
    const sl_setting eff_bias = sl_settings_find(video_key::effect_scatter_bias);
    effect_scatter_bias_ =
        eff_bias.id ? static_cast<float>(std::clamp(sl_settings_get_float(eff_bias), -1.0, 1.0)) : 0.0f;
    const sl_setting eff_exp = sl_settings_find(video_key::effect_emission_exposure);
    effect_emission_exposure_ =
        eff_exp.id ? static_cast<float>(std::clamp(sl_settings_get_float(eff_exp), 0.0, 1.0)) : 0.15f;
    const sl_setting eff_floor = sl_settings_find(video_key::effect_ambient_floor);
    effect_ambient_floor_ =
        eff_floor.id ? static_cast<float>(std::clamp(sl_settings_get_float(eff_floor), 0.0, 0.25)) : 0.0f;
    const sl_setting eff_dbg = sl_settings_find(video_key::effect_debug_view);
    effect_debug_view_ =
        eff_dbg.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(eff_dbg), 0, 10)) : 0u;
    const sl_setting eff_nd = sl_settings_find(video_key::effect_no_dither);
    effect_no_dither_ = eff_nd.id && sl_settings_get_bool(eff_nd) != 0;
    shadows_ = shadows_levels[read_choice(sl_settings_find(video_key::shadows), shadows_names, shadows_count)];
    reflections_ =
        reflections_modes[read_choice(sl_settings_find(video_key::reflections), reflections_names, reflections_count)];
    draw_distance_ = draw_distance_factors[read_choice(sl_settings_find(video_key::draw_distance), draw_distance_names,
                                                       draw_distance_count)];
}

void WindowSystem::refresh_hdr_availability() {
    const sl_setting setting = sl_settings_find(video_key::hdr);
    if (!setting.id)
        return;
    const Window* w = windows_.get(bound_);
    const bool supported = w && w->swapchain.attached() && w->swapchain.supports_hdr();
    (void)sl_settings_set_available(setting, supported ? 1 : 0,
                                    supported ? nullptr : "This display or GPU backend does not support HDR output");
    const bool on = supported && sl_settings_get_bool(setting) != 0;
    const char* const reason = !supported ? "This display or GPU backend does not support HDR output"
                               : !on      ? "Turn on HDR output to adjust"
                                          : nullptr;
    for (const char* key : {video_key::hdr_paper_white, video_key::hdr_peak_brightness, video_key::hdr_contrast,
                            video_key::hdr_vibrancy}) {
        const sl_setting sub = sl_settings_find(key);
        if (sub.id)
            (void)sl_settings_set_available(sub, on ? 1 : 0, reason);
    }
}

void WindowSystem::apply_video_hdr() {
    const sl_setting setting = sl_settings_find(video_key::hdr);
    hdr_ = setting.id && sl_settings_get_bool(setting) != 0;
    const sl_setting pw_s = sl_settings_find(video_key::hdr_paper_white);
    const sl_setting pk_s = sl_settings_find(video_key::hdr_peak_brightness);
    const sl_setting ct_s = sl_settings_find(video_key::hdr_contrast);
    const sl_setting vb_s = sl_settings_find(video_key::hdr_vibrancy);
    hdr_paper_white_ = pw_s.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(pw_s), 80, 600)) : 220u;
    hdr_peak_brightness_ =
        pk_s.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(pk_s), 300, 2000)) : 800u;
    hdr_contrast_ = ct_s.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(ct_s), 0, 100)) : 35u;
    hdr_vibrancy_ = vb_s.id ? static_cast<uint32_t>(std::clamp<int64_t>(sl_settings_get_int(vb_s), 0, 100)) : 25u;
    refresh_hdr_availability();
    Window* w = windows_.get(bound_);
    if (!w || !w->swapchain.attached())
        return;
    w->swapchain.set_hdr_tuning(static_cast<float>(hdr_paper_white_), static_cast<float>(hdr_peak_brightness_),
                                static_cast<float>(hdr_contrast_) / 100.0f, static_cast<float>(hdr_vibrancy_) / 100.0f);
    const bool want = hdr_ && w->swapchain.supports_hdr();
    if (!w->swapchain.set_hdr(want) && want)
        SL_WARN(log_module, "HDR output could not be enabled on this window; keeping SDR");
    if (following_)
        followed_.format = w->swapchain.format();
}

void WindowSystem::apply_video_backend() {
    if (backend_reverting_)
        return;
    const sl_setting setting = sl_settings_find(video_key::backend);
    if (!setting.id)
        return;
    const uint32_t choice = sl_settings_get_choice(setting);
    const char* const name = sl_settings_get_choice_name(setting, choice);
    if (!name)
        return;
    sl_gpu_backend want_backend = SL_GPU_BACKEND_AUTO;
    const char* want_driver = nullptr;
    if (std::strcmp(name, "opengl") == 0) {
        want_backend = SL_GPU_BACKEND_GL;
    } else if (std::strcmp(name, "gl1") == 0) {
        want_backend = SL_GPU_BACKEND_GL1;
    } else if (std::strcmp(name, "vulkan") == 0) {
        want_backend = SL_GPU_BACKEND_SDLGPU;
        want_driver = "vulkan";
    } else if (std::strcmp(name, "direct3d12") == 0) {
        want_backend = SL_GPU_BACKEND_SDLGPU;
        want_driver = "direct3d12";
    } else if (std::strcmp(name, "metal") == 0) {
        want_backend = SL_GPU_BACKEND_SDLGPU;
        want_driver = "metal";
    }
    char prev_driver[16] = {};
    std::snprintf(prev_driver, sizeof prev_driver, "%s", render_active_driver());
    const sl_result result = render_switch_backend(want_backend, want_driver);
    if (result == SL_OK) {
        backend_last_choice_ = choice;
        const char* const now_driver = render_active_driver();
        if (now_driver && now_driver[0] && std::strcmp(prev_driver, now_driver) != 0)
            notice(false, "Graphics backend: %s", driver_display_name(now_driver));
        return;
    }
    // If no GPU renderer is active (stopped or null sink), keep the stored choice without reverting.
    if (!prev_driver[0]) {
        backend_last_choice_ = choice;
        return;
    }
    SL_WARN(log_module, "cannot switch graphics backend to %s (%s): staying on %s", name, sl_result_string(result),
            prev_driver);
    notice(true, "Could not switch to %s; staying on %s", driver_display_name(want_driver ? want_driver : name),
           driver_display_name(prev_driver));
    backend_reverting_ = true;
    (void)sl_settings_set_choice(setting, backend_last_choice_);
    settings_apply(SL_SETTING_APPLY_FRAME);
    backend_reverting_ = false;
}

bool WindowSystem::followed(Followed* out) const {
    if (following_ && out)
        *out = followed_;
    return following_;
}

void WindowSystem::set_input_hook(sl_window_input_fn fn, void* user) {
    hook_ = fn;
    hook_user_ = fn ? user : nullptr;
}

void WindowSystem::set_pointer_hook(sl_window_pointer_fn fn, void* user) {
    pointer_hook_ = fn;
    pointer_hook_user_ = fn ? user : nullptr;
}

void WindowSystem::set_wheel_hook(sl_window_wheel_fn fn, void* user) {
    wheel_hook_ = fn;
    wheel_hook_user_ = fn ? user : nullptr;
}

sl_result WindowSystem::set_relative_mouse(sl_window window, bool enabled) {
    const Window* w = windows_.get(window);
    if (!w)
        return SL_ERROR_NOT_FOUND;
    relative_mouse_ = enabled;
    update_pointer();
    return SL_OK;
}

sl_result WindowSystem::toggle_fullscreen_bound() {
    if (!windows_.get(bound_))
        return SL_ERROR_NOT_FOUND;
    return toggle_fullscreen();
}

sl_result WindowSystem::toggle_fullscreen() {
    const Window* w = windows_.get(bound_);
    platform::WindowState state{};
    const bool fullscreen =
        w && !w->is_virtual && platform::window_state(w->id, &state) && state.mode != platform::WindowMode::windowed;
    if (fullscreen)
        fullscreen_taken(from_platform(state.mode)); // say, by the window manager's own switch
    const sl_setting setting = sl_settings_find(video_key::mode);
    const sl_window_mode target = fullscreen ? SL_WINDOW_WINDOWED : last_fullscreen_;
    // A setting that already holds the target sees no change, so no watch would apply it: the window took another
    // mode behind its back, or refused this one.
    if (sl_settings_get_choice(setting) == static_cast<uint32_t>(target)) {
        apply_video_mode();
        return SL_OK;
    }
    return sl_settings_set_choice(setting, static_cast<uint32_t>(target));
}

// ---- Presentation ---------------------------------------------------------------------------------------------------

sl_result WindowSystem::set_pacing(sl_window window, sl_window_pacing pacing, sl_rate frame_limit) {
    Window* w = windows_.get(window);
    if (!w || !valid_pacing(pacing) || !valid_limit(frame_limit))
        return SL_ERROR_INVALID_ARGUMENT;
    w->pacing = pacing;
    w->frame_limit = frame_limit;
    replan(*w);
    w->pacer.restart();
    return SL_OK;
}

uint64_t WindowSystem::frame_begin(sl_window window) {
    Window* w = windows_.get(window);
    if (!w)
        return 0;
    // Settings that rebuild what frames use change between frames, all together.
    settings_apply(SL_SETTING_APPLY_FRAME);
    // The bound window's state and the remembering window's, read once.
    sl_window_info now{};
    bool placed = false;
    const bool read = (window.id == bound_.id || window.id == remember_.id) && info(window, &now, &placed) == SL_OK;
    if (read && window.id == remember_.id)
        remember_place(now, placed);
    if (window.id == bound_.id) {
        // What the GPU sink's main target follows from its next present. A window with no size, as when minimized,
        // keeps the last it had.
        if (!following_)
            followed_ = Followed{};
        if (read && now.pixel_width && now.pixel_height) {
            followed_.width = now.pixel_width;
            followed_.height = now.pixel_height;
        }
        followed_.widescreen = widescreen_;
        followed_.render_scale = render_scale_;
        followed_.ui_scale = ui_scale_;
        followed_.post = post_;
        followed_.supersampling = supersampling_;
        followed_.samples = samples_;
        followed_.specialized_shaders = specialized_shaders_;
        followed_.exact_materials = exact_materials_;
        followed_.smooth_text = smooth_text_;
        followed_.smooth_cutouts = smooth_cutouts_;
        followed_.texture_packs = texture_packs_;
        followed_.smooth_motion = smooth_motion_;
        followed_.mipmaps = mipmaps_;
        followed_.anisotropy = anisotropy_;
        followed_.lod_bias = lod_bias_;
        followed_.bloom = bloom_;
        followed_.occlusion = occlusion_;
        followed_.bounce = bounce_;
        followed_.vibrancy = vibrancy_;
        followed_.effect_scatter_bias = effect_scatter_bias_;
        followed_.effect_emission_exposure = effect_emission_exposure_;
        followed_.effect_ambient_floor = effect_ambient_floor_;
        followed_.effect_debug_view = effect_debug_view_;
        followed_.effect_no_dither = effect_no_dither_;
        followed_.lighting = lighting_;
        followed_.shadows = shadows_;
        followed_.reflections = reflections_;
        // The target is the window's frame: its limiter's or refresh's period, and with interpolation off at least
        // a tick's, as each frame then waits for one.
        followed_.dynamic_resolution_ns =
            dynamic_resolution_ ? Pacer::frame_ns(w->pacer.plan(), w->refresh,
                                                  interpolates(window) ? sl_rate{0, 0} : sl_clock_get_rate())
                                : 0;
        followed_.format = w->swapchain.attached() ? w->swapchain.format() : gpu::Format::invalid;
        following_ = true;
        if (followed_.width && followed_.height)
            set_display(followed_.width, followed_.height, followed_.widescreen);
        set_draw_distance(draw_distance_);
    }
    // Interpolation off: the frame is waited for before the limiter, so its record begins when it may be shown.
    // While the overlay is shown the window presents at its pacing, so the overlay keeps responding.
    wait_for_frame(!interpolates(window) && !overlay_visible());
    // On the runtime's clock, where alpha is computed; never 0, which names a stale window. Virtual time starts at
    // 0, so an unpaced run's first frames could otherwise read as one.
    const uint64_t present_ns = std::max<uint64_t>(runtime_frame_time(w->pacer.wait_for_present()), 1);
    ease_delay(*w, window, present_ns);
    return present_ns;
}

void WindowSystem::ease_delay(Window& w, sl_window window, uint64_t present_ns) {
    // Only for a presenter that is not the tick thread: one that ticks before it presents never finds a frame missing.
    if (!interpolates(window) || !delays(window) || !sl_runtime_is_running() || runtime_is_tick_thread()) {
        w.delay = 0.0;
        w.delay_at = 0;
        return;
    }
    // Paused, the clock's alpha holds still, and so does the delay.
    const sl_rate rate = sl_clock_get_rate();
    const uint64_t period = sl_rate_is_valid(rate) ? sl_rate_period_ns(rate) : 0;
    if (!sl_clock_is_paused() && w.delay_at != 0 && present_ns > w.delay_at && period != 0) {
        FrameSignal& f = frame_signal();
        double target;
        {
            std::lock_guard lock(f.mutex);
            target = f.delay.target();
        }
        w.delay = PresentDelay::ease(w.delay, target,
                                     static_cast<double>(present_ns - w.delay_at) / static_cast<double>(period));
    }
    w.delay_at = present_ns;
}

void WindowSystem::wait_for_frame(bool wait) {
    FrameSignal& f = frame_signal();
    // Time that stands still ends no tick, and the tick thread would wait for itself. The runtime is asked outside
    // the signal's lock, as a tick boundary takes that lock inside the runtime's.
    if (wait && sl_runtime_is_running() && !runtime_is_tick_thread()) {
        const uint64_t start = sl_time_now_ns();
        while (!sl_clock_is_paused() && sl_runtime_is_running() && sl_time_now_ns() - start < max_frame_wait_ns) {
            std::unique_lock lock(f.mutex);
            if (!f.running || f.submitted > f.resolved || f.ticks_without_frame > ticks_without_frame_)
                break;
            f.changed.wait_for(lock, frame_wait_slice);
        }
    }
    // The ticks without a frame so far are spent here, so those that ended while the window interpolated or showed
    // the overlay end no later wait.
    std::lock_guard lock(f.mutex);
    ticks_without_frame_ = f.ticks_without_frame;
}

float WindowSystem::alpha(sl_window window, uint64_t present_ns) const {
    const Window* w = windows_.get(window);
    if (!w || !interpolates(window))
        return 1.0f;
    if (w->delay <= 0.0)
        return sl_clock_alpha(present_ns);
    // Delayed, the alpha may be in the tick before the current one, whose pair the next present then blends.
    const TickClock::Shown shown = runtime_shown(present_ns, w->delay);
    render_show_tick(shown.sim_ns);
    return static_cast<float>(shown.alpha);
}

sl_result WindowSystem::present(sl_window window, float alpha) {
    Window* w = windows_.get(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    const uint64_t submit = w->pacer.clock().now();
    w->swapchain.set_follows(window.id == bound_.id && following_);
    PresentTarget& target = custom_present_ ? *custom_present_ : w->target();
    const bool ok = target.present();
    w->pacer.presented(submit, w->pacer.clock().now(), alpha, ok && target.shown(), render_gpu_frame_ns());
    return ok ? SL_OK : SL_ERROR_IO;
}

uint32_t WindowSystem::frame_records(sl_window window, sl_window_frame_record* out, uint32_t capacity) const {
    const Window* w = windows_.get(window);
    return w ? w->pacer.records(out, capacity) : 0;
}

sl_result WindowSystem::read_pixels(sl_window window, void* out, size_t capacity, uint32_t row_bytes) {
    Window* w = windows_.get(window);
    if (!w || !out)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!w->is_virtual)
        return SL_ERROR_UNSUPPORTED;
    const uint32_t tight = w->width * 4;
    if (row_bytes == 0)
        row_bytes = tight;
    if (row_bytes < tight || capacity < gpu::read_bytes(w->width, w->height, 4, row_bytes))
        return SL_ERROR_INVALID_ARGUMENT;
    if (w->swapchain.read_pixels(out, row_bytes))
        return SL_OK;
    // Nothing drawn on a device: black.
    auto* rows = static_cast<uint8_t*>(out);
    for (uint32_t y = 0; y < w->height; ++y) {
        uint8_t* row = rows + size_t{y} * row_bytes;
        std::memset(row, 0, tight);
        for (uint32_t x = 0; x < w->width; ++x)
            row[x * 4 + 3] = 0xff;
    }
    return SL_OK;
}

gpu::Device* WindowSystem::gpu_device(sl_window window) const {
    const Window* w = windows_.get(window);
    return w ? w->swapchain.device() : nullptr;
}

sl_result WindowSystem::set_gpu_device(sl_window window, gpu::Device* device) {
    Window* w = windows_.get(window);
    return w ? move_to(*w, device) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result WindowSystem::move_to(Window& w, gpu::Device* device) {
    w.swapchain.detach();
    sl_result result = SL_OK;
    if (device) {
        result = attach_swapchain(w, *device);
        if (result != SL_OK)
            SL_WARN(log_module, "window %u: no swapchain, it keeps its surface", w.id);
    }
    if (!w.swapchain.attached())
        w.surface.reset();
    else if (device == image_device_)
        w.swapchain.set_image(image_, overlay_);
    w.swap = 0; // the new target has no swap mode set
    replan(w);
    return result;
}

bool WindowSystem::recreate_platform_window(Window& w, bool opengl) {
    platform::WindowState state{};
    const bool have_state = w.id && platform::window_state(w.id, &state);
    const uint32_t display =
        have_state && state.display ? state.display : (w.display ? w.display : platform::primary_display());
    platform::WindowDesc pd{};
    pd.title = w.title.empty() ? "sonarlib" : w.title.c_str();
    pd.width = have_state && state.width ? state.width : 1280;
    pd.height = have_state && state.height ? state.height : 960;
    pd.min_width = w.min_width;
    pd.min_height = w.min_height;
    pd.mode = have_state ? state.mode : platform::WindowMode::windowed;
    pd.display = display;
    pd.high_dpi = w.high_dpi;
    pd.resizable = w.resizable;
    pd.positioned = have_state && state.placed && state.mode == platform::WindowMode::windowed && !state.maximized;
    pd.x = pd.positioned ? state.x : 0;
    pd.y = pd.positioned ? state.y : 0;
    pd.maximized = have_state && state.maximized;
    pd.opengl = opengl;

    if (w.id)
        platform::destroy_window(w.id);
    const uint32_t new_id = platform::create_window(pd);
    if (!new_id) {
        SL_ERROR(log_module, "failed to recreate window for %s backend", opengl ? "OpenGL" : "native");
        w.id = 0;
        w.surface.set_window(0);
        return false;
    }
    w.id = new_id;
    w.surface.set_window(new_id);
    w.opengl = opengl;
    w.last_driver[0] = '\0';
    if (!w.icon_pixels.empty() && w.icon_width && w.icon_height)
        (void)platform::set_window_icon(new_id, w.icon_width, w.icon_height, w.icon_pixels.data(),
                                        size_t{w.icon_width} * 4);
    if (wants_ & SL_UI_WANTS_KEYBOARD)
        platform::text_input(new_id, true);
    update_pointer();
    return true;
}

sl_result WindowSystem::attach_swapchain(Window& w, gpu::Device& device) {
    if (w.is_virtual)
        return w.swapchain.attach_offscreen(device, w.width, w.height);
    const bool want_opengl = device.caps().backend == gpu::Backend::gl;
    const bool surface_ok = platform::surface_release(w.id);
    // Prefer claiming the existing platform window in-place so live backend switches keep the main window untouched
    // (same position, size, mode, and focus, with no close/reopen flash or compositor placement shift). Only fall back
    // to recreating the platform window if the current window cannot be claimed in-place by the new backend.
    if (surface_ok && (!w.opengl || want_opengl)) {
        const sl_result res = w.swapchain.attach(device, platform::native_window(w.id));
        if (res == SL_OK) {
            std::snprintf(w.last_driver, sizeof w.last_driver, "%s", device.caps().driver);
            return SL_OK;
        }
    }
    if (!recreate_platform_window(w, want_opengl))
        return SL_ERROR_UNSUPPORTED;
    const sl_result res = w.swapchain.attach(device, platform::native_window(w.id));
    if (res == SL_OK)
        std::snprintf(w.last_driver, sizeof w.last_driver, "%s", device.caps().driver);
    return res;
}

void WindowSystem::set_gpu_image(gpu::Device* device, gpu::Texture* image, SwapchainOverlay* overlay) {
    image_device_ = image || overlay ? device : nullptr;
    image_ = image_device_ ? image : nullptr;
    overlay_ = image_device_ ? overlay : nullptr;
    windows_.for_each([&](uint32_t, Window& w) {
        if (!w.swapchain.attached())
            return;
        if (w.swapchain.device() == image_device_)
            w.swapchain.set_image(image_, overlay_);
        else
            w.swapchain.set_image(nullptr);
    });
}

bool WindowSystem::attach_gpu_device(gpu::Device* device) {
    default_gpu_ = device;
    uint32_t attempted = 0, attached = 0;
    windows_.for_each([&](uint32_t, Window& w) {
        ++attempted;
        if (w.swapchain.device() == device || move_to(w, device) == SL_OK)
            ++attached;
    });
    refresh_hdr_availability();
    apply_video_hdr();
    return attempted == 0 || attached > 0;
}

void WindowSystem::drop_gpu_device(gpu::Device* device) {
    if (!device)
        return;
    windows_.for_each([&](uint32_t, Window& w) {
        if (w.swapchain.device() == device)
            (void)move_to(w, nullptr);
    });
    if (default_gpu_ == device)
        default_gpu_ = nullptr;
    if (image_device_ == device) {
        image_device_ = nullptr;
        image_ = nullptr;
        overlay_ = nullptr;
    }
}

void WindowSystem::detach_gpu_for_switch() {
    windows_.for_each([&](uint32_t, Window& w) {
        w.swapchain.detach();
        w.swap = 0;
    });
    default_gpu_ = nullptr;
    image_device_ = nullptr;
    image_ = nullptr;
    overlay_ = nullptr;
    custom_present_ = nullptr;
}

void WindowSystem::set_custom_present_target(PresentTarget* target) {
    custom_present_ = target;
    windows_.for_each([&](uint32_t, Window& w) {
        w.swap = 0;
        replan(w);
    });
}

void* WindowSystem::primary_native_window() const {
    void* found = nullptr;
    windows_.for_each([&](uint32_t, const Window& w) {
        if (!found && !w.is_virtual && w.id)
            found = platform::native_window(w.id);
    });
    return found;
}

// ---- Native file dialogs --------------------------------------------------------------------------------------------

namespace {

struct FileDialogHub {
    std::mutex mutex;
    bool active = false;
    bool completed = false;
    uint32_t active_token = 0;
    uint32_t next_token = 1;
    sl_file_dialog_fn fn = nullptr;
    void* user = nullptr;
    sl_file_dialog_status status = SL_FILE_DIALOG_CANCELLED;
    char path[SL_FS_PATH_SIZE] = {};
    sl_file_dialog_hook_fn hook = nullptr;
    void* hook_user = nullptr;
};

FileDialogHub& dialog_hub() {
    static FileDialogHub hub;
    return hub;
}

void on_platform_file_dialog(void* user, platform::FileDialogStatus status, const char* path, const char* error) {
    const auto token = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (status == platform::FileDialogStatus::error && error && error[0])
        SL_WARN(log_module, "native file dialog failed: %s", error);
    FileDialogHub& hub = dialog_hub();
    std::lock_guard lock(hub.mutex);
    if (!hub.active || hub.active_token != token)
        return;
    switch (status) {
    case platform::FileDialogStatus::ok: hub.status = SL_FILE_DIALOG_OK; break;
    case platform::FileDialogStatus::cancelled: hub.status = SL_FILE_DIALOG_CANCELLED; break;
    case platform::FileDialogStatus::error: hub.status = SL_FILE_DIALOG_ERROR; break;
    }
    std::snprintf(hub.path, sizeof hub.path, "%s", path ? path : "");
    hub.completed = true;
}

// Resolves a `user:` or `config:` default_location to a host path so OS file pickers open in the player's actual
// directory. Falls back to the base user dir when a requested subfolder does not exist yet.
bool resolve_dialog_location(const char* raw, char (&out)[SL_FS_PATH_SIZE]) {
    if (!raw || !raw[0])
        return false;
    sl_user_dir_kind kind = SL_USER_DIR_DATA;
    const char* rest = nullptr;
    if (std::strncmp(raw, "user:", 5) == 0) {
        kind = SL_USER_DIR_DATA;
        rest = raw + 5;
    } else if (std::strncmp(raw, "config:", 7) == 0) {
        kind = SL_USER_DIR_CONFIG;
        rest = raw + 7;
    } else {
        const size_t len = std::strlen(raw);
        if (len >= SL_FS_PATH_SIZE)
            return false;
        std::memcpy(out, raw, len + 1);
        return true;
    }
    while (*rest == '/' || *rest == '\\')
        ++rest;
    char base[SL_FS_PATH_SIZE];
    if (sl_fs_user_dir(kind, base, sizeof base, nullptr) != SL_OK || !base[0])
        return false;
    size_t base_len = std::strlen(base);
    while (base_len > 1 && (base[base_len - 1] == '/' || base[base_len - 1] == '\\'))
        base[--base_len] = '\0';
    const auto write_joined = [&](const char* tail, size_t tail_len) -> bool {
        if (base_len + 1 + tail_len >= SL_FS_PATH_SIZE)
            return false;
        std::memcpy(out, base, base_len);
        out[base_len] = '/';
        if (tail_len > 0)
            std::memcpy(out + base_len + 1, tail, tail_len);
        out[base_len + 1 + tail_len] = '\0';
        return true;
    };
    const size_t rest_len = std::strlen(rest);
    if (rest_len == 0)
        return write_joined("", 0);
    if (!write_joined(rest, rest_len))
        return false;
    const bool trailing_sep = rest[rest_len - 1] == '/' || rest[rest_len - 1] == '\\';
    if (trailing_sep) {
        char probe[SL_FS_PATH_SIZE];
        std::memcpy(probe, out, base_len + 1 + rest_len + 1);
        size_t plen = base_len + 1 + rest_len;
        while (plen > 1 && (probe[plen - 1] == '/' || probe[plen - 1] == '\\'))
            probe[--plen] = '\0';
        if (fs::host_stat(probe).kind != fs::HostKind::directory)
            return write_joined("", 0);
    } else {
        char dir[SL_FS_PATH_SIZE];
        std::memcpy(dir, out, base_len + 1 + rest_len + 1);
        char* slash = std::strrchr(dir, '/');
        char* bslash = std::strrchr(dir, '\\');
        if (bslash && (!slash || bslash > slash))
            slash = bslash;
        if (slash) {
            const char* leaf = slash + 1;
            const size_t leaf_len = std::strlen(leaf);
            *slash = '\0';
            if (fs::host_stat(dir).kind != fs::HostKind::directory)
                return write_joined(leaf, leaf_len);
        }
    }
    return true;
}

} // namespace

bool file_dialog_active() {
    FileDialogHub& hub = dialog_hub();
    std::lock_guard lock(hub.mutex);
    return hub.active;
}

void cancel_file_dialog() {
    FileDialogHub& hub = dialog_hub();
    std::lock_guard lock(hub.mutex);
    hub.active = false;
    hub.completed = false;
    hub.active_token = ++hub.next_token;
    hub.fn = nullptr;
    hub.user = nullptr;
    hub.path[0] = '\0';
}

void window_cancel_file_dialog(void* user) {
    FileDialogHub& hub = dialog_hub();
    std::lock_guard lock(hub.mutex);
    if (hub.active && hub.user == user) {
        hub.active = false;
        hub.completed = false;
        hub.active_token = ++hub.next_token;
        hub.fn = nullptr;
        hub.user = nullptr;
        hub.path[0] = '\0';
    }
}

bool WindowSystem::has_file_dialog() const { return platform::file_dialog_available(); }

sl_result WindowSystem::open_file_dialog(sl_window window, const sl_file_dialog_desc& desc, sl_file_dialog_fn fn,
                                         void* user) {
    uint32_t platform_window = 0;
    if (window.id != 0) {
        const Window* w = windows_.get(window);
        if (!w)
            return SL_ERROR_INVALID_ARGUMENT;
        if (!w->is_virtual)
            platform_window = w->id;
    } else if (const Window* b = windows_.get(bound_); b && !b->is_virtual) {
        platform_window = b->id;
    } else {
        windows_.for_each([&](uint32_t, const Window& w) {
            if (!platform_window && !w.is_virtual && w.id)
                platform_window = w.id;
        });
    }
    if (!platform::file_dialog_available())
        return SL_ERROR_UNSUPPORTED;

    platform::FileDialogDesc pdesc{};
    switch (desc.kind) {
    case SL_FILE_DIALOG_OPEN_FILE: pdesc.kind = platform::FileDialogKind::open_file; break;
    case SL_FILE_DIALOG_SAVE_FILE: pdesc.kind = platform::FileDialogKind::save_file; break;
    case SL_FILE_DIALOG_OPEN_FOLDER: pdesc.kind = platform::FileDialogKind::open_folder; break;
    default: return SL_ERROR_INVALID_ARGUMENT;
    }
    pdesc.window = platform_window;
    pdesc.title = desc.title;
    pdesc.accept_label = desc.accept_label;
    char resolved_loc[SL_FS_PATH_SIZE];
    if (resolve_dialog_location(desc.default_location, resolved_loc))
        pdesc.default_location = resolved_loc;

    Vector<platform::FileDialogFilter> pfilters;
    if (desc.kind != SL_FILE_DIALOG_OPEN_FOLDER && desc.filter_count > 0) {
        if (!desc.filters)
            return SL_ERROR_INVALID_ARGUMENT;
        if (!pfilters.reserve(desc.filter_count))
            return SL_ERROR_OUT_OF_MEMORY;
        for (uint32_t i = 0; i < desc.filter_count; ++i) {
            if (!desc.filters[i].name || !desc.filters[i].name[0] || !desc.filters[i].pattern ||
                !desc.filters[i].pattern[0])
                return SL_ERROR_INVALID_ARGUMENT;
            if (!pfilters.push_back(platform::FileDialogFilter{desc.filters[i].name, desc.filters[i].pattern}))
                return SL_ERROR_OUT_OF_MEMORY;
        }
        pdesc.filters = pfilters.data();
        pdesc.filter_count = static_cast<uint32_t>(pfilters.size());
    }

    FileDialogHub& hub = dialog_hub();
    uint32_t token = 0;
    {
        std::lock_guard lock(hub.mutex);
        if (hub.active)
            return SL_ERROR_BUSY;
        token = ++hub.next_token;
        if (token == 0)
            token = ++hub.next_token;
        hub.active = true;
        hub.completed = false;
        hub.active_token = token;
        hub.fn = fn;
        hub.user = user;
        hub.path[0] = '\0';
    }

    const sl_result r = platform::show_file_dialog(pdesc, on_platform_file_dialog,
                                                   reinterpret_cast<void*>(static_cast<uintptr_t>(token)));
    if (r != SL_OK) {
        std::lock_guard lock(hub.mutex);
        if (hub.active_token == token) {
            hub.active = false;
            hub.completed = false;
            hub.fn = nullptr;
            hub.user = nullptr;
        }
    }
    return r;
}

int window_has_file_dialog() {
    {
        FileDialogHub& hub = dialog_hub();
        std::lock_guard lock(hub.mutex);
        if (hub.hook)
            return 1;
    }
    WindowSystem* ws = window_system();
    return ws && ws->has_file_dialog() ? 1 : 0;
}

sl_result window_open_file_dialog(sl_window window, const sl_file_dialog_desc& desc, sl_file_dialog_fn fn, void* user) {
    if (!fn)
        return SL_ERROR_INVALID_ARGUMENT;
    if (desc.kind != SL_FILE_DIALOG_OPEN_FILE && desc.kind != SL_FILE_DIALOG_SAVE_FILE &&
        desc.kind != SL_FILE_DIALOG_OPEN_FOLDER)
        return SL_ERROR_INVALID_ARGUMENT;
    if (desc.filter_count > 0 && !desc.filters)
        return SL_ERROR_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < desc.filter_count; ++i)
        if (!desc.filters[i].name || !desc.filters[i].name[0] || !desc.filters[i].pattern ||
            !desc.filters[i].pattern[0])
            return SL_ERROR_INVALID_ARGUMENT;

    sl_file_dialog_hook_fn hook = nullptr;
    void* hook_user = nullptr;
    uint32_t token = 0;
    {
        FileDialogHub& hub = dialog_hub();
        std::lock_guard lock(hub.mutex);
        hook = hub.hook;
        hook_user = hub.hook_user;
        if (hook) {
            if (hub.active)
                return SL_ERROR_BUSY;
            token = ++hub.next_token;
            if (token == 0)
                token = ++hub.next_token;
            hub.active = true;
            hub.completed = false;
            hub.active_token = token;
            hub.fn = fn;
            hub.user = user;
            hub.path[0] = '\0';
        }
    }
    if (hook) {
        sl_file_dialog_desc forwarded = desc;
        char resolved_loc[SL_FS_PATH_SIZE];
        if (resolve_dialog_location(desc.default_location, resolved_loc))
            forwarded.default_location = resolved_loc;
        const sl_result r = hook(hook_user, &forwarded);
        if (r != SL_OK) {
            FileDialogHub& hub = dialog_hub();
            std::lock_guard lock(hub.mutex);
            if (hub.active_token == token) {
                hub.active = false;
                hub.completed = false;
                hub.fn = nullptr;
                hub.user = nullptr;
            }
        }
        return r;
    }

    WindowSystem* ws = window_system();
    if (!ws)
        return SL_ERROR_NOT_INITIALIZED;
    return ws->open_file_dialog(window, desc, fn, user);
}

void window_dispatch_file_dialogs() {
    sl_file_dialog_fn fn = nullptr;
    void* user = nullptr;
    sl_file_dialog_status status = SL_FILE_DIALOG_CANCELLED;
    char path[SL_FS_PATH_SIZE] = {};
    {
        FileDialogHub& hub = dialog_hub();
        std::lock_guard lock(hub.mutex);
        if (!hub.active || !hub.completed)
            return;
        fn = hub.fn;
        user = hub.user;
        status = hub.status;
        std::memcpy(path, hub.path, sizeof path);
        hub.active = false;
        hub.completed = false;
        hub.fn = nullptr;
        hub.user = nullptr;
        hub.path[0] = '\0';
    }
    if (fn)
        fn(user, status, path);
}

} // namespace sonar

extern "C" {

void sl_window_set_file_dialog_hook(sl_file_dialog_hook_fn fn, void* user) {
    sonar::FileDialogHub& hub = sonar::dialog_hub();
    std::lock_guard lock(hub.mutex);
    hub.hook = fn;
    hub.hook_user = user;
    hub.active = false;
    hub.completed = false;
    hub.active_token = ++hub.next_token;
    hub.fn = nullptr;
    hub.user = nullptr;
    hub.path[0] = '\0';
}

void sl_window_complete_file_dialog(sl_file_dialog_status status, const char* path) {
    sonar::FileDialogHub& hub = sonar::dialog_hub();
    std::lock_guard lock(hub.mutex);
    if (!hub.active)
        return;
    hub.status = status;
    std::snprintf(hub.path, sizeof hub.path, "%s", path ? path : "");
    hub.completed = true;
}

} // extern "C"
