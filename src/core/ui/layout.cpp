// SPDX-License-Identifier: GPL-3.0-or-later
// sonarlib's settings pages and the pages' looks (ui/layout.hpp). The icons are Lucide's, by their code points in its
// icon font (tools/fonts/lucide_subset.py lists the ones kept).
#include "ui/layout.hpp"

#include <cmath>
#include <cstring>

namespace sonar::ui {
namespace {

// ---- Picture ----
constexpr const char* quality[] = {"sonar.video.backend", "sonar.video.preset", "sonar.video.render_scale",
                                   "sonar.video.dynamic_resolution", "sonar.video.supersampling"};
constexpr const char* edges[] = {"sonar.video.msaa",    "sonar.video.antialiasing", "sonar.video.smooth_cutouts",
                                 "sonar.video.upscale", "sonar.video.sharpen",      "sonar.video.sharpness"};
constexpr const char* lighting[] = {"sonar.video.pixel_lighting", "sonar.video.made_normals",
                                    "sonar.video.added_lights",   "sonar.video.improved_effects",
                                    "sonar.video.bloom",          "sonar.video.bounce_lighting",
                                    "sonar.video.vibrancy"};
constexpr const char* shadows_reflections[] = {"sonar.video.shadows", "sonar.video.reflections",
                                               "sonar.video.ambient_occlusion"};
constexpr const char* textures_distance[] = {"sonar.video.draw_distance", "sonar.video.texture_packs",
                                             "sonar.video.mipmaps",       "sonar.video.anisotropy",
                                             "sonar.video.lod_bias",      "sonar.video.smooth_text"};
constexpr const char* compatibility[] = {"sonar.video.specialized_shaders", "sonar.video.exact_materials"};

// ---- Display ----
constexpr const char* window[] = {"sonar.video.mode",
                                  "sonar.video.widescreen",
                                  "sonar.video.hdr",
                                  "sonar.video.hdr_paper_white",
                                  "sonar.video.hdr_peak_brightness",
                                  "sonar.video.hdr_contrast",
                                  "sonar.video.hdr_vibrancy",
                                  "sonar.video.ui_scale"};
constexpr const char* timing[] = {"sonar.video.pacing", "sonar.video.frame_limit", "sonar.video.interpolation",
                                  "sonar.video.smooth_motion", "sonar.video.present_delay"};
constexpr const char* overlay[] = {"sonar.ui.opacity", "sonar.ui.hud", "sonar.ui.toasts", "sonar.ui.effects"};

// ---- Audio and input ----
constexpr const char* sound[] = {"sonar.audio.volume"};
constexpr const char* controllers[] = {"sonar.input.seats", "sonar.input.rumble"};

// ---- Console ----
constexpr const char* system_menu[] = {"sonar.system.language", "sonar.system.sound_mode",
                                       "sonar.system.progressive_scan", "sonar.system.component_cable",
                                       "sonar.system.clock_offset"};

template <size_t N>
constexpr LayoutSection section(const char* title, const char* const (&keys)[N]) {
    return LayoutSection{title, keys, static_cast<uint32_t>(N)};
}

constexpr LayoutSection picture[] = {
    section("Quality & resolution", quality),          section("Anti-aliasing & scaling", edges),
    section("Lighting & atmosphere", lighting),        section("Shadows & reflections", shadows_reflections),
    section("Textures & distance", textures_distance), section("Compatibility", compatibility),
};
constexpr LayoutSection display[] = {section("Window", window), section("Timing", timing), section("Overlay", overlay)};
constexpr LayoutSection audio_input[] = {section("Sound", sound), section("Controllers", controllers)};
constexpr LayoutSection console[] = {section("System menu", system_menu)};

template <size_t N>
constexpr LayoutPage page(const char* title, const char* lede, const char* icon, const LayoutSection (&sections)[N]) {
    return LayoutPage{title, lede, icon, sections, static_cast<uint32_t>(N)};
}

constexpr LayoutPage pages[] = {
    page("Picture", "Presets, resolution, lighting, shadows, reflections and textures.", "&#xE0F6;", picture), // image
    page("Display", "The window and the frames' timing.", "&#xE11D;", display),                  // monitor
    page("Audio and input", "Sound and controllers.", "&#xE1AB;", audio_input),                  // volume-2
    page("Console", "The console's own settings, as the game reads them.", "&#xE0DF;", console), // gamepad-2
};

} // namespace

const PageLook look_players{"&#xE0DF;",
                            "Controllers, keyboard, player slots, button remapping and presets."};         // gamepad-2
const PageLook look_texture_packs{"&#xE0F6;", "Load, toggle and stack custom texture packs dynamically."}; // image
const PageLook look_mods{"&#xE529;", "Manage data and texture mods and control load order."};              // layers
const PageLook look_other{"&#xE29A;", "Every other setting sonarlib has."};                // sliders-horizontal
const PageLook look_port{"&#xE529;", "'s own settings."};                                  // layers
const PageLook look_saves{"&#xE14D;", "Manage saves, export and import."};                 // save
const PageLook look_stats{"&#xE038;", "Frames, the renderer, snaps and heaps."};           // activity
const PageLook look_classes{"&#xE4B3;", "What each of the frame's draws was classed as."}; // shapes

const LayoutPage* layout_pages() { return pages; }
uint32_t layout_page_count() { return static_cast<uint32_t>(sizeof pages / sizeof pages[0]); }

bool layout_has_key(const char* key) {
    for (const LayoutPage& p : pages)
        for (uint32_t s = 0; s < p.section_count; ++s)
            for (uint32_t k = 0; k < p.sections[s].key_count; ++k)
                if (std::strcmp(p.sections[s].keys[k], key) == 0)
                    return true;
    return false;
}

float dp_ratio(float height, float framebuffer_scale) {
    const float scale = framebuffer_scale > 0 ? framebuffer_scale : 1.0f;
    const float quarters = std::round(height / 1080.0f * 4.0f) / 4.0f;
    return scale * (quarters > 0.75f ? quarters : 0.75f);
}

} // namespace sonar::ui
