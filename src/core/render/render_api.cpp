// SPDX-License-Identifier: GPL-3.0-or-later
// The C API of render.h over the library's one Renderer.
//
// Every call holds the instance for its length: it counts itself in `users` before it loads the pointer, and a
// shutdown clears the pointer before it waits for `users` to reach zero, so a call on another thread either sees
// no instance or finishes with it before it is freed. A thread's hold (sl_render_hold_begin) counts itself once for
// every call the thread makes until it ends, and those calls count nothing of their own.
#include "render/capture.hpp"
#include "render/render.hpp"
#include "runtime/window.hpp"

#include <sonar/alloc.h>
#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/base/memory.hpp>
#include <sonar/base/sized.h>
#include <sonar/dev/render_capture.h>
#include <sonar/settings.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>

namespace sonar {
namespace {

using render::RaysMissing;
using render::Renderer;

struct State {
    std::mutex lifetime; // init and shutdown, one at a time
    std::atomic<Renderer*> instance{nullptr};
    std::atomic<uint32_t> users{0};
};

State& state() {
    static State instance;
    return instance;
}

// A host scope (alloc.h) for one call: a sink may reach platform code, such as the GPU driver's shader compiler,
// whose C++ allocations never belong to a game's heap.
struct HostScope {
    HostScope() { sl_mem_host_scope_begin(); }
    ~HostScope() { sl_mem_host_scope_end(); }
    HostScope(const HostScope&) = delete;
    HostScope& operator=(const HostScope&) = delete;
};

// The calling thread's hold: how deep it is nested, and the instance it holds, counted in `users` while not null.
thread_local uint32_t hold_depth = 0;
thread_local Renderer* held = nullptr;

// The instance for one call, or null before init and after shutdown, inside a host scope; in a hold, the hold's.
class Use {
  public:
    Use() {
        if (hold_depth != 0) {
            renderer_ = held;
            return;
        }
        counted_ = true;
        state().users.fetch_add(1);
        renderer_ = state().instance.load();
    }
    ~Use() {
        if (counted_)
            state().users.fetch_sub(1);
    }
    Use(const Use&) = delete;
    Use& operator=(const Use&) = delete;

    explicit operator bool() const { return renderer_ != nullptr; }
    Renderer* operator->() const { return renderer_; }

  private:
    HostScope scope_;
    Renderer* renderer_ = nullptr;
    bool counted_ = false;
};

// Same hold without a host scope, for pure frame-recording calls that never invoke platform or GPU driver code.
class LightUse {
  public:
    LightUse() {
        if (hold_depth != 0) {
            renderer_ = held;
            return;
        }
        counted_ = true;
        state().users.fetch_add(1);
        renderer_ = state().instance.load();
    }
    ~LightUse() {
        if (counted_)
            state().users.fetch_sub(1);
    }
    LightUse(const LightUse&) = delete;
    LightUse& operator=(const LightUse&) = delete;

    explicit operator bool() const { return renderer_ != nullptr; }
    Renderer* operator->() const { return renderer_; }

  private:
    Renderer* renderer_ = nullptr;
    bool counted_ = false;
};

// sonar.video.hidden_classes (render.h, sl_render_set_hidden_classes), looked up by key at each use: sl_shutdown
// forgets settings.
constexpr const char* hidden_classes_key = "sonar.video.hidden_classes";

void apply_hidden_classes(sl_setting setting) {
    char names[256];
    size_t length = 0;
    if (sl_settings_get_string(setting, names, sizeof names, &length) != SL_OK) {
        SL_WARN("render", "%s is longer than %zu characters, so it is ignored", hidden_classes_key, sizeof names - 1);
        return;
    }
    render::classes_set_hidden(render::classes_parse_hidden(std::string_view(names, length)));
}

void hidden_classes_watch(void*, sl_setting setting) {
    if (setting.id == sl_settings_find(hidden_classes_key).id)
        apply_hidden_classes(setting);
}

// Registers the setting once and installs its watch; applies it now only when it names classes, so a mask
// sl_render_set_hidden_classes set before stays. A failure is logged and leaves the renderer as it is. Main thread.
void bind_hidden_classes() {
    if (!sl_settings_find(hidden_classes_key).id) {
        sl_setting_desc desc{};
        desc.key = hidden_classes_key;
        desc.type = SL_SETTING_STRING;
        desc.apply = SL_SETTING_APPLY_NOW;
        desc.flags = SL_SETTING_HIDDEN | SL_SETTING_TRANSIENT;
        desc.label = "Hidden classes";
        desc.help = "Classes of draws not drawn, by name: hud,blob_shadow";
        sl_setting setting;
        if (const sl_result result = sl_settings_register(&desc, &setting); result != SL_OK) {
            SL_WARN("render", "%s cannot be registered (%d)", hidden_classes_key, static_cast<int>(result));
            return;
        }
    }
    // Taken out and put back, the watch is installed once across inits.
    (void)sl_settings_remove_watch(hidden_classes_watch, nullptr);
    if (sl_settings_add_watch(hidden_classes_watch, nullptr) != SL_OK)
        SL_WARN("render", "%s's watch cannot be installed, so changes to it are not applied", hidden_classes_key);
    const sl_setting setting = sl_settings_find(hidden_classes_key);
    char first = '\0';
    size_t length = 0;
    (void)sl_settings_get_string(setting, &first, 1, &length);
    if (length != 0)
        apply_hidden_classes(setting);
}

// The video settings each feature gates, and what their rows say while the sink lacks it.
struct FeatureSetting {
    const char* key;
    uint32_t feature;
    const char* note;
};
constexpr const char* native_note = "Needs native shaders, which this GPU backend or device cannot run";
constexpr FeatureSetting feature_settings[] = {
    {"sonar.video.specialized_shaders", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.exact_materials", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.smooth_text", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.smooth_cutouts", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.pixel_lighting", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.made_normals", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.added_lights", SL_RENDER_FEATURE_ADDED_LIGHTS, native_note},
    {"sonar.video.shadows", SL_RENDER_FEATURE_SHADOWS, "Needs native shaders and shadow maps on this GPU"},
    {"sonar.video.reflections", SL_RENDER_FEATURE_NATIVE_MATERIALS, native_note},
    {"sonar.video.msaa", SL_RENDER_FEATURE_MSAA, "This GPU draws one sample a pixel"},
    {"sonar.video.antialiasing", SL_RENDER_FEATURE_POST, "This GPU backend cannot run the post chain"},
    {"sonar.video.upscale", SL_RENDER_FEATURE_POST, "This GPU backend cannot run the post chain"},
    {"sonar.video.sharpen", SL_RENDER_FEATURE_POST, "This GPU backend cannot run the post chain"},
    {"sonar.video.sharpness", SL_RENDER_FEATURE_POST, "This GPU backend cannot run the post chain"},
    {"sonar.video.bloom", SL_RENDER_FEATURE_BLOOM, "This GPU backend cannot draw the effects"},
    {"sonar.video.ambient_occlusion", SL_RENDER_FEATURE_AMBIENT_OCCLUSION,
     "This GPU backend cannot draw the effects or read the depth they need"},
    {"sonar.video.bounce_lighting", SL_RENDER_FEATURE_AMBIENT_OCCLUSION,
     "This GPU backend cannot draw the effects or read the depth they need"},
    {"sonar.video.vibrancy", SL_RENDER_FEATURE_BLOOM, "This GPU backend cannot draw the effects"},
    {"sonar.video.dynamic_resolution", SL_RENDER_FEATURE_DYNAMIC_RESOLUTION,
     "This GPU backend cannot time its frames beside its submits"},
};

// sonar.video.shadows's and sonar.video.reflections's rays, traced only where the sink can make the scene of rays:
// without it, the choice says why and what is drawn instead, the medium maps (GpuSink::use_shadows) or the screen's
// reflections.
void mark_rays_choice(const char* key, const char* instead, uint32_t features, RaysMissing missing) {
    const sl_setting setting = sl_settings_find(key);
    sl_setting_info info{};
    if (!setting.id || sl_settings_get_info(setting, &info) != SL_OK || info.type != SL_SETTING_CHOICE)
        return;
    char note[160];
    const char* who = missing == RaysMissing::backend   ? "This graphics backend"
                      : missing == RaysMissing::unbuilt ? "This build"
                                                        : "This GPU";
    std::snprintf(note, sizeof note, "%s has no ray queries: %s instead", who, instead);
    for (uint32_t i = 0; i < info.choice_count; ++i)
        if (const char* name = sl_settings_get_choice_name(setting, i); name && std::strcmp(name, "rays") == 0)
            (void)sl_settings_set_choice_available(setting, i, (features & SL_RENDER_FEATURE_RAYS) != 0, note);
}

void mark_enhanced_preset(uint32_t features) {
    const sl_setting setting = sl_settings_find("sonar.video.preset");
    sl_setting_info info{};
    if (!setting.id || sl_settings_get_info(setting, &info) != SL_OK || info.type != SL_SETTING_CHOICE)
        return;
    constexpr uint32_t enhanced_mask = SL_RENDER_FEATURE_NATIVE_MATERIALS | SL_RENDER_FEATURE_POST |
                                       SL_RENDER_FEATURE_BLOOM | SL_RENDER_FEATURE_AMBIENT_OCCLUSION |
                                       SL_RENDER_FEATURE_SHADOWS;
    const bool has_enhanced = (features & enhanced_mask) != 0;
    for (uint32_t i = 0; i < info.choice_count; ++i)
        if (const char* name = sl_settings_get_choice_name(setting, i); name && std::strcmp(name, "enhanced") == 0)
            (void)sl_settings_set_choice_available(
                setting, i, has_enhanced, "This graphics backend does not support enhanced rendering features");
}

} // namespace

void render_mark_video_settings() {
    uint32_t features = ~0u;
    RaysMissing missing = RaysMissing::unbuilt;
    if (Use r; r && r->on_gpu()) {
        features = r->features();
        missing = r->rays_missing();
    }
    for (const FeatureSetting& f : feature_settings)
        if (const sl_setting setting = sl_settings_find(f.key); setting.id)
            (void)sl_settings_set_available(setting, (features & f.feature) != 0, f.note);
    // Improved effects stays parked as experimental WIP regardless of GPU features.
    if (const sl_setting setting = sl_settings_find("sonar.video.improved_effects"); setting.id)
        (void)sl_settings_set_available(
            setting, 0, "Experimental WIP: temporarily disabled while visual and menu conflicts are reworked");
    mark_rays_choice("sonar.video.shadows", "medium shadow maps are drawn", features, missing);
    mark_rays_choice("sonar.video.reflections", "the screen is reflected", features, missing);
    mark_rays_choice("sonar.video.preset", "medium shadow maps and screen reflections are drawn", features, missing);
    mark_enhanced_preset(features);
}

void render_shutdown() {
    const HostScope scope;
    State& s = state();
    std::lock_guard lock(s.lifetime);
    Renderer* renderer = s.instance.exchange(nullptr);
    if (!renderer)
        return;
    window_frames_stop();
    // A shutdown inside the calling thread's own hold lets the hold go, so its later calls find no renderer.
    if (held) {
        held = nullptr;
        s.users.fetch_sub(1);
    }
    while (s.users.load() != 0)
        std::this_thread::yield();
    mem_delete(renderer);
    render_mark_video_settings();
}

void render_tick_boundary(uint64_t sim_ns, bool latch) {
    if (Use r; r)
        r->tick(sim_ns, latch);
}

void render_show_tick(uint64_t sim_ns) {
    if (Use r; r)
        r->show_tick(sim_ns);
}

bool render_presented(render::Presented& out) {
    Use r;
    return r && r->presented(out);
}

sl_result render_switch_backend(sl_gpu_backend backend, const char* driver) {
    Use r;
    return r ? r->switch_backend(backend, driver) : SL_ERROR_NOT_INITIALIZED;
}

const char* render_active_driver() {
    Use r;
    return r ? r->active_driver() : "";
}

sl_gpu_backend render_active_backend() {
    Use r;
    return r ? r->active_backend() : SL_GPU_BACKEND_AUTO;
}

bool render_can_fallback_to_gl() {
    Use r;
    return r && r->can_fallback_to_gl();
}

namespace {
std::atomic<bool> g_gpu_time_wanted{false};
std::atomic<uint64_t> g_gpu_frame_ns{0};
} // namespace

void render_want_gpu_time(bool want) { g_gpu_time_wanted.store(want, std::memory_order_relaxed); }
bool render_gpu_time_wanted() { return g_gpu_time_wanted.load(std::memory_order_relaxed); }
uint64_t render_gpu_frame_ns() { return g_gpu_frame_ns.load(std::memory_order_relaxed); }
void render_set_gpu_frame_ns(uint64_t ns) { g_gpu_frame_ns.store(ns, std::memory_order_relaxed); }

void render_hold_whole_scale(bool hold) {
    if (Use r; r)
        r->hold_whole_scale(hold);
}

void render_hold_exact_materials(bool hold) {
    if (Use r; r)
        r->hold_exact_materials(hold);
}

void render_hold_lighting_off(bool hold) {
    if (Use r; r)
        r->hold_lighting_off(hold);
}

void render_hold_texture_packs_off(bool hold) {
    if (Use r; r)
        r->hold_texture_packs_off(hold);
}

void render_hold_texture_detail_off(bool hold) {
    if (Use r; r)
        r->hold_texture_detail_off(hold);
}

void render_take_display_texture_detail() {
    if (Use r; r)
        r->take_display_texture_detail();
}

void render_hold_effects_off(bool hold) {
    if (Use r; r)
        r->hold_effects_off(hold);
}

void render_take_display_effects() {
    if (Use r; r)
        r->take_display_effects();
}

void render_follow_display() {
    if (Use r; r)
        r->follow_display();
}

void render_settle_texture_packs() {
    if (Use r; r)
        r->settle_texture_packs();
}

} // namespace sonar

using namespace sonar;

extern "C" {

sl_result sl_render_init(const sl_render_desc* desc) {
    if (!sl_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    // The desc whole, its post chain too, which the renderer reads during init alone.
    sl_render_desc scratch;
    if (desc && !(desc = SL_SIZED_READ_GROWN(sl_render_desc, max_morph_weights, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_render_desc resolved = desc ? *desc : sl_render_desc{};
    sl_post_desc post_scratch;
    if (resolved.post && !(resolved.post = SL_SIZED_READ(sl_post_desc, resolved.post, &post_scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    const HostScope scope;
    State& s = state();
    std::lock_guard lock(s.lifetime);
    if (s.instance.load())
        return SL_ERROR_ALREADY_INITIALIZED;
    Renderer* renderer = mem_new<Renderer>();
    if (!renderer)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result result = renderer->init(resolved);
    if (result != SL_OK) {
        mem_delete(renderer);
        return result;
    }
    window_frames_start();
    s.instance.store(renderer);
    bind_hidden_classes();
    render_mark_video_settings();
    return SL_OK;
}

void sl_render_shutdown(void) { render_shutdown(); }

int sl_render_is_initialized(void) { return state().instance.load() ? 1 : 0; }

void sl_render_hold_begin(void) {
    if (hold_depth++ != 0)
        return;
    State& s = state();
    s.users.fetch_add(1);
    held = s.instance.load();
    if (!held)
        s.users.fetch_sub(1); // before an init or after a shutdown, a hold holds nothing a shutdown waits for
}

void sl_render_hold_end(void) {
    if (hold_depth == 0 || --hold_depth != 0)
        return;
    if (held) {
        held = nullptr;
        state().users.fetch_sub(1);
    }
}

sl_mesh sl_mesh_create(const sl_mesh_desc* desc) {
    Use r;
    sl_mesh_desc scratch;
    return r && desc && (desc = SL_SIZED_READ_GROWN(sl_mesh_desc, morph_positions, desc, &scratch))
               ? r->mesh_create(*desc)
               : sl_mesh{0};
}

void sl_mesh_release(sl_mesh mesh) {
    if (Use r; r)
        r->mesh_release(mesh);
}

sl_material sl_material_create(const sl_material_desc* desc) {
    Use r;
    sl_material_desc scratch;
    return r && desc && (desc = SL_SIZED_READ(sl_material_desc, desc, &scratch)) ? r->material_create(*desc)
                                                                                 : sl_material{0};
}

void sl_material_release(sl_material material) {
    if (Use r; r)
        r->material_release(material);
}

sl_texture sl_texture_create(const sl_texture_desc* desc) {
    Use r;
    sl_texture_desc scratch;
    return r && desc && (desc = SL_SIZED_READ(sl_texture_desc, desc, &scratch)) ? r->texture_create(*desc)
                                                                                : sl_texture{0};
}

sl_result sl_texture_update(sl_texture texture, const void* data) {
    Use r;
    return r ? r->texture_update(texture, data) : SL_ERROR_NOT_INITIALIZED;
}

void sl_texture_release(sl_texture texture) {
    if (Use r; r)
        r->texture_release(texture);
}

sl_model sl_model_create(const sl_model_desc* desc) {
    Use r;
    sl_model_desc scratch;
    return r && desc && (desc = SL_SIZED_READ(sl_model_desc, desc, &scratch)) ? r->model_create(*desc) : sl_model{0};
}

void sl_model_release(sl_model model) {
    if (Use r; r)
        r->model_release(model);
}

sl_frame* sl_frame_begin(void) {
    Use r;
    return r ? r->frame_begin() : nullptr;
}

sl_view sl_frame_view(sl_frame* frame, const sl_view_desc* desc) {
    LightUse r;
    sl_view_desc scratch;
    return r && desc && (desc = SL_SIZED_READ_GROWN(sl_view_desc, ui_scale, desc, &scratch))
               ? r->frame_view(frame, *desc)
               : sl_view{0};
}

sl_xform sl_xform_set(sl_frame* frame, uint64_t id, const sl_mat34* world, uint32_t flags) {
    LightUse r;
    return r && world ? r->xform_set(frame, id, *world, flags) : sl_xform{0};
}

sl_xform sl_xform_set_joint(sl_frame* frame, uint64_t id, const sl_mat34* world, sl_xform root, uint32_t flags) {
    LightUse r;
    return r && world ? r->xform_set(frame, id, *world, flags, root) : sl_xform{0};
}

sl_result sl_xform_set_normal(sl_frame* frame, sl_xform xform, const sl_mat34* normal) {
    LightUse r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    return normal ? r->xform_set_normal(frame, xform, *normal) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_xform_set_phase(sl_frame* frame, sl_xform xform, float phase, float period) {
    LightUse r;
    return r ? r->xform_set_phase(frame, xform, phase, period) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_frame_draw(sl_frame* frame, sl_view view, const sl_draw_desc* desc) {
    LightUse r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_draw_desc scratch;
    return desc && (desc = SL_SIZED_READ_GROWN(sl_draw_desc, morph_weights, desc, &scratch))
               ? r->draw(frame, view, *desc)
               : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_frame_instance(sl_frame* frame, sl_view view, const sl_instance_desc* desc) {
    LightUse r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_instance_desc scratch;
    return desc && (desc = SL_SIZED_READ_GROWN(sl_instance_desc, cls, desc, &scratch)) ? r->instance(frame, view, *desc)
                                                                                       : SL_ERROR_INVALID_ARGUMENT;
}

sl_mesh sl_frame_mesh(sl_frame* frame, uint64_t id, const sl_mesh_desc* desc) {
    LightUse r;
    sl_mesh_desc scratch;
    return r && desc && (desc = SL_SIZED_READ_GROWN(sl_mesh_desc, morph_positions, desc, &scratch))
               ? r->frame_mesh(frame, id, *desc)
               : sl_mesh{0};
}

sl_mesh sl_frame_particles(sl_frame* frame, uint64_t id, const sl_particle* particles, uint32_t count) {
    LightUse r;
    return r ? r->frame_particles(frame, id, particles, count) : sl_mesh{0};
}

sl_result sl_frame_copy(sl_frame* frame, const sl_copy_desc* desc) {
    LightUse r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_copy_desc scratch;
    return desc && (desc = SL_SIZED_READ(sl_copy_desc, desc, &scratch)) ? r->copy(frame, *desc)
                                                                        : SL_ERROR_INVALID_ARGUMENT;
}

sl_light sl_frame_light(sl_frame* frame, const sl_light_desc* desc) {
    LightUse r;
    sl_light_desc scratch;
    return r && desc && (desc = SL_SIZED_READ(sl_light_desc, desc, &scratch)) ? r->frame_light(frame, *desc)
                                                                              : sl_light{0};
}

sl_result sl_frame_scene_light(sl_frame* frame, sl_view view, const sl_scene_light_desc* desc) {
    LightUse r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_scene_light_desc scratch;
    return desc && (desc = SL_SIZED_READ(sl_scene_light_desc, desc, &scratch))
               ? r->frame_scene_light(frame, view, *desc)
               : SL_ERROR_INVALID_ARGUMENT;
}

void sl_owner_begin(sl_frame* frame, uint64_t owner) {
    if (LightUse r; r)
        r->owner_begin(frame, owner);
}

void sl_owner_end(sl_frame* frame) {
    if (LightUse r; r)
        r->owner_end(frame);
}

sl_result sl_xform_snap(sl_frame* frame, uint64_t id) {
    LightUse r;
    return r ? r->xform_snap(frame, id) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_owner_snap(sl_frame* frame, uint64_t owner) {
    LightUse r;
    return r ? r->owner_snap(frame, owner) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_view_snap(sl_frame* frame, sl_view view) {
    LightUse r;
    return r ? r->camera_cut(frame, view) : SL_ERROR_NOT_INITIALIZED;
}

void sl_frame_snap_all(sl_frame* frame) {
    if (LightUse r; r)
        r->snap_all(frame);
}

sl_result sl_owner_forget(uint64_t owner) {
    LightUse r;
    return r ? r->forget(owner) : SL_ERROR_NOT_INITIALIZED;
}

void sl_owner_begin_keyed(sl_frame* frame, uint64_t owner) {
    if (LightUse r; r)
        r->owner_begin(frame, owner, true);
}

uint64_t sl_owner_id(sl_frame* frame, uint64_t key) {
    LightUse r;
    return r ? r->owner_id(frame, key) : 0;
}

sl_result sl_owner_retire(uint64_t owner) {
    LightUse r;
    return r ? r->owner_retire(owner) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_frame_submit(sl_frame* frame) {
    Use r;
    return r ? r->submit(frame) : SL_ERROR_NOT_INITIALIZED;
}

void sl_frame_label(sl_frame* frame, uint64_t label) {
    if (Use r; r)
        r->label(frame, label);
}

sl_result sl_render_present_resolved(float alpha, sl_resolved_frame* out) {
    Use r;
    return r ? r->present(alpha, out) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_present(float alpha) { return sl_render_present_resolved(alpha, nullptr); }

uint64_t sl_render_frame_hash(void) {
    Use r;
    return r ? r->frame_hash() : 0;
}

sl_result sl_render_read_pixels(void* out, size_t capacity, uint32_t row_bytes) {
    Use r;
    return r ? r->read_pixels(out, capacity, row_bytes) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_read_motion(void* out, size_t capacity, uint32_t row_bytes) {
    Use r;
    return r ? r->read_motion(out, capacity, row_bytes) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_wait_gpu(uint64_t* gpu_ns) {
    Use r;
    if (!r) {
        if (gpu_ns)
            *gpu_ns = 0;
        return SL_ERROR_NOT_INITIALIZED;
    }
    return r->wait_gpu(gpu_ns);
}

sl_result sl_render_set_scale(uint32_t scale) {
    Use r;
    return r ? r->set_scale(scale) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_draw_scale(uint32_t sixteenths) {
    Use r;
    return r ? r->set_draw_scale(sixteenths) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_dynamic_resolution(uint64_t target_ns) {
    Use r;
    return r ? r->set_dynamic_resolution(target_ns) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_aspect(uint32_t width, uint32_t height) {
    Use r;
    return r ? r->set_aspect(width, height) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_ui_scale(uint32_t percent) {
    Use r;
    return r ? r->set_ui_scale(percent) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_post(const sl_post_desc* post) {
    Use r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_post_desc scratch;
    if (post && !(post = SL_SIZED_READ(sl_post_desc, post, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return r->set_post(post);
}

sl_result sl_render_get_target_size(uint32_t* width, uint32_t* height) {
    Use r;
    return r ? r->target_size(width, height) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_get_target_layout(sl_target_layout* out) {
    Use r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    if (!out || !SL_SIZED_CHECK(sl_target_layout, out))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_target_layout layout{};
    const sl_result result = r->target_layout(&layout);
    if (result == SL_OK)
        SL_SIZED_WRITE(sl_target_layout, out, layout);
    return result;
}

uint32_t sl_render_get_features(void) {
    Use r;
    return r ? r->features() : 0u;
}

void sl_render_get_texture_caps(sl_render_texture_caps* out) {
    if (!out)
        return;
    Use r;
    if (r) {
        *out = r->texture_caps();
        return;
    }
    *out = {0u, 1800u, 0u, 1u, 1u, 0u};
}

float sl_render_get_widening(void) {
    Use r;
    return r ? r->widening() : 1.0f;
}

float sl_render_get_draw_distance(void) { return sonar::window_draw_distance(); }

float sl_render_get_reach(float radius) {
    Use r;
    return r ? r->reach(radius) : 0.0f;
}

float sl_render_get_shadow_throw(float way[3]) {
    float own[3] = {};
    Use r;
    const float share = r ? r->shadow_throw(own) : 0.0f;
    if (way)
        std::memcpy(way, own, sizeof own);
    return share;
}

void sl_frame_unseen(sl_frame* frame, int unseen) {
    if (Use r; r)
        r->unseen(frame, unseen != 0);
}

uint32_t sl_frame_unseen_light(sl_frame* frame, int light_only) {
    Use r;
    return r ? r->unseen_light(frame, light_only != 0) : 0;
}

int sl_view_spans_width(const sl_view_desc* view, uint32_t width) {
    sl_view_desc scratch;
    if (!view || !width || !(view = SL_SIZED_READ_GROWN(sl_view_desc, ui_scale, view, &scratch)))
        return 0;
    // The view's columns, as the sinks read them: a viewport of no width or no height is the whole target, and a
    // scissor of no width is none.
    const float right = static_cast<float>(width);
    const sl_viewport& v = view->viewport;
    if (v.width > 0.0f && v.height > 0.0f && !(v.x <= 0.0f && v.x + v.width >= right))
        return 0;
    const sl_rect& s = view->scissor;
    if (s.width > 0 && !(s.x <= 0 && int64_t{s.x} + s.width >= int64_t{width}))
        return 0;
    return 1;
}

sl_anchor sl_view_default_anchor(const sl_view_desc* view, uint32_t width) {
    sl_view_desc scratch;
    if (!view || !width || !(view = SL_SIZED_READ_GROWN(sl_view_desc, ui_scale, view, &scratch)))
        return SL_ANCHOR_CENTER;
    // An orthographic projection's clip w is the same everywhere.
    const sl_mat44& p = view->camera.projection;
    if (p.m[3][0] == 0.0f && p.m[3][1] == 0.0f && p.m[3][2] == 0.0f)
        return SL_ANCHOR_CENTER;
    return sl_view_spans_width(view, width) ? SL_ANCHOR_STRETCH : SL_ANCHOR_CENTER;
}

sl_anchor sl_anchor_of_rect(float x, float y, float width, float height, uint32_t frame_width, uint32_t frame_height) {
    if (!frame_width || !frame_height)
        return SL_ANCHOR_CENTER;
    // In double, so that a center of two floats near their limit stays finite and exact enough to compare.
    const double cx = double{x} + double{width} / 2, cy = double{y} + double{height} / 2;
    if (!std::isfinite(cx) || !std::isfinite(cy))
        return SL_ANCHOR_CENTER;
    const double w = frame_width, h = frame_height;
    // Compared as 3 * center against the frame, so the thirds' lines are exact for integer frames.
    const unsigned left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT, top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    const unsigned column = 3 * cx < w ? left : 3 * cx > 2 * w ? right : unsigned{SL_ANCHOR_CENTER};
    const unsigned row = 3 * cy < h ? top : 3 * cy > 2 * h ? bottom : 0u;
    return static_cast<sl_anchor>(column | row);
}

sl_result sl_view_tie_to_rect(sl_view_desc* view, float x, float y, float width, float height, uint32_t frame_width,
                              uint32_t frame_height) {
    if (!view || !SL_SIZED_CHECK_GROWN(sl_view_desc, ui_scale, view))
        return SL_ERROR_INVALID_ARGUMENT;
    view->flags |= SL_VIEW_2D;
    view->anchor = sl_anchor_of_rect(x, y, width, height, frame_width, frame_height);
    return SL_OK;
}

sl_result sl_render_get_samples(uint32_t* samples) {
    Use r;
    return r ? r->samples(samples) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_samples(uint32_t samples) {
    Use r;
    return r ? r->set_samples(samples) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_specialized_shaders(int on) {
    Use r;
    return r ? r->set_specialized_shaders(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_exact_materials(int on) {
    Use r;
    return r ? r->set_exact_materials(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_smooth_text(int on) {
    Use r;
    return r ? r->set_smooth_text(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_smooth_cutouts(int on) {
    Use r;
    return r ? r->set_smooth_cutouts(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_trace_rays(const sl_ray* rays, uint32_t count, uint32_t mask, sl_ray_hit* hits) {
    Use r;
    return r ? r->trace_rays(rays, count, mask, hits) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_lighting(uint32_t flags) {
    Use r;
    return r ? r->set_lighting(flags) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_shadows(sl_shadows level) {
    Use r;
    return r ? r->set_shadows(static_cast<uint32_t>(level)) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_reflections(sl_reflections mode) {
    Use r;
    return r ? r->set_reflections(static_cast<uint32_t>(mode)) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_texture_packs(int on) {
    Use r;
    return r ? r->set_texture_packs(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_smooth_motion(int on) {
    Use r;
    return r ? r->set_smooth_motion(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_mipmaps(int on) {
    Use r;
    return r ? r->set_mipmaps(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_anisotropy(uint32_t samples) {
    Use r;
    return r ? r->set_anisotropy(samples) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_lod_bias(float levels) {
    Use r;
    return r ? r->set_lod_bias(levels) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_bloom(sl_bloom bloom) {
    Use r;
    return r ? r->set_bloom(bloom) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_ambient_occlusion(int on) {
    Use r;
    return r ? r->set_ambient_occlusion(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_bounce_lighting(int on) {
    Use r;
    return r ? r->set_bounce_lighting(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_vibrancy(int on) {
    Use r;
    return r ? r->set_vibrancy(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_set_effect_params(const sl_effect_params* params) {
    Use r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_effect_params scratch;
    if (params && !(params = SL_SIZED_READ(sl_effect_params, params, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return r->set_effect_params(params);
}

sl_result sl_render_set_effects_tuning(const sl_effects_tuning* tuning) {
    Use r;
    if (!r)
        return SL_ERROR_NOT_INITIALIZED;
    sl_effects_tuning scratch;
    if (tuning && !(tuning = SL_SIZED_READ_GROWN(sl_effects_tuning, shadow_prelit, tuning, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return r->set_effects_tuning(tuning);
}

uint64_t sl_texture_pack_find(const char* const* names, uint32_t count) {
    Use r;
    return r ? r->texture_pack_find(names, count) : 0;
}

void sl_texture_set_pack(sl_texture texture, uint64_t pack) {
    if (Use r; r)
        r->texture_set_pack(texture, pack);
}

uint32_t sl_texture_get_pack_generation(void) { return render::texture_pack_generation(); }

uint32_t sl_texture_pack_list(sl_texture_pack_info* out, uint32_t capacity) {
    Use r;
    return r ? r->texture_pack_list(out, capacity) : 0;
}

sl_result sl_texture_pack_add(const char* path) {
    Use r;
    return r ? r->texture_pack_add(path) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_texture_pack_remove(const char* name) {
    Use r;
    return r ? r->texture_pack_remove(name) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_texture_pack_set_enabled(const char* name, int enabled) {
    Use r;
    return r ? r->texture_pack_set_enabled(name, enabled != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_texture_pack_move(const char* name, int32_t delta) {
    Use r;
    return r ? r->texture_pack_move(name, delta) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_texture_pack_reload(void) {
    Use r;
    return r ? r->texture_pack_reload() : SL_ERROR_NOT_INITIALIZED;
}

void sl_texture_set_names(sl_texture texture, const char* const* names, uint32_t count) {
    if (!names || render::classes_names_generation() == 0)
        return;
    if (Use r; r)
        r->texture_set_names(texture, names, count);
}

uint32_t sl_texture_get_names_generation(void) { return render::classes_names_generation(); }

void sl_render_set_hidden_classes(uint32_t mask) { render::classes_set_hidden(mask); }

sl_result sl_render_set_shader_wait(int on) {
    Use r;
    return r ? r->set_shader_wait(on != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_save_pipelines(void) {
    Use r;
    return r ? r->save_pipelines() : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_render_get_stats(sl_render_stats* out) {
    if (!out || !SL_SIZED_CHECK(sl_render_stats, out))
        return SL_ERROR_INVALID_ARGUMENT;
    Use r;
    sl_render_stats stats{};
    if (r)
        r->stats(stats);
    SL_SIZED_WRITE(sl_render_stats, out, stats);
    return r ? SL_OK : SL_ERROR_NOT_INITIALIZED;
}

sl_capture* sl_capture_take(void) {
    Use r;
    return r ? r->capture_take() : nullptr;
}

void sl_capture_destroy(sl_capture* capture) { render::free_capture(capture); }

int sl_capture_compare(const sl_capture* a, const sl_capture* b, const sl_capture_tolerance* tolerance,
                       sl_capture_difference* difference) {
    return render::compare_captures(a, b, tolerance, difference);
}

} // extern "C"
