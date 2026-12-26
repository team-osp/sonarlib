// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Planar reflections on the CPU (M6 step 17k.1): the reflective draws' planes placed at a present, merged and the
// largest in view chosen, the mirror's matrix that draws the frame again about it, and the block a reflective
// surface's fragment program reads. The GPU sink draws with them (gpu_sink.cpp, draw_reflection); here they are apart
// from it, for unit tests.

#include "render/frame.hpp"
#include "render/shadows.hpp"
#include "render/sink.hpp"

#include <sonar/base/vector.hpp>
#include <sonar/render.h>

#include <cstddef>
#include <cstdint>

namespace sonar::render {

struct PlacedLight; // lights.hpp
struct TextureMean; // lights.hpp

// A piece of a reflective draw's plane in the world at a present (sl_frame::reflectors).
struct PlacedReflector {
    double normal[3];  // unit, as its transform turns its box's thinnest axis; either way
    double at[3];      // its piece's center in the world
    double largest;    // its draw's box's largest side, in the world's units
    float f0;          // its Fresnel reflectance (FrameReflector::f0)
    uint32_t view;     // its draw's view, an index into the frame's views
    double area;       // its piece's area in the world's units, as the transform scales the plane
    double radius;     // its piece's reach from its center in the world, half its box's diagonal across the plane
    uint8_t sharp = 0; // 1: sharp water or mirror (rough == 0), prioritized over rough painted floors
};

// Places the current frame's reflectors at a present, by their draws' first transforms as lights are placed
// (lights.hpp, presented_world): one for each of a view of the world (lights_view) whose transform turns its axis to
// a length above 0, with its draw's view. False when out of memory.
bool place_reflectors(const sl_resolved_frame& frame, const Frame& current, const Frame* previous,
                      const Pairing* pairing, Vector<PlacedReflector>& out);

// A plane chosen to mirror the frame about: the points p where dot(normal, p) + d = 0, the camera on its positive
// side; normal unit.
struct ReflectPlane {
    double normal[3] = {0.0, 1.0, 0.0};
    double d = 0.0;
    double size = 0.0;    // its share of the view, a solid angle summed over its pieces in view: each one's area
                          // times the cosine of the angle the camera sees it at, over its distance squared
    double area = 0.0;    // its pieces' summed area, by which their normals and distances are averaged
    double largest = 0.0; // its draws' largest side
    float f0 = 0.0f;      // the Fresnel reflectance of its draw of the largest side, the first of equals merged
    float weight = 1.0f;  // the share of the mirror it gives, 0 to 1, as it fades in and out (PlaneChooser)
};

// Whether two planes are one: their normals within a hundredth of a radian, their distances from the origin within
// two thousandths of the larger draw's largest side, so a floor's tiles are one and a step up from it is another.
bool same_plane(const ReflectPlane& a, const ReflectPlane& b);

// The plane chosen at each present: of the planes the reflectors' pieces in the camera's view lie in, merged by
// same_plane from the largest in area down into planes whose normals and distances are their pieces' means by area,
// whatever order the draws came in, the largest the camera is above, held until another is reflect_switch_margin
// times larger. A piece is in view while the sphere of its radius about its center is inside the view's four sides and
// in front of the camera. A level plane's normal is turned up, any other's toward the camera. One per sink, the main
// thread's.
//
// A plane fades over mirror_fade_seconds of the game's time: one taken rises from 0 to a weight of 1, and one
// overtaken falls to 0 before the larger is taken, so the floor it mirrored turns to the screen's reflection and the
// other from it rather than at a step of the camera. One no longer a candidate, which the camera went under or the
// view left, is dropped at once. The first plane after reset() is taken at 1, as a mode switch shows it.
constexpr double reflect_switch_margin = 1.5;
constexpr double mirror_fade_seconds = 0.25;

class PlaneChooser {
  public:
    // The plane chosen from the camera's place in the world and the view's clip from the world, seconds of the game's
    // time after the last choice, or false for a present with none in view, which drops the plane held, or with one at
    // a weight of 0.
    bool choose(const PlacedReflector* placed, size_t count, const double (&camera)[3], const sl_mat44& clip_from_world,
                double seconds, ReflectPlane& out);
    void reset() { held_ = false, fresh_ = true; }

  private:
    // A plane's pieces' normals and distances, each times its area, summed.
    struct Sum {
        double normal[3];
        double d;
    };
    Vector<ReflectPlane> pieces_; // the present's pieces in view, each a plane of its own
    Vector<ReflectPlane> planes_;
    Vector<Sum> sums_; // planes_'s
    ReflectPlane last_;
    bool held_ = false;
    bool fresh_ = true; // no plane taken since reset()
};

// The mirror's matrix for a view: M = Z · C · R · C⁻¹, where C is the view's clip from the world as its draws' records
// hold it, R the reflection about the plane and Z the oblique near plane (Lengyel 2005) that clips what the mirror
// puts on the camera's side of the plane: row 2 of the clip becomes c / dot(c, q), c being the plane, its side of
// what is reflected the positive one, in the mirrored clip, and q = (sgn cₓ, sgn c_y, 1, 1), the far corner. So a
// vertex's mirrored clip is M times its clip in the view. clip_bias lifts the oblique clip plane slightly above the
// mirror plane along its normal (without shifting R) so coplanar mirror geometry is clipped while upper floors,
// bridges and overhangs above it still render and occlude. Made in doubles. False when C cannot be inverted, or the
// plane is edge on to the view.
bool mirror_matrix(const ReflectPlane& plane, const sl_mat44& clip_from_world, float (&out)[4][4],
                   double clip_bias = 0.0);

// The clip-to-clip matrix for face `face` (0..5: +X, -X, +Y, -Y, +Z, -Z, matching surround.hlsli) of the live
// environment probe centered at `camera`, with a 90-degree frustum from `near_plane` to `far_plane`. Because
// surround.hlsli's (right, up, forward) basis is left-handed (right x up = +forward), triangle winding is reversed
// relative to a normal right-handed camera, matching the mirrored pipelines' reversed triangle culling directly. False
// when clip_from_world cannot be inverted or the result is not finite.
bool probe_matrix(uint32_t face, const double (&camera)[3], double near_plane, double far_plane,
                  const sl_mat44& clip_from_world, float (&out)[4][4]);

// A texture's paint's busyness (17k.2), pso-rewritten's painted detail: its first level read on a grid of at most 64
// cells each way, each cell the mean luminance of its covered texels (alpha at least half) in a box of at most 4 x 4
// at its middle; then the mean difference between each covered cell and the mean of its covered neighbours, the
// texture tiling, over the mean luminance (at least 0.05). Smooth paint, a polished floor's or a panel's, reads low;
// grass, soil and rock high. Kept as the detail times 400, at most 254; detail_unmeasured without texels, in BC7, or
// where under a fifth of the cells are paint, a cutout's holes.
constexpr uint8_t detail_unmeasured = 255;
uint8_t paint_detail(const Texture& t, const void* data);

// A surface's roughness from its paint's busyness, pso-rewritten's paintedRoughness: 0.45, its glossiest, at or under
// 0.03 (12 here), 0.95 at or over 0.15 (60), a smoothstep between; 0.6 unmeasured.
float paint_roughness(uint8_t detail);
// Paint at or under this busyness is smooth enough to reflect: its roughness under 0.75, past which pso-rewritten
// marches no reflection through the screen (0.098).
constexpr uint8_t polished_detail = 39;
// A surface whose only sign of gloss is its paint reflects at its paint's roughness, as pso-rewritten reflects a
// surface it has not reviewed: smooth paint says no grain was painted, not that the surface is polished, so it is
// never as glossy as a maker's shine (step 1) or pso-rewritten's polished class (0.08 to 0.3), whose floors read as
// glass. Its step (reflect_roughness): the nearest of 0.45 and 0.6 to paint_roughness, 2 or 3.
uint8_t roughness_step(uint8_t detail);
// A paint's gloss, the share of Fresnel's at its step a floor of it takes: all of it at the glossiest paint's
// roughness, 0.45, falling as its roughness rises to none at 0.75, polished_detail's; none unmeasured. A surface that
// stands reflects at its paint's roughness itself (classes.cpp, grazing_at).
float paint_gloss(uint8_t detail);

// The textures a material's stages read at coordinates made from the normals, its environment maps: bit t for the
// draw's texture t.
uint32_t env_textures(const Material& material);
// Its specular channels: bit j for color j, 0 or 1, that it lights by the normal's angle to the light's direction
// (SL_ATTENUATION_SPECULAR), its material color the draw's (SL_CHANNEL_FROM_REGISTER).
uint32_t specular_channels(const Material& material);
// Its maker's gloss on a draw (17k.2): the share of the light it shows (shown_light) that its environment maps and
// specular channels give, 1 less what it shows with those textures and those channels' material colors black over
// what it shows, 0 to 1; 0 where it has neither, or shows nothing.
float maker_gloss(const Material& material, const sl_draw_desc& d, const TextureMean* means, uint32_t count,
                  const float* ras);
// A sharp or polished surface's share of what it reflects at a grazing angle, its most, at f0 and roughness step
// `rough` (reflect_roughness), as material_lowering.cpp's reflected() takes it before a draw's strength: Karis's
// analytic environment BRDF at a cosine of 0.
float grazing_share(float f0, uint8_t rough);
// The same at any roughness from 0 to 1.
float grazing_at(float f0, float roughness);
// A reflective draw's roughness, as reflected() takes it from its block (DrawClass): 0, sharp, at step 0 (rough); a
// floor's with a plane to mirror its step's, whose polish its strength gives; any other's its highlight's (shine, in
// 255ths, DrawClass::shine), its paint's own roughness, a metal's toward the glossiest step, or its step's where it has
// none.
float reflective_roughness(uint8_t rough, uint8_t plane, uint8_t shine);
// A reflective draw's shine word (reflect_shine_word): f0 and roughness, each 0 to 1, in 65535ths, f0 in the low half.
uint32_t reflect_shine(float f0, float roughness);
// A share of the reflection under this, at its most, is not drawn: under 8 of 255 steps against the most contrast.
constexpr float visible_share = 1.0f / 32.0f;

// Whether a material draws water by what its stages read, data any GameCube game's material has (17k.2): a stage whose
// indirect lookup offsets its coordinates (a matrix that moves them), the lookup's coordinates or its own being ones
// the game scrolls (scrolled: bit n for coordinates n, whose generator's texture or post matrix moved this tick); or a
// copy of the frame, not of a shadow map (copied: bit t for the draw's texture t), that a stage reads offset so. A
// ripple of a scrolled texture or the frame warped. A copy read straight, at coordinates projected from the position,
// is not water by itself: it is the game's own mirror or a screen effect (classes.cpp keeps planar and screen
// reflections off every draw that reads a copy).
bool water_material(const Material& material, uint32_t scrolled, uint32_t copied);

// The scene a present kept at the effects' point for the next present's reflective draws (17k.3): the GPU sink's
// effect chain draws its color and w at half its size (effect_chain.hpp, History), and the sink keeps this with them.
struct ScreenHistory {
    bool kept = false;
    // That present's scene view: its projection as its draws had it, times its view.
    double clip_from_world[4][4] = {};
    // Its textures' places for its clip's x / w and y / w, and the part drawn (MarchUniforms::screen and ::limit).
    float screen[4] = {};
    float limit[4] = {};
    // Of a perspective view, which the surroundings are kept around (SurroundUniforms): true, its camera's place in the
    // world and its far distance in the world's units (shadows.hpp, key_reach).
    bool around = false;
    double eye[3] = {};
    double far = 0.0;
};

// The clip from the world of a view: its projection times its eye from the world.
void clip_from_world(const sl_mat44& projection, const sl_mat34& view, double (&out)[4][4]);
// A kept view's clip of a point in another view's eye space: the kept clip from the world times the world from that
// eye, `view` inverted. False where it cannot be inverted or the product is not finite.
bool clip_from_eye(const double (&clip_from_world)[4][4], const sl_mat34& view, double (&out)[4][4]);

// The march through a kept scene (MarchUniforms::trace): pso-rewritten's medium, its steps, stopped at the first that
// lands, then 4 halvings, with a length that scales with the surface's distance in place of its world units.
constexpr float march_steps = 48.0f;
constexpr float march_length = 8.0f;     // times the surface's eye distance
constexpr float march_thickness = 0.02f; // times the scene's w there; at least a step's w

// The march's block (effect_chain.cpp, effects_reflect.frag): what a pass at half the main target's size reads to
// march each reflective surface's pixel, its eye position and face as the surface pass drew them, through the scene
// the previous present kept.
struct MarchUniforms {
    // The rows of x, y and w of the kept clip for a point in the surfaces' eye space, each times (x, y, z, 1).
    float march[3][4];
    // A point's place in the kept textures from that clip's x / w and y / w: u = x sx + ox and v = y sy + oy, as
    // (sx, ox, sy, oy).
    float screen[4];
    // The part of the kept textures drawn, as u and v low, then high.
    float limit[4];
    // The march's steps, its length over the surface's eye distance, the thickness a surface is taken to have behind
    // its w over that w, then 0.
    float trace[4];
    // The kept surroundings (around_rows), where the march leaves a share: the rows of a point's place in the world
    // less their center, from the surfaces' eye space, each times (x, y, z, 1); then how far a ray is followed through
    // them, its steps, 1 where they are kept and 0 where they are not (the rest then unread), and a face's texels.
    float around[3][4];
    float surround[4];
};
static_assert(sizeof(MarchUniforms) == 10 * 16);

// The march's block for surfaces drawn in the eye space of view (its eye from the world), through the scene history
// kept. False, the block zeroed, where it was not kept, or the view or the rows cannot be inverted or made. Its
// surroundings' rows zeroed: none kept.
bool march_uniforms(const ScreenHistory& history, const sl_mat34& view, MarchUniforms& out);

// The kept surroundings (17k.5), what the screen does not hold: the scenes the presents kept (ScreenHistory) gathered
// around the camera into the six faces of a cube, side surround_side texels each, as pso-rewritten's probe holds the
// scene around it: each texel the color met in its direction from the center and that point's distance, 0 where none
// has been seen (effect_chain.hpp, EffectChain::surround; surround.hlsli). Each update centers them on the kept camera
// and takes what the kept scene shows, and the rest from the surroundings before it, each of its points found again
// from the new center by its distance. A reflected ray the march does not land is followed through their distances
// (pso-rewritten's probeReflection, a parallax without authored volumes).
constexpr uint32_t surround_side = 512;
// Steps a ray is followed through the surroundings, fewer on a rougher surface as the march's.
constexpr float surround_steps = 48.0f;
// How often they are updated while the kept camera holds still, in presents: once it moves or turns, at each.
constexpr uint32_t surround_still_presents = 8;
// A move of the center past this share of the far distance in one update starts them again: another place.
constexpr double surround_jump = 0.1;
// The farthest distance they hold, and a ray is followed through them: under half floats' largest.
constexpr double surround_most_distance = 65000.0;

// The surroundings kept: whether there are any, their center in the world, the kept clip they were last updated from
// and the presents since then that kept it.
struct Surroundings {
    bool kept = false;
    double center[3] = {};
    double clip[4][4] = {};
    uint32_t still = 0;
};

// Whether the surroundings are updated from the scene kept at the last present, a perspective view's: when none are
// kept, its clip is not the one they were last updated from, or it held still for surround_still_presents presents;
// counting one more present held still where it is not.
bool surround_due(const ScreenHistory& history, Surroundings& surroundings);

// The update's block (effect_chain.cpp, effects_surround.frag): what a pass over the faces' texels reads to take each
// one's direction from the kept scene, or from the surroundings before it.
struct SurroundUniforms {
    // The rows of x, y and w of the kept clip for a point in the world less the new center: times a direction, its
    // xyz; the w, the center's own.
    float kept[3][4];
    float screen[4]; // MarchUniforms::screen
    float limit[4];  // MarchUniforms::limit
    // The new center less the old, then 1 where the surroundings before it are read, else 0.
    float moved[4];
    // A face's texels, their inverse, the farthest distance kept (the far distance), then 0.
    float side[4];
};
static_assert(sizeof(SurroundUniforms) == 7 * 16);

// The update's block from the scene kept at the last present, its surroundings before it `before`; the new ones, about
// the kept camera and updated from its clip, put in `after`. False, the block zeroed and after not kept, where the
// scene was not kept or was not a perspective view's, or its clip is not finite. The ones before are read where kept,
// about a center that moved under surround_jump of the far distance and by an amount that is finite.
bool surround_uniforms(const ScreenHistory& history, const Surroundings& before, SurroundUniforms& out,
                       Surroundings& after);

// Puts into out's around and surround rows those of the surroundings for surfaces drawn in the eye space of view, a ray
// followed through them as far as far: false, those rows zeroed, where they are not kept, or the view cannot be
// inverted, or far is not above 0.
bool around_rows(const Surroundings& surroundings, const sl_mat34& view, double far, MarchUniforms& out);

// The most of the frame's added lights a reflected ray's hit takes (place_hit_lights).
constexpr uint32_t ray_hit_lights = 8;

// The rays' block (effect_chain.cpp, effects_reflect_rays.frag, M6 step 17m.1): the march's, for the misses, then
// what a pass of the same texels reads to trace each one's reflected ray through the scene of rays and shade its hit.
struct RayReflectUniforms {
    MarchUniforms march;
    // The rows of the world from the surfaces' eye space, each times (x, y, z, 1).
    float world[3][4];
    // The key light (shadows.hpp): its world position, w 1; the direction toward it, w 2; or none, w 0. Then its
    // color, 0 to 1.
    float key[4];
    float key_color[4];
    // A half-size texel's angle in radians, the rays' reach (ray_reach times the view's far), the copies' side and
    // their levels (hit_textures.hpp).
    float cone[4];
    // The frame's added lights a hit takes (place_hit_lights): how many in the first, then 0; and each one's place in
    // the world and its reach there, then its color in linear light and its kind (PlacedLight::kind).
    float light_count[4];
    float lights[ray_hit_lights][2][4];
};
static_assert(sizeof(RayReflectUniforms) == (17 + 2 * ray_hit_lights) * 16);

// How far a reflected ray reaches, times the view's far plane.
constexpr double ray_reach = 100.0;

// The rays' block for surfaces drawn in the eye space of view, by projection as the view's draws have it, at
// half-size height texels high, whose far plane is far; the key light none. False, the block zeroed, where
// march_uniforms is, or the view cannot be inverted.
bool ray_reflect_uniforms(const ScreenHistory& history, const sl_mat34& view, const sl_mat44& projection, double far,
                          uint32_t height, RayReflectUniforms& out);

// Puts into out, whose world rows ray_reflect_uniforms made for surfaces drawn by views[surfaces] (of view_count), the
// frame's added lights a reflected ray's hit takes: the first ray_hit_lights of lights (light_count of them), in their
// order, the brightest at the eye first (place_lights, merge_lights), that light every draw (owner 0) and whose reach
// comes within the view's far plane far of the eye, past which the game draws nothing to hit. Each is in the surfaces'
// eye space as LightsWriter::write places it, by its own view's camera where that view is of the surfaces' lens, else
// by theirs, then in the world by out's rows, its reach scaled with both. The rest of out's lights zeroed; how many.
uint32_t place_hit_lights(const PlacedLight* lights, uint32_t light_count, const sl_view_desc* views,
                          uint32_t view_count, uint32_t surfaces, double far, RayReflectUniforms& out);

// The plane of a block with none: a normal of 0 and a d no point's eye distance is a hundred times.
constexpr float no_plane_d = 3.0e38f;

// The block of a view: its eye from the world and its projection as its draws have it, the mirror's size, the strength
// (sl_effects_tuning::reflection_strength), the plane chosen and whether the march drew its result for the view's
// surfaces. A null plane gives the plane of none; marched false, a trace of 0; with neither, or a projection whose rows
// of x, y and w cannot be inverted, or a view that cannot, the block of no reflection, strength 0.
void reflect_uniforms(const ReflectPlane* plane, bool marched, const sl_mat34& view, const sl_mat44& projection,
                      uint32_t width, uint32_t height, float strength, ReflectUniforms& out);

} // namespace sonar::render
