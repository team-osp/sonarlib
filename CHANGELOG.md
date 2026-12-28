# Changelog

All notable changes to sonarlib are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org). Before 1.0, a minor release may change the API and the ABI; each such
change is listed with what callers have to do.

## [Unreleased]

### Added

- Native OS file and folder pickers for Linux (XDG Desktop Portal / Zenity), Windows (Common Item Dialog), and macOS
  (AppKit panels) via SDL3 (`sl_window_has_file_dialog`, `sl_window_open_file_dialog` in `include/sonar/window.h`).
- Non-destructive drag-and-drop handling onto the window (`SL_UI_EVENT_DROP_FILE`, `sl_ui_add_drop_handler`,
  `sl_ui_remove_drop_handler` in `include/sonar/ui.h`) with a confirmation prompt asking how to handle dropped
  texture packs, mod folders, `.slsave` containers, and GameCube card/save files without overwriting existing PC saves.
- Browse buttons, clear format/path hints, and full host OS + `user:` path support on the overlay Saves, Texture
  Packs, Mods, and GameCube Memory Card Manager sections (including `.raw` / `.gci` export).

### Changed

- Raised `SL_UI_WRITER_TEXT_MAX_LEN` from 255 to 1023 bytes so full host file paths fit in kit/port markup fields.
- `sl_mods_add` now trims quotes/whitespace and resolves `user:` virtual paths as documented in `include/sonar/mods.h`.

## [0.4.1] - 2026-12-26

### Added

- Pointer/wheel input hooks and relative mouse mode API (`include/sonar/window.h`).
- Advisory `clang-format` 23 CI job, staging CI tiers, and `check-tests` verification in CI.

### Fixed

- SDL3 D3D12 GPU descriptor heap overflow crash (bundled SDL3 patch `0005`).
- Water edge ghosting, reflection probe ghosting/resolution/foreground leaks, and reflective metal SSR/bounce flicker.
- Scale-aware translation tolerance for distant static world geometry to avoid shadow roundoff jitter.
- `SL_DRAW_SMOOTH_2D` id-join matching now requires `near_meshes()`.
- Avoid reloading texture packs when opening the overlay Mods tab; fix Players UI em-dash and PlayStation default
  mapping.
- Windows CLANG64 build/test compatibility, Windows `WSAPoll` concurrent close race, `shadows_test` `exp2` ULP
  tolerance, and `core_input` / `core_runtime` timing flakes.

## [0.4.0] - 2026-12-19

The work since 0.3.1 built what a second game's port, Phantasy Star Online Episode I & II Plus, needed into the
library, generic for any game that uses the same SDK modules and middleware. Each entry's detail is in the commits.

### Added

- Kits for Sega's middleware and the console's network: `kits/ninja`, Ninja's and Ginja's models compiled once at
  import, bound where the game loads them (`sl_ninja_bindings`, `sl_ninja_model_write`) and drawn with morphs and
  shape motions on the GPU (`sl_ninja_morph_create`, `sl_ninja_shape_create`), with the game's 2D on its screen
  draws; `kits/musyx`, MusyX's hardware layer on core audio; and `kits/avetcp`, AVE-TCP on the new network module,
  `sonar/net.h`.
- What a game writes in a Ninja model's polygon lists, such as a material's colours, a strip's flags or a texture's
  clamps, drawn from values the seam passes (`sl_ninja_chunk_desc.list_writes`), with no recompile and no model
  bytes read; a write the draw cannot follow is counted (`unfollowed_writes`).
- Weighted skinning and morph targets in core's meshes.
- Draws that pair with their own last frame whatever order the game draws in: keyed owners (`sl_owner_begin_keyed`)
  and stable view ids (`sl_view_ids`). Smooth motion for marked 2D (`SL_DRAW_SMOOTH_2D`) and for looping motions
  (`sonar.video.smooth_motion`).
- A game's windows laid out on any display and at any UI scale (`sl_panel_layout`, `sl_view_desc.ui_scale`).
- Windows that open where the player left them (`SL_WINDOW_REMEMBER`): the size, position, maximized state, display
  and mode are kept in hidden `sonar.window.*` settings, and a place that no longer fits falls back safely.
- A device script's `size` step, which resizes the bound window as a player's drag does.
- Settings saved as they change on a thread of the library's own (`sl_settings_autosave`,
  `sl_settings_autosave_stop`, `sl_settings_autosave_flush`), once a change holds and only when the file would change,
  so no frame waits for the disk and a crash loses no change that has settled. A reset that launches the program again
  writes a change still settling first.
- `sonar.video.draw_distance`, `sonar.video.reflections` (planar or screen) and lights of the scene from a kit
  (`sl_frame_scene_light`).
- Shadows by ray queries (`sonar.video.shadows` `rays`, `SL_RENDER_FEATURE_RAYS`) where the GPU has them, on SDL_GPU
  built with sonarlib's own patches (`SONAR_SDL3_RAYS`, off by default).
- Reflections by ray queries (`sonar.video.reflections` `rays`, `SL_REFLECTIONS_RAYS`), each hit shaded by its draw's
  own material from a small copy of its texture; `sl_render_stats` gains `reflect_ray_presents`,
  `hit_texture_layers` and `hit_textures_missed`.
- `sl_ui_set_hud` for native-resolution port HUD layers, `sl_ui_set_clipboard` / `sl_ui_get_clipboard` for overlay
  clipboard access, focused-row `Ctrl+C`/`Ctrl+V` on text fields, and a controller on-screen keyboard (`#osk`) when
  editing overlay fields with a gamepad.
- Input seating and controller architecture: `SL_INPUT_SEATING_SHARED` (desktop default so keyboard and the first
  controller share Player 1 without lockout while extra controllers auto-join co-op), automatic controller-family
  detection (Xbox, PlayStation, Nintendo Switch, GameCube, Generic) with manual override
  (`sl_input_device_set_controller_type`) and native labels (`sl_input_button_label`, `sl_input_axis_label`,
  `sl_input_source_label`), built-in and saved input presets (`sl_input_preset_*`, `sl_input_device_apply_preset`,
  `sl_input_device_reset_bindings`), and interactive live rebinding in the overlay's Players hub.
- Dynamic multi-pack texture pack stacking (`sl_texture_pack_list`, `sl_texture_pack_add`, `sl_texture_pack_remove`,
  `sl_texture_pack_set_enabled`, `sl_texture_pack_move`, `sl_texture_pack_reload`) and a foundational Mod Manager
  (`sonar/mods.h`, `sl_mods_*`) with live VFS overlay layering and texture-pack integration, managed from the
  overlay's Texture Packs and Mods pages.
- Memory card management and optional single-character transfer hooks in the overlay's Saves page
  (`sl_ui_set_card_provider`, `sl_ui_set_character_provider`, `sl_memcard_ui_register` / `sl_memcard_ui_unregister`),
  plus a compact deep-blue, translucent, no-blur overlay sheet that drags by its top bar and remembers its position
  across open/close (`sonar.ui.pos_x`, `sonar.ui.pos_y`).
- `sl_render_save_pipelines`, so a game's pipelines are compiled once and not at every start.
- `sl_render_get_reach` and `sl_render_get_shadow_throw`, how far outside the view a thing's light may reach it and
  where its shadow may fall, for a culling hook.
- `sl_frame_unseen`, which marks the draws a culling hook keeps only for their light or shadow: the view's own pass
  leaves them out; `sl_frame_unseen_light` keeps, of what it marks, only the draws that may give light.
- Porting tools: the `layout` rewrite pass (fields at the console's raw offsets, records at their console size, byte
  counts by `sizeof`) and the `convert` pass (float-to-integer conversions as the console's); pools that count the
  console's bytes (`sl_mem_console_size_next`); a port's checks of its byte-order puns (`sl_port.py puns`) and of
  declarations that disagree between units (`sonar_port_declarations`); and `sl_port.py census` and `update`
  following units the decompilation renames.
- Overrides of an object's definition, as of a function's (`sl_port.py new` at a data address), so a seam sets a
  global's first value.
- CodeWarrior's runtime helpers (`sonar_legacy_runtime`), static initializers (`SL_CW_CTOR`), and its fused
  multiply-add intrinsics (`__fmadds` and the rest), rounded once as the console's instruction rounds.
- Float-typed exact single-precision helpers (`sl_fp_adds_f`..`sl_fp_nmsubs_f`) and saturating round-to-nearest integer
  conversion (`sl_fp_fctiw_i32`) in `sonar/legacy/fp.h`, used by `__fmadds`..`__fnmsubs` in `sonar/legacy/compiler.h`.
- The Dolphin SDK kit: ARAM's host memory (`sl_dolphin_sdk_get_aram`), the SDK's low-memory globals, a seam for a game
  that starts another program of its disc (`sl_dolphin_sdk_start_program`), and heaps that poison what the game did
  not ask for under AddressSanitizer.
- Import: `formats/prs` and `formats/afs`; the schema walker (`sl_schema_walk`) with pointer targets, `order le` and
  `align N`, and the bytes a file's root does not reach (`sl_schema_walk_gaps`); and files an importer leaves out,
  with the reason (`sl_import_leave`, `sl_fs_left_out`).
- `sl_gx_project`, `GXProject`'s arithmetic, so a seam that keeps the view a game set needs no GX state.
- `sl_gx_light_spot` and `sl_gx_light_distance`, the SDK's light attenuation, so a seam keeps lights with no GX.
- `sl_gx_fog_compute`, `sl_gx_fog_range_table` and `sl_gx_fog_range_adjust`, the SDK's fog registers and range
  table, so a seam keeps the fog with no GX.
- `sl_dolphin_sdk_render_mode` and `sl_dolphin_sdk_adjust_for_overscan`, GX's render modes and their overscan, and
  `sl_gx_texture_buffer_size`, `GXGetTexBufferSize`'s, so a seam sets up a game's video with no GX.
- Audio: a voice's loop changed while it plays (`sl_voice_set_loop`), changes within a frame at the console's
  millisecond, paged voice readers (`sl_voice_read_fn`) for hardware auxiliary RAM (`sl_mem_aux_alloc` /
  `sl_mem_aux_read` / `sl_mem_aux_write` / `sl_mem_aux_zero`), and the surround fold with Dolby Pro Logic II's rears
  (`SL_AUDIO_MODE_SURROUND_REARS`).
- Fixed-function console render stack (`FixedSink`, `Gl1Driver`, `FixedUiRenderer`) and Sega Dreamcast (KallistiOS +
  GLdc) support: hardware PowerVR2 2x2 VQ texture compression (`gpu/pvr_vq.hpp`), PowerVR2 split-list (OP/PT/TR) draw
  ordering, GLdc punch-through alpha test translation, Maple controller and VMU support, AICA SPU RAM backing for ARAM
  and MusyX voices, and `DVDCancel` busy-wait guard thread safety.
- Placed arenas (`sl_mem_arena_desc.place_align`, `place_offset`): the dolphin_os kit's main memory sits where a
  pointer into it, cast to 32 bits, is the console's address, on 64-bit hosts; tested on Linux only, untested on
  Windows and macOS.
- `sl-capture`: `trace` plays a port's pads into the original in Dolphin and `compare-trace` finds the first tick
  where the two part; `compare` takes `--region`, `--port-reference` and `--uniform-rows`.
- Controllers: every pad SDL's gamepad layer knows, with its HIDAPI drivers; mappings from
  `SDL_GAMECONTROLLERCONFIG` and the config directory's `gamecontrollerdb.txt`; a notice in the overlay when a pad
  comes or goes or has no mapping; and a GameCube motor that coasts or brakes as the game stops it.
- Input devices' names and products (`sl_input_device_desc.name`, `product`), listed with their ports by
  `sl_input_device_list` and `sl_input_device_get_info`.
- Seats by first press (`sl_input_set_seating`, `sonar.input.seats`, press by default once bound): the first device
  to press Start, or Enter on a keyboard, is player 1, the next player 2, and a pad that comes back returns to its
  port. Until someone plays, any bound button or key is player 1's, so one player needs no join; the keypad's Enter is
  Start as Return is. `sl_input_port_swap` and `sl_input_device_set_port` move players; a device script says
  `seats press` for it.
- A device's own bindings (`sl_input_device_set_bindings`), kept for its model of controller, or its name, in
  `sonar.input.layout.<profile>.<device>` and back after a restart; bindings as a line of text to copy out and paste in
  (`sl_input_bindings_to_text`, `sl_input_bindings_from_text`).
- The overlay's Players page: each player's devices and every device's player, with Swap, Join and Leave.
- `sl_port.py symbols`, which fails when an object, library or program a port links defines or uses a symbol a
  pattern finds, such as GX's in a port whose every GX call is a seam.
- Backdrops in the Ninja kit's screen draws (`SL_NINJA_SCREEN_BACKDROP` and its kinds): a menu's or loading screen's
  art at the frame's height, filling a wider display by repeating, mirroring or holding its edges.
- `SL_NET_INIT_LIVE` (`sl_net_desc.flags`): sockets and lookups in a deterministic run, for a test that drives one
  against a server on the host.
- Backup OpenGL 4.3/3.3 Core and OpenGL ES 3.1/3.0 GPU backend (`SL_GPU_BACKEND_GL`, `SONAR_WITH_GL`, and
  `SONAR_GPU_BACKEND=gl` for `SL_GPU_BACKEND_AUTO`), with graphics storage-buffer shaders in GLSL 430 and ESSL 310,
  MSAA, post-processing, bloom and ambient occlusion.
- Native MSL 2.1 material IR writer (`material_ir::write_msl`) for Metal, optional runtime `SDL3_shadercross`
  (`SONAR_WITH_SHADERCROSS`) for SPIR-V to DXIL/MSL conversion in `sdlgpu`, and cross-platform CI presets (`ci-macos`,
  `ci-windows-dx12`, `ci-windows-clang`).
- Shared legacy console fixed-function sink (`SL_GPU_BACKEND_GL1`, `FixedSink`, `Gl1Driver`, `GlStateCache`) with
  direct-to-backbuffer rendering (zero FBOs, zero shaders), native triangle strips (`SL_PRIMITIVE_TRIANGLE_STRIP`),
  16-bit console texture formats (`SL_TEXTURE_RGBA4444`, `SL_TEXTURE_RGB5A1`, and automatic low-VRAM RGBA8 packing),
  Opaque → Punch-Through → Translucent draw bucketing, CPU skinning and morphing, hardware antialiasing
  (`SL_RENDER_FEATURE_MSAA`), FBO-less RmlUi overlay rendering (`FixedUiRenderer`) with compact console fonts
  (`SONAR_UI_COMPACT_FONTS`), a Dreamcast KallistiOS platform backend and CMake toolchain (`dreamcast-kos`,
  `legacy-gl1`), and the `console_first` example.

### Changed

- `sl-seam-audit` no longer counts a declaration, a definition or a macro's name in its `#define` as a call.
- The tools build and run on Windows and macOS as on Linux, where the host has what they read; this is untested on
  those hosts. `sl-capture`'s `dolphin` and `trace` are POSIX-only, and `sl_port.py census`, `sl-symbols`,
  `sl-dump-compare` and `gpu_timestamps` Linux-only ([Building](docs/building.md)).
- The MusyX kit's ARAM addresses are the console's `u32`, as a decompilation declares them: `sl_musyx_sample_info`'s
  `addr` (was `void*`), `hwGetStreamPlayBuffer`'s result and `hwSetVirtualSampleLoopBuffer`'s `addr` (were `uaddr`). A
  port whose `SAMPLE_INFO` keeps a pointer there fails `layout_check.h`; it declares the field `u32`, as the console
  does. `uaddr` stays for `hwSaveSample`, which takes the sample's host bytes.
- `sonar.video.preset`'s `original` is the console's picture: every enhancement off.
- Shadows fall on a prelit world and follow the scene, and a prelit world no longer casts them by default. Bloom takes
  only what a pixel has over its threshold, and the HUD's draws take no bloom or ambient occlusion.
- `sonar.video.ui_scale` takes 50 to 150 percent.
- Reflections reach past the screen: what the screen saw about the camera is kept in a small cube, read where the
  march or a ray finds nothing. Walls, ceilings, pillars and machines reflect at their paint's own roughness, 0.6
  where it cannot be measured, as pso-rewritten reflects a surface it has not reviewed, the same roughness the added
  lights' highlight takes; a map's rough reflection is tilted by its paint's relief, where made normals take it,
  and blurred where that relief changes within a pixel. Floors are unchanged.
- An input recording is written as the game runs, so one cut short by a crash still replays.

### Removed

- `CONTRIBUTING.md`, for now, while the library is in early development.

### Fixed

- A crash inside NVIDIA's Vulkan driver when a new device's first pipelines were made on several threads at
  once: the device now compiles one small pipeline alone as it is made, and every pipeline after it in parallel.
- Shadows: wedges and boxes over caves and ruins, a dark shape over a scene lit from its side, characters left unlit
  in shadow, and patterns that changed every few steps.
- Ambient occlusion that shook as the camera moved, flickered on cut-out leaves and fences, darkened in spots on a
  wall seen between a character's edges as the character moved, and lost its darkening in rows on ground seen at a
  steep slant; planar reflections that popped from one floor to another.
- A reset that launches the program again (`sl_os_reset`) losing the log file's last lines, its own line among them.
- The porting tools: `sl_port.py update` losing merges when its gate failed, the rewrite step running again on every
  build after a configure, and the `host64` pass narrowing an address a variadic function reads.
- The game's C library on the host: `rand`'s range as MSL's, `memcpy` between overlapping bytes in the console's
  order, units built with `_FORTIFY_SOURCE`, constructors run after an `operator new` that returned null, and a key
  function a source file defines `inline`.

## [0.3.1] - 2026-11-25

### Fixed

- The `host64` pass respells a cast written with type keywords, `(int)p` or `static_cast<unsigned int>(p)`, by its
  type name alone. Before, it took the cast's operand as part of the type and left the cast, and every slot joined to
  it, as narrow integers.

## [0.3.0] - 2026-11-25

### Added

- Rewrite passes: `sl_port.py rewrite` writes every unit's file of a port's build with the overrides, the shadows and
  each chosen pass's edits, reusing what it parsed before, and reports what each pass left. `sonar_port_read` takes
  `REWRITE pass...` and adds the build step that runs it, the target `prefix_rewrite`. `--check` fails where a pass
  would still edit. The passes need libclang's Python bindings.
- The `host64` pass: on a host whose pointers are wider than 32 bits, it types each integer of the decompilation that
  holds an address and is used as one as the port's address type, so a port needs no edit for it and can leave the
  pass out for a 32-bit target. `[rewrite.host64]` in `port.toml` names the address types and the files it leaves.

### Changed

- `sonar_decomp_add_units` compiles a decompilation's C units as `gnu17` on GCC and Clang, since newer compilers
  default to C23, where `f()` means `f(void)`.

## [0.2.0] - 2026-11-25

The first release; earlier development was not released. It set the API's shape for 1.0: versioned init
(`sl_init_versioned`, `sl_get_version`), `struct_size` first in each struct that may grow, callbacks that take their
`user` pointer first, results as `sl_result`, names with their module's prefix and `get_` and `is_` for getters, and
headers grouped by kind (`sonar/render.h` split into `sonar/render/device.h`, `frame.h`, `resources.h` and the rest).
Development-only calls moved to the `sonar/dev/` headers, which are not installed, and the GX front end is no longer
installed. It added a shared library (`SONAR_BUILD_SHARED`, `sonar::sonar`) with a checked list of exports and ABI
record, the user guides in `docs/` with the Doxygen API reference (the `docs` target), and the examples in
`examples/`.
