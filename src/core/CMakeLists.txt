# SPDX-License-Identifier: GPL-3.0-or-later
# core: the native API games and kits call. Never includes formats/ or kits/.
# Public headers live in include/sonar/; each module's internal headers live beside its sources in
# src/core/<module>/ and are included as "<module>/<name>.hpp".
add_library(sonar_core STATIC
    audio/audio_api.cpp
    audio/effects.cpp
    audio/polyphase.cpp
    audio/resampler.cpp
    audio/voice.cpp
    dump/compare.cpp
    dump/dump_api.cpp
    dump/image.cpp
    dump/state.cpp
    dump/symbols.cpp
    dump/symbols_elf.cpp
    dump/writer.cpp
    fs/archive.cpp
    fs/file_system.cpp
    fs/fs_api.cpp
    fs/host_io.cpp
    fs/host_mount.cpp
    fs/mods.cpp
    fs/package_format.cpp
    fs/package_lz4.cpp
    fs/package_mount.cpp
    fs/path.cpp
    fs/save_format.cpp
    fs/save_store.cpp
    fs/user_dirs.cpp
    fs/user_mount.cpp
    goldens.cpp
    input/bindings.cpp
    input/input.cpp
    input/input_api.cpp
    input/layout.cpp
    input/names.cpp
    input/presets.cpp
    input/profile.cpp
    input/replay.cpp
    input/script.cpp
    input/synthetic_backend.cpp
    log/crash.cpp
    log/log_api.cpp
    log/log_file.cpp
    measure.cpp
    mem/arena.cpp
    mem/aux_ram.cpp
    mem/console_size.cpp
    mem/image.cpp
    net/addr.cpp
    net/host_socket.cpp
    net/hosts.cpp
    net/net_api.cpp
    os/cpu.cpp
    os/host_thread.cpp
    os/queue.cpp
    os/reset.cpp
    os/retrace_clock.cpp
    os/thread.cpp
    os/time.cpp
    render/buffer_ranges.cpp
    render/capture.cpp
    render/caster_cull.cpp
    render/classes.cpp
    render/dds.cpp
    render/fixed_sink.cpp
    render/hit_records.cpp
    render/hit_textures.cpp
    render/lights.cpp
    render/material_cache.cpp
    render/normals.cpp
    render/null_sink.cpp
    render/pipeline_cache_file.cpp
    render/pipeline_list.cpp
    render/ray_cutouts.cpp
    render/ray_scene.cpp
    render/reflections.cpp
    render/render_api.cpp
    render/renderer.cpp
    render/resolve.cpp
    render/shadows.cpp
    render/texture_convert.cpp
    render/texture_effect.cpp
    render/texture_levels.cpp
    render/texture_pack.cpp
    render/user_files.cpp
    render/panel_layout.cpp
    render/view_ids.cpp
    runtime/init.cpp
    runtime/kit_registry.cpp
    runtime/pacer.cpp
    runtime/runtime.cpp
    runtime/runtime_api.cpp
    runtime/settings.cpp
    runtime/settings_api.cpp
    runtime/swapchain_target.cpp
    runtime/tick_clock.cpp
    runtime/toml.cpp
    runtime/window.cpp
    runtime/window_api.cpp
)
add_library(sonar::core ALIAS sonar_core)
target_include_directories(sonar_core
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>" "$<BUILD_INTERFACE:${SONAR_GENERATED_INCLUDE_DIR}>"
           "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sonar_core PUBLIC sonar::base PRIVATE sonar_platform sonar_gpu)
if(SONAR_TARGET_CONSOLE AND NOT MSVC)
    # Keep hot audio mixing, LZ4 decompression, and fixed-function render inner loops compiled at -O2 even when the
    # console toolchain uses -Os globally for RAM fit.
    set_source_files_properties(audio/audio_api.cpp audio/resampler.cpp audio/voice.cpp fs/package_lz4.cpp
        render/fixed_sink.cpp render/material_cache.cpp render/renderer.cpp PROPERTIES COMPILE_OPTIONS "-O2")
endif()
if(SONAR_WITH_BASISU)
    target_link_libraries(sonar_core PRIVATE sonar_basisu)
    target_compile_definitions(sonar_core PRIVATE SONAR_WITH_BASISU=1)
endif()
if(SONAR_TARGET_CONSOLE STREQUAL "none")
    find_package(LibArchive QUIET)
    if(LibArchive_FOUND)
        set(SONAR_CORE_LIBARCHIVE_FOUND TRUE CACHE INTERNAL "Whether sonar_core links LibArchive")
        target_link_libraries(sonar_core PRIVATE LibArchive::LibArchive)
        target_compile_definitions(sonar_core PRIVATE SONAR_WITH_LIBARCHIVE=1)
        message(STATUS "sonarlib: libarchive found (in-process .zip/.7z/.tar archive extraction)")
    else()
        set(SONAR_CORE_LIBARCHIVE_FOUND FALSE CACHE INTERNAL "Whether sonar_core links LibArchive")
    endif()
else()
    set(SONAR_CORE_LIBARCHIVE_FOUND FALSE CACHE INTERNAL "Whether sonar_core links LibArchive")
endif()
# The GPU sink draws with the built-in shaders; without them it is a stub that fails to start.
if(SONAR_BUILD_SHADERS)
    target_sources(sonar_core PRIVATE render/effect_chain.cpp render/gpu_clock.cpp render/gpu_sink.cpp
        render/material_lowering.cpp render/post_chain.cpp)
    # SMAA's area and search textures, which the post chain uploads.
    target_include_directories(sonar_core PRIVATE "${PROJECT_SOURCE_DIR}/third_party/smaa")
    # Each classic material's native shaders, lowered through the material IR.
    target_link_libraries(sonar_core PRIVATE sonar_shaders sonar_material_ir)
else()
    target_sources(sonar_core PRIVATE render/gpu_sink_none.cpp)
endif()
if(WIN32)
    # fs/user_dirs.cpp: SHGetKnownFolderPath (shell32), CoTaskMemFree (ole32), the FOLDERID GUIDs (uuid).
    # log/crash.cpp: MiniDumpWriteDump and the stack walk (dbghelp).
    # net/host_socket.cpp: Winsock (ws2_32).
    target_link_libraries(sonar_core PRIVATE shell32 ole32 uuid dbghelp ws2_32)
endif()
sl_target_defaults(sonar_core)

# ui: the overlay (include/sonar/ui.h), over RmlUi (cmake/SonarRmlUi.cmake), its fonts, markup and stylesheet built
# into the library (ui/embedded.hpp).
if(SONAR_WITH_UI)
    if(SONAR_UI_COMPACT_FONTS)
        set(_sl_ui_embedded
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-Regular.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-Bold.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/lucide/lucide-sonar.ttf"
            "${CMAKE_CURRENT_SOURCE_DIR}/ui/rml/overlay.rml"
            "${CMAKE_CURRENT_SOURCE_DIR}/ui/rml/overlay.rcss")
    else()
        set(_sl_ui_embedded
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-Regular.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-Medium.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-SemiBold.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/Figtree-Bold.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/jetbrains-mono/JetBrainsMono-Regular.ttf"
            "${PROJECT_SOURCE_DIR}/third_party/fonts/lucide/lucide-sonar.ttf"
            "${CMAKE_CURRENT_SOURCE_DIR}/ui/rml/overlay.rml"
            "${CMAKE_CURRENT_SOURCE_DIR}/ui/rml/overlay.rcss")
    endif()
    string(REPLACE ";" "|" _sl_ui_inputs "${_sl_ui_embedded}")
    set(_sl_ui_out "${CMAKE_CURRENT_BINARY_DIR}/ui_embedded.cpp")
    add_custom_command(OUTPUT "${_sl_ui_out}"
        COMMAND "${CMAKE_COMMAND}" "-DOUT=${_sl_ui_out}" -DNAMESPACE=sonar::ui "-DINPUTS=${_sl_ui_inputs}"
                -P "${PROJECT_SOURCE_DIR}/cmake/scripts/embed.cmake"
        DEPENDS ${_sl_ui_embedded} "${PROJECT_SOURCE_DIR}/cmake/scripts/embed.cmake"
        COMMENT "Embedding the overlay's fonts, markup and stylesheet"
        VERBATIM)
    target_sources(sonar_core PRIVATE
        "${_sl_ui_out}"
        render/fixed_ui_renderer.cpp
        ui/classes_page.cpp
        ui/graph.cpp
        ui/hud.cpp
        ui/layout.cpp
        ui/markup.cpp
        ui/markup_page.cpp
        ui/mods_page.cpp
        ui/overlay.cpp
        ui/players_page.cpp
        ui/rml_render.cpp
        ui/rml_system.cpp
        ui/saves_page.cpp
        ui/settings_page.cpp
        ui/stats_page.cpp
        ui/texture_packs_page.cpp
        ui/ui_api.cpp)
    target_link_libraries(sonar_core PRIVATE sonar_rmlui)
    target_compile_definitions(sonar_core PUBLIC SONAR_WITH_UI=1)
    # The GPU sink draws the overlay over each window's swapchain image.
    if(SONAR_BUILD_SHADERS)
        target_sources(sonar_core PRIVATE render/ui_renderer.cpp)
    endif()
endif()

# For the unit tests and host tools, which use core's internals; ports link sonar::core.
add_library(sonar_core_internal INTERFACE)
target_include_directories(sonar_core_internal INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sonar_core_internal INTERFACE sonar_core)
