# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.25)
project(sonarlib VERSION 0.4.1 LANGUAGES C CXX)

include(TestBigEndian)
test_big_endian(SONAR_HOST_BIG_ENDIAN)
if(SONAR_HOST_BIG_ENDIAN)
    message(FATAL_ERROR "Big-endian hosts are not supported.")
endif()

# The one version: the project's, written into the headers as sonar/version.h. Its packed form has 10 bits for the
# major and the minor and 12 for the patch.
if(sonarlib_VERSION_MAJOR GREATER 1023 OR sonarlib_VERSION_MINOR GREATER 1023 OR sonarlib_VERSION_PATCH GREATER 4095)
    message(FATAL_ERROR "sonarlib ${sonarlib_VERSION} does not fit SL_MAKE_VERSION's packing")
endif()
set(SONAR_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/sonar/version.h.in "${SONAR_GENERATED_INCLUDE_DIR}/sonar/version.h" @ONLY)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(SonarTargets)
include(SonarKit)
include(SonarTools)
include(SonarDevTools)
include(SonarDecomp)
include(SonarPort)
include(SonarProfile)

option(SONAR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (the CI presets enable this)" OFF)
option(SONAR_BUILD_TESTS "Build sonarlib's tests" ${PROJECT_IS_TOP_LEVEL})
option(SONAR_BUILD_EXAMPLES "Build the example programs" ${PROJECT_IS_TOP_LEVEL})
option(SONAR_INSTALL "Install sonarlib as the CMake package sonarlib, for find_package (cmake/SonarInstall.cmake)"
       ${PROJECT_IS_TOP_LEVEL})
option(SONAR_BUILD_SHARED
       "Build sonarlib as one shared library, libsonar, exporting only its stable C API; the install then has it in place of the static libraries (cmake/SonarLibrary.cmake)"
       OFF)
if(SONAR_BUILD_SHARED)
    # Everything that goes into libsonar, the third-party libraries too, is position-independent and hides each name
    # its code does not mark for export.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()
set(SONAR_TARGET_CONSOLE "none" CACHE STRING
    "Target legacy console SDK: none, dreamcast, psp, vita, gamecube, wii, 3ds, or ps2")
set_property(CACHE SONAR_TARGET_CONSOLE PROPERTY STRINGS none dreamcast psp vita gamecube wii 3ds ps2)

if(NOT SONAR_TARGET_CONSOLE STREQUAL "none")
    set(_sl_gpu_profile_default "legacy")
    set(_sl_sdl3_default OFF)
    set(_sl_tools_default OFF)
    set(_sl_compact_fonts_default ON)
else()
    set(_sl_gpu_profile_default "modern")
    set(_sl_sdl3_default ON)
    set(_sl_tools_default ON)
    set(_sl_compact_fonts_default OFF)
endif()

set(SONAR_GPU_PROFILE "${_sl_gpu_profile_default}" CACHE STRING
    "GPU stack profile: modern (GpuSink + FixedSink), legacy (FixedSink only, zero shaders), or both")
set_property(CACHE SONAR_GPU_PROFILE PROPERTY STRINGS modern legacy both)

option(SONAR_BUILD_TOOLS
       "Build sonarlib's host tools: the package's Tools component and the development tools (tools/CMakeLists.txt)"
       ${_sl_tools_default})
set(SONAR_EXTRA_KITS "" CACHE STRING
    "Semicolon-separated list of external third-party kit directories (each containing a CMakeLists.txt calling sonar_add_kit)")
set(SONAR_TEST_TIERS "unit;synthetic" CACHE STRING
    "Test tiers to run (unit, synthetic, gpu, corpus, port, dolphin); check-tests fails if any of their tests did not run")
option(SONAR_PERF_BUDGETS "Fail the budget tests when a performance budget is exceeded (the reference machine profile)"
       OFF)
if(SONAR_PERF_BUDGETS AND (CMAKE_BUILD_TYPE MATCHES "^(Debug|)$" OR CMAKE_CXX_FLAGS MATCHES "-fsanitize"
                           OR SONAR_PROFILE STREQUAL "GENERATE"))
    message(FATAL_ERROR "SONAR_PERF_BUDGETS needs an optimized build without sanitizers or a profile's counting")
endif()

option(SONAR_WITH_SDL3 "Build the SDL3 backends: windows, displays, devices and the GPU (OFF: headless or console)"
       ${_sl_sdl3_default})
option(SONAR_WITH_GL "Build the backup OpenGL 3.3 / GLES 3.0 GPU backend (requires SONAR_WITH_SDL3)" ON)
option(SONAR_FETCH_SDL3 "Build a pinned SDL3 release from source when no installed SDL 3.2 is found" ON)
option(SONAR_SDL3_RAYS
       "Build the pinned SDL3 from source with sonarlib's ray query patches (third_party/sdl3/patches), skipping an installed SDL"
       OFF)
set(SONAR_WITH_SHADERCROSS AUTO CACHE STRING
    "Use an installed SDL3_shadercross for runtime SPIR-V to DXIL/MSL conversion in sdlgpu: AUTO, ON or OFF")
set_property(CACHE SONAR_WITH_SHADERCROSS PROPERTY STRINGS AUTO ON OFF)
option(SONAR_WITH_UI "Build the overlay (the ui module) on RmlUi (OFF: no overlay)" ON)
option(SONAR_UI_COMPACT_FONTS
       "Embed only Figtree Regular, Bold and Lucide icons (saves ~383 KB RAM/ROM on legacy consoles)"
       ${_sl_compact_fonts_default})
option(SONAR_FETCH_RMLUI "Download the pinned RmlUi release the overlay builds on" ON)
option(SONAR_FETCH_FREETYPE "Build a pinned FreeType release from source when no installed FreeType is found" ON)
option(SONAR_SFD_WITH_FFMPEG
       "Use an installed FFmpeg in formats/sfd instead of the built-in MPEG-1 Sofdec decoder"
       OFF)

# Shaders & BC7 transcoder. The modern GPU sink draws with them; the legacy fixed-function profile needs neither.
if(SONAR_GPU_PROFILE STREQUAL "legacy")
    set(_sl_shaders_default OFF)
    set(_sl_basisu_default OFF)
elseif(SONAR_WITH_SDL3 OR SONAR_BUILD_TESTS OR SONAR_BUILD_EXAMPLES)
    set(_sl_shaders_default ON)
    set(_sl_basisu_default ON)
else()
    set(_sl_shaders_default OFF)
    set(_sl_basisu_default ON)
endif()
option(SONAR_WITH_BASISU "Build basis_universal BC7 texture-level transcoder (not needed on legacy consoles)"
       ${_sl_basisu_default})
option(SONAR_BUILD_SHADERS "Build shaders/ and provide sonar_add_shaders (cmake/SonarShaders.cmake)"
       ${_sl_shaders_default})
option(SONAR_FETCH_SHADER_TOOLS
       "Download the pinned shader tools: glslang and spirv-val built from source when not installed, SPIRV-Cross and SPIRV-Headers always"
       ON)
option(SONAR_SHADERS_MSL "Build MSL shaders, for Metal" ON)
option(SONAR_SHADERS_GLSL "Build GLSL 330 shaders, for GL 3.3" ON)
option(SONAR_SHADERS_ESSL "Build ESSL 300 shaders, for GLES 3.0" ON)
set(SONAR_SHADERS_DXIL AUTO CACHE STRING
    "Build DXIL shaders, for D3D12, with an installed DXC: AUTO (when one is found), ON or OFF")
set_property(CACHE SONAR_SHADERS_DXIL PROPERTY STRINGS AUTO ON OFF)

find_package(Threads REQUIRED)
if(SONAR_WITH_BASISU)
    include(SonarBasisu)
endif()
if(SONAR_WITH_SDL3)
    include(SonarSdl3)
    include(SonarShaderCross)
endif()
if(SONAR_WITH_UI)
    include(SonarRmlUi)
endif()
if(SONAR_BUILD_SHADERS)
    include(SonarShaders)
endif()

# Tests register from their modules' directories too, so testing is on before any of them.
if(SONAR_BUILD_TESTS)
    enable_testing()
endif()
add_subdirectory(src/base)
add_subdirectory(src/platform)
add_subdirectory(src/gpu)
if(SONAR_BUILD_SHADERS)
    add_subdirectory(src/material_ir)
endif()
add_subdirectory(src/core)
add_subdirectory(formats)
add_subdirectory(kits)
add_subdirectory(gx-frontend)
if(SONAR_BUILD_SHADERS)
    add_subdirectory(shaders)
endif()
if(SONAR_BUILD_TOOLS OR SONAR_BUILD_TESTS)
    add_subdirectory(tools)
endif()
# The tests run the examples, so they build with either.
if(SONAR_BUILD_EXAMPLES OR SONAR_BUILD_TESTS)
    add_subdirectory(examples)
endif()
# sonar::sonar, and libsonar in a shared build.
include(SonarLibrary)
include(SonarDocs)

if(SONAR_INSTALL)
    include(SonarInstall)
endif()

if(SONAR_BUILD_TESTS)
    add_subdirectory(tests)
    sl_finalize_tests()
endif()
