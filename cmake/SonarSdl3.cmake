# SPDX-License-Identifier: GPL-3.0-or-later
# SDL3 for the platform and GPU backends: an installed SDL 3.2 or later, else a pinned release built from source as
# a static library with only the subsystems sonarlib uses. Sets SONAR_SDL3_TARGET to the target to link,
# SONAR_SDL3_FIXES to whether that SDL carries sonarlib's fixes, and SONAR_SDL3_PIPELINE_CACHE to whether it carries
# sonarlib's pipeline cache.
#
# SDL built from source carries sonarlib's own patches (third_party/sdl3/patches), applied in name order: its fixes to
# SDL always (0003: Vulkan defragments its memory only while no other command buffer is being recorded; 0004: a
# Vulkan pipeline cache an application keeps between runs), and with SONAR_SDL3_RAYS, which always builds the pinned
# release, ray queries on SDL_GPU too (the patches named *-rays-*, step 17l.1). An installed SDL carries none of them.

set(SONAR_SDL3_VERSION 3.4.18)
set(SONAR_SDL3_SHA256 9c75cf16330322c217dedd2e0609f1124f1b54b8633e763467b4684d0f4334a3)
set(SONAR_SDL3_FIXES OFF)
set(SONAR_SDL3_PIPELINE_CACHE OFF)

if(SONAR_SDL3_RAYS)
    if(NOT SONAR_FETCH_SDL3)
        message(FATAL_ERROR "sonarlib: SONAR_SDL3_RAYS patches SDL ${SONAR_SDL3_VERSION} built from source; "
                            "set SONAR_FETCH_SDL3=ON or SONAR_SDL3_RAYS=OFF.")
    endif()
else()
    find_package(SDL3 3.2 CONFIG QUIET)
endif()
if(SDL3_FOUND)
    if(TARGET SDL3::SDL3)
        set(SONAR_SDL3_TARGET SDL3::SDL3)
    else()
        set(SONAR_SDL3_TARGET SDL3::SDL3-static)
    endif()
    message(STATUS "sonarlib: SDL3 ${SDL3_VERSION} found")
    return()
endif()

if(NOT SONAR_FETCH_SDL3)
    message(FATAL_ERROR "sonarlib: SDL 3.2 or later not found. Install it, set SONAR_FETCH_SDL3=ON to build "
                        "SDL ${SONAR_SDL3_VERSION} from source, or set SONAR_WITH_SDL3=OFF to build without "
                        "windows.")
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID AND NOT EMSCRIPTEN)
    find_path(_sl_x11_include X11/Xlib.h)
    find_path(_sl_xext_include X11/extensions/Xext.h)
    find_path(_sl_xtst_include X11/extensions/XTest.h)
    find_path(_sl_xss_include X11/extensions/scrnsaver.h)
    find_path(_sl_wayland_include wayland-client.h)
    find_path(_sl_xkb_include xkbcommon/xkbcommon.h)
    mark_as_advanced(_sl_x11_include _sl_xext_include _sl_xtst_include _sl_xss_include _sl_wayland_include
                     _sl_xkb_include)
    if(NOT (_sl_x11_include AND _sl_xext_include) AND NOT (_sl_wayland_include AND _sl_xkb_include))
        message(FATAL_ERROR "sonarlib: building SDL ${SONAR_SDL3_VERSION} from source on Linux/BSD needs X11 or "
                            "Wayland development headers (e.g. libx11-dev libxext-dev libxrandr-dev libxcursor-dev "
                            "libxi-dev, or libwayland-dev libxkbcommon-dev wayland-protocols), or an installed SDL "
                            "3.2+ package with -DSONAR_SDL3_RAYS=OFF.")
    endif()
    if(NOT _sl_xtst_include)
        set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
    endif()
    if(NOT _sl_xss_include)
        set(SDL_X11_XSCRNSAVER OFF CACHE BOOL "" FORCE)
    endif()
endif()

message(STATUS "sonarlib: building SDL ${SONAR_SDL3_VERSION} from source")
include(FetchContent)
# Only the static library, and only the subsystems the backends use: video, dialogs (native file and folder pickers),
# rendering (which backs the window surface's vsync), GPU (src/gpu's sdlgpu backend), joysticks and gamepads, and
# audio (the audio module's device sink).
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
# sonarlib's package installs it beside sonarlib's static libraries, which link it (cmake/SonarInstall.cmake).
if(SONAR_INSTALL)
    set(SDL_INSTALL ON CACHE BOOL "" FORCE)
    set(SDL_DISABLE_INSTALL OFF CACHE BOOL "" FORCE)
else()
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    set(SDL_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
endif()
set(SDL_AUDIO ON CACHE BOOL "" FORCE)
set(SDL_GPU ON CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_DIALOG ON CACHE BOOL "" FORCE)
set(SDL_TRAY OFF CACHE BOOL "" FORCE)
set(SDL_POWER OFF CACHE BOOL "" FORCE)
set(SDL_SENSOR OFF CACHE BOOL "" FORCE)
set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
set(_sl_sdl3_patch)
file(GLOB _sl_sdl3_patches "${PROJECT_SOURCE_DIR}/third_party/sdl3/patches/*.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_sl_sdl3_patches})
set(_sl_sdl3_fixes ${_sl_sdl3_patches})
list(FILTER _sl_sdl3_fixes EXCLUDE REGEX "-rays-[^/]*$")
set(_sl_sdl3_kind rays)
set(_sl_sdl3_skip)
if(NOT SONAR_SDL3_RAYS)
    set(_sl_sdl3_kind fixes)
    set(_sl_sdl3_skip "-DSKIP=-rays-")
    set(_sl_sdl3_patches ${_sl_sdl3_fixes})
endif()
if(_sl_sdl3_patches)
    # Each set of patches has a tree of its own, so turning the rays off never builds them, and the tree is named by
    # its patches, so a changed patch is applied to a fresh tree instead of skipped on one patched before.
    find_package(Git REQUIRED)
    list(SORT _sl_sdl3_patches)
    set(_sl_sdl3_sums)
    foreach(_sl_sdl3_file IN LISTS _sl_sdl3_patches)
        file(SHA256 "${_sl_sdl3_file}" _sl_sdl3_sum)
        string(APPEND _sl_sdl3_sums "${_sl_sdl3_sum}")
    endforeach()
    string(SHA256 _sl_sdl3_id "${_sl_sdl3_sums}")
    string(SUBSTRING "${_sl_sdl3_id}" 0 12 _sl_sdl3_id)
    set(_sl_sdl3_patch
        SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/sdl3-${_sl_sdl3_kind}-${_sl_sdl3_id}-src"
        BINARY_DIR "${FETCHCONTENT_BASE_DIR}/sdl3-${_sl_sdl3_kind}-${_sl_sdl3_id}-build"
        SUBBUILD_DIR "${FETCHCONTENT_BASE_DIR}/sdl3-${_sl_sdl3_kind}-${_sl_sdl3_id}-subbuild"
        PATCH_COMMAND "${CMAKE_COMMAND}" "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
                      "-DPATCH_DIR=${PROJECT_SOURCE_DIR}/third_party/sdl3/patches" ${_sl_sdl3_skip}
                      -DSOURCE_DIR=<SOURCE_DIR> -P "${PROJECT_SOURCE_DIR}/cmake/SonarApplyPatches.cmake")
    if(SONAR_SDL3_RAYS)
        message(STATUS "sonarlib: SDL ${SONAR_SDL3_VERSION} with sonarlib's fixes and ray query patches")
    else()
        message(STATUS "sonarlib: SDL ${SONAR_SDL3_VERSION} with sonarlib's fixes")
    endif()
endif()
FetchContent_Declare(SDL3
    URL "https://github.com/libsdl-org/SDL/releases/download/release-${SONAR_SDL3_VERSION}/SDL3-${SONAR_SDL3_VERSION}.tar.gz"
    URL_HASH SHA256=${SONAR_SDL3_SHA256}
    ${_sl_sdl3_patch}
    # SDL's headers are system headers to sonarlib, so its warnings never fail sonarlib's -Werror build.
    SYSTEM)
FetchContent_MakeAvailable(SDL3)
set(SONAR_SDL3_TARGET SDL3::SDL3-static)
if(_sl_sdl3_fixes)
    set(SONAR_SDL3_FIXES ON)
endif()
if(_sl_sdl3_fixes MATCHES "-pipeline-cache\\.patch")
    set(SONAR_SDL3_PIPELINE_CACHE ON)
endif()
