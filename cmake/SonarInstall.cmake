# SPDX-License-Identifier: GPL-3.0-or-later
# Installs sonarlib as the CMake package sonarlib: find_package(sonarlib) provides sonar::sonar, the whole stable
# library, and its parts sonar::base, sonar::legacy, sonar::core, sonar::fmt_afs, sonar::fmt_card, sonar::fmt_disc,
# sonar::fmt_gx, sonar::fmt_prs, sonar::kit_avetcp, sonar::kit_card, sonar::kit_dolphin_os, sonar::kit_dolphin_sdk,
# sonar::kit_emu64, sonar::kit_jaudio, sonar::kit_jsys, sonar::kit_musyx, sonar::kit_ninja, sonar::kit_pad and
# sonar::kit_vi, with their C headers and the generated sonar/version.h. The GX front end, which only sonarlib's tests
# use, is not installed.
# A static build installs static libraries, so the private ones they link (the platform and GPU backends, the
# built-in shaders, basis_universal's transcoder and, with the overlay, RmlUi) install too, without headers, and the
# package finds SDL3 the way this build did. SDL built from source installs beside sonarlib (cmake/SonarSdl3.cmake).
# A shared build (SONAR_BUILD_SHARED) installs libsonar, which holds those, under the same target names, the AVE-TCP,
# Dolphin SDK and MusyX kits as static libraries on it, CodeWarrior's runtime (sonar_legacy_runtime) as a static
# library, and a pkg-config file, sonarlib.pc (cmake/SonarLibrary.cmake).
# With the tools built (SONAR_BUILD_TOOLS), the package's Tools component has the host tools a port's build and its
# players run, as sonar::sl-schema, sonar::sl-seam-audit, sonar::sl-disc, sonar::sl-card and sonar::sl-package, and
# cmake/SonarTools.cmake's functions, which run them; sonar::import, which a port's importer links, installs with them.
# The development tools and sonar_add_shaders are not part of the package.

include(CMakePackageConfigHelpers)
set(SONAR_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/sonarlib")

set(_sl_install_targets sonar_all sonar_base sonar_legacy sonar_legacy_runtime sonar_platform sonar_gpu sonar_core
    sonar_fmt_afs sonar_fmt_card sonar_fmt_disc sonar_fmt_gx sonar_fmt_prs sonar_fmt_rarc sonar_fmt_sfd sonar_fmt_yaz0)
get_property(_sl_reg_kit_targets GLOBAL PROPERTY SONAR_REGISTERED_KIT_TARGETS)
foreach(_sl_rkt IN LISTS _sl_reg_kit_targets)
    if(NOT _sl_rkt IN_LIST _sl_install_targets)
        list(APPEND _sl_install_targets "${_sl_rkt}")
    endif()
endforeach()
set_target_properties(sonar_base PROPERTIES EXPORT_NAME base)
set_target_properties(sonar_legacy PROPERTIES EXPORT_NAME legacy)
set_target_properties(sonar_legacy_runtime PROPERTIES EXPORT_NAME legacy_runtime)
set_target_properties(sonar_platform PROPERTIES EXPORT_NAME platform)
set_target_properties(sonar_gpu PROPERTIES EXPORT_NAME gpu)
set_target_properties(sonar_core PROPERTIES EXPORT_NAME core)
set_target_properties(sonar_fmt_afs PROPERTIES EXPORT_NAME fmt_afs)
set_target_properties(sonar_fmt_card PROPERTIES EXPORT_NAME fmt_card)
set_target_properties(sonar_fmt_disc PROPERTIES EXPORT_NAME fmt_disc)
set_target_properties(sonar_fmt_gx PROPERTIES EXPORT_NAME fmt_gx)
set_target_properties(sonar_fmt_prs PROPERTIES EXPORT_NAME fmt_prs)
set_target_properties(sonar_fmt_rarc PROPERTIES EXPORT_NAME fmt_rarc)
set_target_properties(sonar_fmt_sfd PROPERTIES EXPORT_NAME fmt_sfd)
set_target_properties(sonar_fmt_yaz0 PROPERTIES EXPORT_NAME fmt_yaz0)
if(TARGET sonar_basisu)
    set_target_properties(sonar_basisu PROPERTIES EXPORT_NAME basisu)
    list(APPEND _sl_install_targets sonar_basisu)
endif()
if(TARGET sonar_shaders)
    set_target_properties(sonar_shaders PROPERTIES EXPORT_NAME shaders)
    list(APPEND _sl_install_targets sonar_shaders)
endif()
if(TARGET sonar_material_ir)
    set_target_properties(sonar_material_ir PROPERTIES EXPORT_NAME material_ir)
    list(APPEND _sl_install_targets sonar_material_ir)
endif()
if(TARGET sonar_rmlui)
    set_target_properties(sonar_rmlui PROPERTIES EXPORT_NAME rmlui)
    list(APPEND _sl_install_targets sonar_rmlui)
    # FreeType built from source installs beside it (cmake/SonarRmlUi.cmake).
endif()

# The Tools component (sonarlibConfig.cmake.in). The programs are an export set of their own, with no link
# dependencies, so a cross build can take them from a host install of the same version.
if(SONAR_BUILD_TOOLS)
    set(_sl_tools sl-schema sl-seam-audit sl-disc sl-card sl-package)
    # The shared libraries they link, such as SDL built from source, install beside the package's.
    if(APPLE)
        set_target_properties(${_sl_tools} PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
    elseif(UNIX)
        set_target_properties(${_sl_tools} PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
    install(TARGETS ${_sl_tools} EXPORT sonarlibToolsTargets RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(EXPORT sonarlibToolsTargets NAMESPACE sonar:: DESTINATION "${SONAR_INSTALL_CMAKEDIR}")
    install(FILES "${PROJECT_SOURCE_DIR}/cmake/SonarTools.cmake" "${PROJECT_SOURCE_DIR}/tools/schema/dwarf_check.py"
        DESTINATION "${SONAR_INSTALL_CMAKEDIR}")
    set_target_properties(sonar_import PROPERTIES EXPORT_NAME import)
    list(APPEND _sl_install_targets sonar_import)
endif()
if(SONAR_BUILD_SHARED)
    # libsonar in place of the static libraries.
    set(_sl_install_targets sonar_shared sonar_shared_legacy sonar_legacy_runtime)
    get_property(_sl_reg_foreign_kits GLOBAL PROPERTY SONAR_REGISTERED_FOREIGN_KITS)
    list(REMOVE_DUPLICATES _sl_reg_foreign_kits)
    foreach(_sl_rfk IN LISTS _sl_reg_foreign_kits)
        if(TARGET sonar_shared_kit_${_sl_rfk})
            list(APPEND _sl_install_targets sonar_shared_kit_${_sl_rfk})
        endif()
    endforeach()
    foreach(module IN LISTS SONAR_LIBRARY_MODULES)
        list(APPEND _sl_install_targets sonar_shared_${module})
    endforeach()
endif()

install(TARGETS ${_sl_install_targets} EXPORT sonarlibTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(EXPORT sonarlibTargets NAMESPACE sonar:: DESTINATION "${SONAR_INSTALL_CMAKEDIR}")

# The public headers: core's, base's, the format modules', the kits' and, with the tools, sonar::import's. Only the C
# headers outside sonar/base/, which holds base's internals, and sonar/dev/, which holds the test and measurement
# tools' headers that the version promise does not cover.
foreach(dir IN LISTS SONAR_PUBLIC_HEADER_DIRS)
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/${dir}/" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.h" PATTERN "sonar/base" EXCLUDE PATTERN "sonar/dev" EXCLUDE)
endforeach()
get_property(_sl_ext_kit_hdrs GLOBAL PROPERTY SONAR_REGISTERED_KIT_HEADER_DIRS)
foreach(_sl_ehd IN LISTS _sl_ext_kit_hdrs)
    file(RELATIVE_PATH _sl_rel "${PROJECT_SOURCE_DIR}" "${_sl_ehd}")
    if(_sl_rel MATCHES "^\\.\\.")
        install(DIRECTORY "${_sl_ehd}/" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
            FILES_MATCHING PATTERN "*.h")
    endif()
endforeach()
install(FILES "${SONAR_GENERATED_INCLUDE_DIR}/sonar/version.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/sonar")
if(TARGET sonar_rmlui)
    # The overlay's fonts' licenses, which their OFL and ISC terms ask to go with them.
    install(FILES "${PROJECT_SOURCE_DIR}/third_party/fonts/figtree/OFL.txt"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/sonarlib/fonts/figtree")
    install(FILES "${PROJECT_SOURCE_DIR}/third_party/fonts/jetbrains-mono/OFL.txt"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/sonarlib/fonts/jetbrains-mono")
    install(FILES "${PROJECT_SOURCE_DIR}/third_party/fonts/lucide/LICENSE"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/sonarlib/fonts/lucide")
endif()

# basis_universal's license and notice, which Apache 2.0 asks to go with its object code.
install(FILES "${PROJECT_SOURCE_DIR}/third_party/basisu/LICENSE" "${PROJECT_SOURCE_DIR}/third_party/basisu/NOTICE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/sonarlib/basisu")

# libsonar links them itself, so a shared build's package finds neither.
if(SONAR_WITH_SDL3 AND NOT SONAR_BUILD_SHARED)
    set(SONAR_PACKAGE_SDL3 "${SONAR_SDL3_TARGET}")
else()
    set(SONAR_PACKAGE_SDL3 "")
endif()
# FreeType, which RmlUi links: found again the way this build found it, or the copy built from source and installed
# here.
if(TARGET sonar_rmlui AND NOT SONAR_BUILD_SHARED)
    set(SONAR_PACKAGE_FREETYPE ON)
else()
    set(SONAR_PACKAGE_FREETYPE OFF)
endif()
# FFmpeg, which formats/sfd optionally links in a static build.
if(SONAR_SFD_FFMPEG_FOUND AND NOT SONAR_BUILD_SHARED)
    set(SONAR_PACKAGE_FFMPEG ON)
else()
    set(SONAR_PACKAGE_FFMPEG OFF)
endif()
# libarchive, which core optionally links in a static build for archive extraction.
if(SONAR_CORE_LIBARCHIVE_FOUND AND NOT SONAR_BUILD_SHARED)
    set(SONAR_PACKAGE_LIBARCHIVE ON)
else()
    set(SONAR_PACKAGE_LIBARCHIVE OFF)
endif()
configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/sonarlibConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/sonarlibConfig.cmake" INSTALL_DESTINATION "${SONAR_INSTALL_CMAKEDIR}")
# The rule sl_init applies (sonar.h): before 1.0 only the same minor version is compatible, from 1.0 the same major.
if(sonarlib_VERSION_MAJOR EQUAL 0)
    set(_sl_compatibility SameMinorVersion)
else()
    set(_sl_compatibility SameMajorVersion)
endif()
write_basic_package_version_file("${PROJECT_BINARY_DIR}/sonarlibConfigVersion.cmake"
    VERSION "${sonarlib_VERSION}" COMPATIBILITY ${_sl_compatibility})
install(FILES "${PROJECT_BINARY_DIR}/sonarlibConfig.cmake" "${PROJECT_BINARY_DIR}/sonarlibConfigVersion.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/SonarKit.cmake" "${PROJECT_SOURCE_DIR}/cmake/scripts/check_no_gx.cmake"
    DESTINATION "${SONAR_INSTALL_CMAKEDIR}")

# pkg-config's sonarlib.pc, for builds without CMake: libsonar and its headers, found relative to the file itself, so
# the install can move. A shared build only: the static libraries' own dependencies are CMake's to find.
if(SONAR_BUILD_SHARED)
    set(_sl_pcdir "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" OR IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(SONAR_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(SONAR_PC_LIBDIR "${CMAKE_INSTALL_FULL_LIBDIR}")
        set(SONAR_PC_INCLUDEDIR "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
    else()
        file(RELATIVE_PATH _sl_up "/prefix/${_sl_pcdir}" "/prefix")
        string(REGEX REPLACE "/$" "" _sl_up "${_sl_up}")
        set(SONAR_PC_PREFIX "\${pcfiledir}/${_sl_up}")
        set(SONAR_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
        set(SONAR_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    configure_file("${PROJECT_SOURCE_DIR}/cmake/sonarlib.pc.in" "${PROJECT_BINARY_DIR}/sonarlib.pc" @ONLY)
    install(FILES "${PROJECT_BINARY_DIR}/sonarlib.pc" DESTINATION "${_sl_pcdir}")
endif()
