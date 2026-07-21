cmake_minimum_required(VERSION 3.24)
project(mGFX
    VERSION 0.1.0
    DESCRIPTION "Compact, modern, educational PBR rendering library"
    LANGUAGES CXX
)

# ─────────────────────────────────────────────────────────────────────────────
# Standards
#
# C++23 chosen for: deducing this, std::expected, std::print, ranges/views,
# constexpr <cmath>. We use them for ergonomic error handling in backend
# code and for terse pipeline expressions in the render-graph layer.
# ─────────────────────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ─────────────────────────────────────────────────────────────────────────────
# Options
#
# Standalone-only-first: phase 0 ships math + pbr (no Vulkan). Phase 2 ships
# a standalone GLFW window + Vulkan 1.3. XR is deliberately out of scope for
# the first runnable; the backend interface keeps it possible without making
# it a dependency of the math/pbr layers.
# ─────────────────────────────────────────────────────────────────────────────
option(MGFX_BUILD_TESTS    "Build mGFX invariant tests"         ON)
option(MGFX_BUILD_DEMO     "Build mGFX standalone demo"         ON)
option(MGFX_BUILD_BACKEND  "Build the Vulkan 1.3 backend layer" ON)
option(MGFX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# OpenUSD is auto-detected. Set MGFX_USE_USD=OFF to force-disable even when
# a usable install is present (useful for CI jobs that don't need USD support
# or for trimming compile time when only GLB assets matter).
option(MGFX_USE_USD        "Enable USD/USDZ asset loader if OpenUSD is found" ON)
option(MGFX_ENABLE_XR      "Enable OpenXR integration (Phase 4)" OFF)

# Demo implies backend — you can't show a window without it.
if(MGFX_BUILD_DEMO AND NOT MGFX_BUILD_BACKEND)
    message(STATUS "mGFX: enabling MGFX_BUILD_BACKEND because MGFX_BUILD_DEMO is ON")
    set(MGFX_BUILD_BACKEND ON CACHE BOOL "Build the Vulkan 1.3 backend layer" FORCE)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Dependencies — fetched, vendored, self-contained
#
# GLM is the math substrate (vec/mat/quat). We do not roll our own primitives
# anymore; the educational value lives in *how* we use them (TBN frames,
# projection Y-flip, BRDF lobes), not in re-implementing dot-product.
# Phase 2+ will add VMA, spirv-reflect, GLFW the same way.
# ─────────────────────────────────────────────────────────────────────────────
include(FetchContent)
set(FETCHCONTENT_QUIET FALSE)

FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.1
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(glm)

# stb (single-header collection) — we use stb_truetype.h for the Phase 3.3
# glyph atlas baker. Fetched at configure time and exposed as an INTERFACE
# include directory (no library: stb is header-only and the implementation
# lives in src/vk/Font.cpp behind STB_TRUETYPE_IMPLEMENTATION + STBTT_STATIC).
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(stb)

# tinygltf — single-header glTF 2.0 parser. Phase 2 of the asset pipeline.
# We use the *header* + ship our own .cpp that #defines TINYGLTF_IMPLEMENTATION
# in exactly one TU (GLTFLoader.cpp). tinygltf bundles stb_image.h and
# json.hpp inside its source tree — we let it use those bundled copies so
# we don't fight version drift with the standalone stb fetch above.
FetchContent_Declare(
    tinygltf
    GIT_REPOSITORY https://github.com/syoyo/tinygltf.git
    GIT_TAG        v2.9.3
    GIT_SHALLOW    TRUE
)
# Don't auto-add tinygltf as a CMake target (it builds loaders/tests we
# don't want); we just want its source dir for #include.
set(TINYGLTF_HEADER_ONLY        ON  CACHE INTERNAL "")
set(TINYGLTF_INSTALL            OFF CACHE INTERNAL "")
set(TINYGLTF_BUILD_LOADER_EXAMPLE OFF CACHE INTERNAL "")
set(TINYGLTF_BUILD_GL_EXAMPLES    OFF CACHE INTERNAL "")
set(TINYGLTF_BUILD_VALIDATOR_EXAMPLE OFF CACHE INTERNAL "")
set(TINYGLTF_BUILD_BUILDER_EXAMPLE OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(tinygltf)

# ─────────────────────────────────────────────────────────────────────────────
# Layer 0 + 1 — math + pbr (mostly header-only; no Vulkan dependency)
# ─────────────────────────────────────────────────────────────────────────────
add_library(mgfx_core STATIC
    src/pbr/MaterialPack.cpp
    src/pbr/BRDF.cpp
    src/pbr/Tonemap.cpp
    src/pbr/Light.cpp
    src/pbr/RenderSchemaValidator.cpp
    src/pbr/Weather.cpp
    # Phase 3.8 — temporally-amortized environment IBL bake scheduler.
    # Pure pbr-layer planning component (no Vulkan); decomposes the
    # cube bake into tile-sized work units for cross-frame distribution.
    src/pbr/IBLBakeScheduler.cpp
    # Phase 3.8 — per-frame cadence shaper over IBLBakeScheduler. Owns
    # the Cold/Warm/Idle phase machine + cold-start escalation safety
    # net so the renderer never sits without IBL on boot. Pure pbr —
    # no Vulkan; the future Engine_IBL.cpp per-frame ticker calls into
    # this driver instead of constructing a one-shot scheduler.
    src/pbr/IBLBakeDriver.cpp
    # Phase 3.8 — deterministic time-of-day → Atmosphere driver. Pure
    # pbr-layer keyframe interpolator; produces the upstream signal that
    # exercises IBLBakeScheduler's soft/hard drift policy under realistic
    # animated-sky motion.
    src/pbr/TimeOfDay.cpp
    # Flexible N-keyframe SkySchedule (post-3.8). Strict superset of
    # TimeOfDayConfig's expressive range; produces an Atmosphere snapshot
    # the same way TimeOfDay does, so it slots into the same downstream
    # IBLBakeScheduler / Engine::setAtmosphere wiring without ceremony.
    src/pbr/SkySchedule.cpp
    # Transient atmospheric events (lightning, eclipse, meteor shower,
    # sandstorm). Bounded fade-in / peak-hold / fade-out envelope over an
    # Atmosphere snapshot, layered orthogonally on top of any SkySchedule
    # via blendAtmosphere. P1-sentinel outside-window pass-through.
    src/pbr/SkyEvent.cpp
    # Stateful sky authority (P3: Authority → Snapshot → GPU). Owns the
    # clock, the base SkySchedule, and the transient SkyEvent queue.
    # tick(dt) → current() → engine.setAtmosphere() is the integration loop.
    src/pbr/SkyDriver.cpp
    # N-keyframe camera path schedule — the camera-domain analogue of
    # SkySchedule. Sequences CameraPose snapshots via blendCameras()
    # (lerp on positions, slerpUnit on up vectors). TimelineDriver<T>
    # compatible via cycleSpan(). Built-in presets: orbitDolly +
    # establisherPushIn. Pure pbr/ layer (P2) — no Vulkan, no engine.
    src/pbr/CameraSchedule.cpp
    # N-keyframe color-grade timeline — the look-domain analogue of
    # SkySchedule/CameraSchedule. Sequences ColorGrade snapshots (ASC-CDL +
    # exposure + tonemap) via blendColorGrades(); sampling delegates to the
    # shared detail::sampleKeyframes (KeyframeSampler.h). TimelineDriver<T>
    # compatible; fields map 1:1 onto PostProcessConfig::colorGrading*. It is
    # the fourth CinematicShot axis (the look). Pure pbr/ layer (P2).
    src/pbr/ColorGradeSchedule.cpp
    src/RenderQuality.cpp
    src/core/TaskGraph.cpp
)
add_library(mGFX::core ALIAS mgfx_core)

target_include_directories(mgfx_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(mgfx_core PUBLIC glm::glm)

# GLM behaviour:
#   GLM_FORCE_DEPTH_ZERO_TO_ONE   — Vulkan clip-space [0,1] (not GL's [-1,1])
#   GLM_FORCE_RADIANS             — radians everywhere; no degree confusion
#   GLM_ENABLE_EXPERIMENTAL       — quaternion ⇄ matrix conversions live there
target_compile_definitions(mgfx_core PUBLIC
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_FORCE_RADIANS
    GLM_ENABLE_EXPERIMENTAL
)

target_compile_features(mgfx_core PUBLIC cxx_std_23)

if(MSVC)
    target_compile_options(mgfx_core PRIVATE /W4 /permissive-)
    if(MGFX_WARNINGS_AS_ERRORS)
        target_compile_options(mgfx_core PRIVATE /WX)
    endif()
else()
    target_compile_options(mgfx_core PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        -Wnon-virtual-dtor -Woverloaded-virtual -Wno-unused-parameter
    )
    if(MGFX_WARNINGS_AS_ERRORS)
        target_compile_options(mgfx_core PRIVATE -Werror)
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 — Asset / scene pipeline (mgfx::scene::*)
#
# Pure CPU-side: loaders produce a `Scene` (vector<MeshData> + materials +
# textures + lights + atmosphere). NO Vulkan. Sits between the math/pbr
# core and the Vulkan backend so loaders can be unit-tested without a
# physical device.
#
# Phase 1: foundation (Scene + ILoader + UniversalAssetLoader + the four
# support modules). Phase 2 adds GLTFLoader (vendored tinygltf).
# Phase 3 adds USDLoader (find_package(pxr) at /opt/openusd, default-ON).
# ─────────────────────────────────────────────────────────────────────────────
# ─── OpenUSD optional detection (Phase 4 — USD/USDZ asset loader) ───────────
# OpenUSD ships a CMake config at /opt/openusd/lib/cmake/pxr (the standard
# install prefix the project's docu/assetsInfo-USD-GLB-GLTF.txt documents).
# We probe with `find_package(pxr CONFIG QUIET)` so an absent install
# degrades gracefully — `MGFX_HAS_USD` then stays undefined and the
# USD loader compiles to a stub.
set(MGFX_HAS_USD OFF)
if(MGFX_USE_USD)
    # Pixar's CMake config installs at the prefix root; let the user point
    # CMAKE_PREFIX_PATH or pxr_DIR at it. Default to /opt/openusd if
    # neither is set, matching the project's install convention.
    if(NOT pxr_DIR AND NOT DEFINED ENV{pxr_DIR})
        set(pxr_DIR "/opt/openusd" CACHE PATH "OpenUSD install prefix")
    endif()
    find_package(pxr CONFIG QUIET)
    if(pxr_FOUND)
        set(MGFX_HAS_USD ON)
        message(STATUS "mGFX: OpenUSD found at ${pxr_DIR} — USD/USDZ loader enabled")
    else()
        message(STATUS "mGFX: OpenUSD not found — USD/USDZ loader disabled "
                       "(set pxr_DIR to enable, e.g. -Dpxr_DIR=/opt/openusd)")
    endif()
endif()

set(MGFX_SCENE_SOURCES
    src/scene/UniversalAssetLoader.cpp
    src/scene/AssetCapabilityGate.cpp
    src/scene/AssetValidation.cpp
    src/scene/GeometryProcessing.cpp
    src/scene/BoundaryDropLogger.cpp
    # Phase 4 — texture decode helper. Lives in mgfx_scene because that's
    # where stb_image's IMPLEMENTATION symbols live (via tinygltf inside
    # GLTFLoader.cpp). Engine_Scene.cpp in mgfx_vk calls into this.
    src/scene/TextureDecode.cpp
    src/scene/Director.cpp
    # Phase 4.opt — asset-inspection helpers (auto-orient + AABB fit
    # ported from the legacy AssetGridShowcaseSystem). Pure CPU code,
    # depends only on Scene + GLM math.
    src/scene/asset_inspect/AutoFit.cpp
    # Phase 2: glTF + GLB. TINYGLTF_IMPLEMENTATION is defined inside this TU
    # exactly once (single-TU rule — see file header).
    src/scene/gltf/GLTFLoader.cpp
    
    # Phase 7: Host-side skeletal animation component
    src/scene/Animator.cpp
)
if(MGFX_HAS_USD)
    list(APPEND MGFX_SCENE_SOURCES
        src/scene/usd/USDLoader.cpp
        src/scene/usd/USDMeshUploader.cpp
        src/scene/usd/USDMaterialExtractor.cpp
        src/scene/usd/USDLightExtractor.cpp
    )
endif()

add_library(mgfx_scene STATIC ${MGFX_SCENE_SOURCES})
add_library(mGFX::scene ALIAS mgfx_scene)

target_include_directories(mgfx_scene PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_include_directories(mgfx_scene PRIVATE
    $<BUILD_INTERFACE:${tinygltf_SOURCE_DIR}>
)
target_link_libraries(mgfx_scene PUBLIC mGFX::core)
target_compile_features(mgfx_scene PUBLIC cxx_std_23)

if(MGFX_HAS_USD)
    target_compile_definitions(mgfx_scene PUBLIC MGFX_HAS_USD=1)
    # The Pixar CMake config exports per-library targets (usd, sdf, tf,
    # usdGeom, usdShade, usdLux, ar). Link the minimum surface our
    # one-shot loader actually uses.
    target_link_libraries(mgfx_scene PUBLIC
        usd sdf tf usdGeom usdShade usdLux ar
    )
endif()

if(MSVC)
    target_compile_options(mgfx_scene PRIVATE /W4 /permissive-)
    if(MGFX_WARNINGS_AS_ERRORS)
        target_compile_options(mgfx_scene PRIVATE /WX)
    endif()
else()
    target_compile_options(mgfx_scene PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow
        -Wnon-virtual-dtor -Woverloaded-virtual -Wno-unused-parameter
    )
    if(MGFX_WARNINGS_AS_ERRORS)
        target_compile_options(mgfx_scene PRIVATE -Werror)
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Layer 3 — Vulkan 1.3 backend (mgfx::vk::*)
#
# Headers:    include/mgfx/vk/{Context,Window,Swapchain,Buffer,Image,Pipeline,
#                              DescriptorBuilder,FrameLoop,Mesh}.h
# Sources:    src/vk/*.cpp
#
# We require Vulkan 1.3 at find time. The 1.3 features we lean on:
#   - dynamic rendering (no render passes / framebuffers)
#   - synchronization2 (vkCmdPipelineBarrier2 with VkDependencyInfo)
#   - timeline semaphores
#   - descriptor indexing (set 1 textures)
#   - bufferDeviceAddress (VMA suballocation)
# ─────────────────────────────────────────────────────────────────────────────
if(MGFX_BUILD_BACKEND)
    find_package(Vulkan 1.3 REQUIRED)
    # GLFW is the desktop window host only. On Android the platform window is
    # AndroidWindow.cpp + the NDK's native_app_glue (wired below), so GLFW is
    # neither found nor linked there.
    if(NOT ANDROID)
        find_package(glfw3 3.3 REQUIRED)
    endif()

    # SPIRV-Reflect — reflect a compiled .spv into descriptor-set-layout
    # bindings, so a pass derives its VkDescriptorSetLayout from the shader
    # instead of hand-maintaining a binding table that silently drifts from
    # the GLSL. Static lib only (no CLI/tests/examples); pinned to a commit
    # for reproducibility. Linked PRIVATE so its C sources stay out of our
    # -Werror build.
    FetchContent_Declare(
        spirv_reflect
        GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Reflect.git
        GIT_TAG        9137a7e529e4e911a4dbd63f1ce71e4b3e8f4cfc  # HEAD @ 2026-07-11
    )
    set(SPIRV_REFLECT_EXECUTABLE  OFF CACHE INTERNAL "")
    set(SPIRV_REFLECT_STATIC_LIB  ON  CACHE INTERNAL "")
    set(SPIRV_REFLECT_BUILD_TESTS OFF CACHE INTERNAL "")
    set(SPIRV_REFLECT_EXAMPLES    OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(spirv_reflect)

    add_library(mgfx_vk STATIC
        src/vk/Common.cpp
        src/vk/ShaderReflect.cpp
        src/vk/Window.cpp
        src/vk/AndroidWindow.cpp
        src/vk/Context.cpp
        src/vk/XRContext.cpp
        src/vk/Swapchain.cpp
        src/vk/XRSwapchain.cpp
        src/vk/FrameLoop.cpp
        src/vk/Buffer.cpp
        src/vk/Mesh.cpp
        src/vk/Pipeline.cpp
        src/vk/Descriptor.cpp
        src/vk/Image.cpp
        src/vk/Font.cpp
        src/vk/RenderGraph.cpp
        # Engine façade is split per render-pass owner so each TU stays
        # below the ~2k-LOC navigation ceiling. All five .cpp share the
        # same Engine class declared in include/mgfx/Engine.h; helpers
        # they have in common live in src/EnginePrivate.h.
        src/Engine.cpp
        src/ViewOrchestrator.cpp
        src/FrameOrchestrator.cpp
        src/Drawable.cpp
        src/DrawQueue.cpp
        src/MaterialLibrary.cpp
        src/TextureLoader.cpp
        src/MeshPass.cpp
        src/PostProcessPass.cpp
        src/PostProcessPipeline.cpp
        src/AutoExposurePass.cpp
        src/HDRPass.cpp
        src/BloomPass.cpp
        src/ShadowPass.cpp
        src/TAAPass.cpp
        src/MotionBlurPass.cpp
        src/IBLPass.cpp
        src/TextPass.cpp
        # Phase 4 — asset adoption seam. Lives next to its Engine sibling
        # TUs so it shares the same out-of-line Engine class declaration.
        src/ScenePass.cpp
        src/Engine_Scene.cpp
        src/CullingPass.cpp
        src/SkinningPass.cpp
        src/HZBPass.cpp
        src/LightCullingPass.cpp
        src/VolumetricFogPass.cpp
        src/SSCSPass.cpp
        src/SSSRPass.cpp
        src/VRSPass.cpp
        src/vk/AsyncUploader.cpp
    )
    add_library(mGFX::vk ALIAS mgfx_vk)

    target_include_directories(mgfx_vk PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    # stb is a header-only collection — only Font.cpp pulls stb_truetype.h
    # (and only one TU defines STB_TRUETYPE_IMPLEMENTATION), so PRIVATE
    # include is enough; downstream targets never see stb directly.
    target_include_directories(mgfx_vk PRIVATE
        $<BUILD_INTERFACE:${stb_SOURCE_DIR}>
    )

    target_link_libraries(mgfx_vk PUBLIC
        mGFX::core
        mGFX::scene
        Vulkan::Vulkan
    )

    # SPIRV-Reflect: PRIVATE — only ShaderReflect.cpp uses it, and the header
    # must not leak to downstream targets. Include dir is exported by the
    # spirv-reflect-static target.
    target_link_libraries(mgfx_vk PRIVATE spirv-reflect-static)

    # Platform windowing host. The surface/lifecycle seam
    # (Context::CreateInfo.surfaceFactory + callbacks) is identical on both;
    # Window.cpp (#ifndef ANDROID) and AndroidWindow.cpp (#ifdef ANDROID) pick
    # themselves at compile time. Only the linked host libraries differ.
    if(ANDROID)
        # native_app_glue ships inside the NDK; compile it as a static lib and
        # expose its header so AndroidWindow.cpp finds <android_native_app_glue.h>.
        add_library(mgfx_android_glue STATIC
            ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c)
        target_include_directories(mgfx_android_glue PUBLIC
            ${ANDROID_NDK}/sources/android/native_app_glue)
        target_link_libraries(mgfx_vk PUBLIC mgfx_android_glue android log)
    else()
        target_link_libraries(mgfx_vk PUBLIC glfw)
    endif()

    if(MGFX_ENABLE_XR)
        find_package(OpenXR REQUIRED)
        target_link_libraries(mgfx_vk PUBLIC OpenXR::openxr_loader)
        target_compile_definitions(mgfx_vk PUBLIC MGFX_ENABLE_XR=1)
    endif()

    target_compile_features(mgfx_vk PUBLIC cxx_std_23)

    if(MSVC)
        target_compile_options(mgfx_vk PRIVATE /W4 /permissive-)
        if(MGFX_WARNINGS_AS_ERRORS)
            target_compile_options(mgfx_vk PRIVATE /WX)
        endif()
    else()
        target_compile_options(mgfx_vk PRIVATE
            -Wall -Wextra -Wpedantic -Wshadow
            -Wnon-virtual-dtor -Woverloaded-virtual -Wno-unused-parameter
        )
        if(MGFX_WARNINGS_AS_ERRORS)
            target_compile_options(mgfx_vk PRIVATE -Werror)
        endif()
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Shader compilation — GLSL → SPIR-V via glslc at build time.
#
# We compile every shaders/*.{vert,frag,comp} to ${CMAKE_CURRENT_BINARY_DIR}
# /shaders/<name>.<ext>.spv. Demos depend on the `mgfx_shaders` target, so a
# `cmake --build` always re-cooks shaders that changed.
#
# Demo binaries cd into the build dir before running, so they find the .spv
# at relative path `shaders/<name>.<ext>.spv`.
# ─────────────────────────────────────────────────────────────────────────────
if(MGFX_BUILD_BACKEND)
    if(NOT Vulkan_GLSLC_EXECUTABLE)
        message(FATAL_ERROR "mGFX backend requires glslc (Vulkan_GLSLC_EXECUTABLE)")
    endif()

    file(GLOB MGFX_SHADER_SRCS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")

    # Shared GLSL libraries living under shaders/lib/ — included via
    # `#include "lib/<name>.glsl"` from any top-level shader. We never
    # compile these standalone (they declare no entry point), but we do
    # need glslc's include search to find them and the per-shader DEPENDS
    # list to re-cook SPV when a shared lib changes.
    file(GLOB MGFX_SHADER_LIBS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/lib/*.glsl")

    set(MGFX_SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY ${MGFX_SHADER_BIN_DIR})

    set(MGFX_SHADER_SPVS "")
    foreach(_src ${MGFX_SHADER_SRCS})
        get_filename_component(_name ${_src} NAME)
        set(_spv "${MGFX_SHADER_BIN_DIR}/${_name}.spv")

        # Base compile — every shader always produces its canonical <name>.spv
        # with no extra defines (matching the shader's own #ifndef defaults).
        add_custom_command(
            OUTPUT  ${_spv}
            COMMAND ${Vulkan_GLSLC_EXECUTABLE} -O --target-env=vulkan1.3
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    ${_src} -o ${_spv}
            DEPENDS ${_src} ${MGFX_SHADER_LIBS}
            COMMENT "glslc ${_name}"
            VERBATIM
        )
        list(APPEND MGFX_SHADER_SPVS ${_spv})

        # Build variants — each `//!variant NAME=VAL [NAME2=VAL2 ...]` line in
        # the shader source asks for one extra .spv compiled with those -D
        # defines. The output name is deterministic and MUST match
        # vk::shaderVariantPath(): sort the "NAME=VAL" tokens, then append
        # ".NAME_VAL" per token. Shaders with no directive cost nothing.
        file(STRINGS ${_src} _variant_lines REGEX "^//!variant ")
        foreach(_vline ${_variant_lines})
            string(REGEX REPLACE "^//!variant[ \t]+" "" _defs "${_vline}")
            string(STRIP "${_defs}" _defs)
            separate_arguments(_deftokens UNIX_COMMAND "${_defs}")
            list(SORT _deftokens)  # lexicographic on the full NAME=VAL token
            set(_dargs "")
            set(_suffix "")
            foreach(_tok ${_deftokens})
                list(APPEND _dargs "-D${_tok}")
                string(REPLACE "=" "_" _san "${_tok}")
                string(APPEND _suffix ".${_san}")
            endforeach()
            set(_vspv "${MGFX_SHADER_BIN_DIR}/${_name}${_suffix}.spv")
            add_custom_command(
                OUTPUT  ${_vspv}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -O --target-env=vulkan1.3
                        ${_dargs}
                        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                        ${_src} -o ${_vspv}
                DEPENDS ${_src} ${MGFX_SHADER_LIBS}
                COMMENT "glslc ${_name} [variant${_suffix}]"
                VERBATIM
            )
            list(APPEND MGFX_SHADER_SPVS ${_vspv})
        endforeach()
    endforeach()

    add_custom_target(mgfx_shaders DEPENDS ${MGFX_SHADER_SPVS}
                       SOURCES ${MGFX_SHADER_SRCS} ${MGFX_SHADER_LIBS})
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Demos — standalone executables exercising the backend
# ─────────────────────────────────────────────────────────────────────────────
if(MGFX_BUILD_DEMO)
    add_executable(mgfx_demo_window demo/window/main.cpp)
    target_link_libraries(mgfx_demo_window PRIVATE mGFX::vk)
    add_dependencies(mgfx_demo_window mgfx_shaders)

    add_executable(mgfx_demo_cube demo/cube/main.cpp)
    target_link_libraries(mgfx_demo_cube PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_cube PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_cube mgfx_shaders)

    add_executable(mgfx_demo_spheres demo/spheres/main.cpp)
    target_link_libraries(mgfx_demo_spheres PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_spheres PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders/"
    )
    add_dependencies(mgfx_demo_spheres mgfx_shaders)

    add_executable(mgfx_demo_hologram_showcase demo/hologram_showcase/main.cpp)
    target_link_libraries(mgfx_demo_hologram_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_hologram_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders/"
    )
    add_dependencies(mgfx_demo_hologram_showcase mgfx_shaders)

    add_executable(mgfx_demo_engine_minimal demo/engine_minimal/main.cpp)
    target_link_libraries(mgfx_demo_engine_minimal PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_engine_minimal PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_engine_minimal mgfx_shaders)

    add_executable(mgfx_demo_texture_loader demo/texture_loader_demo/main.cpp)
    target_link_libraries(mgfx_demo_texture_loader PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_texture_loader PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/"
    )
    add_dependencies(mgfx_demo_texture_loader mgfx_shaders)

    # Phase 3.9+ — LightRigTimeline driver demo. Same minimal scene as
    # engine_minimal, but lights come from a 4-keyframe day-arc installed
    # via Engine::setLightRigTimeline + advanceLightRigTime.
    add_executable(mgfx_demo_light_rig_timeline demo/light_rig_timeline/main.cpp)
    target_link_libraries(mgfx_demo_light_rig_timeline PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_light_rig_timeline PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_light_rig_timeline mgfx_shaders)

    # Phase 3.0 slice D — bloom + translucent glass eyeball test.
    # Static scene with 3 emissive spheres, 1 reference, 1 glass front;
    # exists to validate the bloom mip chain + translucent bucket together.
    add_executable(mgfx_demo_bloom_glass demo/bloom_glass/main.cpp)
    target_link_libraries(mgfx_demo_bloom_glass PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_bloom_glass PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_bloom_glass mgfx_shaders)

    # Phase 3.3 — text_hud demo. Spinning cube + live FPS counter rendered
    # via the new Engine::drawText overlay. Uses the system DejaVuSansMono
    # font on Linux by default; override with MGFX_DEMO_FONT_PATH at
    # configure time if a different font is preferred.
    if(NOT DEFINED MGFX_DEMO_FONT_PATH)
        set(MGFX_DEMO_FONT_PATH "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
            CACHE STRING "TTF path the text_hud demo bakes into its glyph atlas")
    endif()
    add_executable(mgfx_demo_text_hud demo/text_hud/main.cpp)
    target_link_libraries(mgfx_demo_text_hud PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_text_hud PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_text_hud mgfx_shaders)

    # AAA-style render-quality toggle demo. Same scene at any tier
    # (--quality=basic|standard|high|ultra) or with per-feature overrides
    # (--no-bloom, --no-shadows, --no-translucent, --no-tonemap, --ao,
    # --ssr, --volumetric, --refraction, …). Demonstrates the canonical
    # "set tier, parse argv, hand to Engine" flow.
    add_executable(mgfx_demo_quality_tiers demo/quality_tiers/main.cpp)
    target_link_libraries(mgfx_demo_quality_tiers PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_quality_tiers PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_quality_tiers mgfx_shaders)

    # 4×4 procedural-material grid. Engine-built meshes (sphere/cube/cylinder/
    # bottle), host-authored materials, no asset loading. Rows escalate in
    # render-feature dependency: opaque PBR → metals → translucent → IoR
    # refraction + emissive bloom — so `--quality=basic|standard|high|ultra`
    # produces a visibly different number of lit cells. The intended
    # observation surface for the AAA-toggle architecture in RenderQuality.h.
    add_executable(mgfx_demo_procedural_grid demo/procedural_grid/main.cpp)
    target_link_libraries(mgfx_demo_procedural_grid PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_procedural_grid PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_procedural_grid mgfx_shaders)

    # Procedural Test Grid — streamlined, asset-free Engine render flow.
    # The 4x4 material corpus lives in pbr::procedural_grid so the demo is
    # mostly the canonical program sequence: create Engine, create built-in
    # meshes, register internal materials, draw opaque then translucent cells.
    # Includes a structured opaque backdrop so glass/ice/water refraction has
    # visible content to bend.
    add_executable(mgfx_demo_procedural_material_grid demo/procedural_material_grid/main.cpp)
    target_link_libraries(mgfx_demo_procedural_material_grid PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_procedural_material_grid PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_procedural_material_grid mgfx_shaders)

    # 4×4 translucent / transmissive material grid — sibling to
    # procedural_grid, all sixteen cells dedicated to KHR_materials_transmission
    # phenomena. Row 0 alpha-blend baseline, row 1 pure IoR (cubes, varying ior),
    # row 2 IoR + Beer-Lambert volume tint (spheres, varying attenuationColor),
    # row 3 real-world named showcase (ice cube / water bottle / crystal
    # prism / frosted lantern). Plants a striped opaque backdrop + ground
    # plane so refraction has structured content to bend. Defaults to
    # `--quality=ultra` so the refraction gate is on out of the box.
    add_executable(mgfx_demo_translucent_grid demo/translucent_grid/main.cpp)
    target_link_libraries(mgfx_demo_translucent_grid PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_translucent_grid PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_executable(mgfx_demo_postfx_showcase demo/postfx_showcase/main.cpp)
    target_link_libraries(mgfx_demo_postfx_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_postfx_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_postfx_showcase mgfx_shaders)

    add_executable(mgfx_demo_night_vision_showcase demo/night_vision_showcase/main.cpp)
    target_link_libraries(mgfx_demo_night_vision_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_night_vision_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${PROJECT_SOURCE_DIR}/assets/Roboto-Medium.ttf")
    add_dependencies(mgfx_demo_night_vision_showcase mgfx_shaders)

    add_executable(mgfx_demo_speed_lines_showcase demo/speed_lines_showcase/main.cpp)
    target_link_libraries(mgfx_demo_speed_lines_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_speed_lines_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${PROJECT_SOURCE_DIR}/assets/Roboto-Medium.ttf")
    add_dependencies(mgfx_demo_speed_lines_showcase mgfx_shaders)

    add_executable(mgfx_demo_retro_showcase demo/retro_showcase/main.cpp)
    target_link_libraries(mgfx_demo_retro_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_retro_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_retro_showcase mgfx_shaders)

    add_executable(mgfx_demo_film_burn_showcase demo/film_burn_showcase/main.cpp)
    target_link_libraries(mgfx_demo_film_burn_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_film_burn_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_film_burn_showcase mgfx_shaders)

    add_executable(mgfx_demo_blueprint_showcase demo/blueprint_showcase/main.cpp)
    target_link_libraries(mgfx_demo_blueprint_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_blueprint_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_blueprint_showcase mgfx_shaders)

    add_executable(mgfx_demo_dithering_showcase demo/dithering_showcase/main.cpp)
    target_link_libraries(mgfx_demo_dithering_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_dithering_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_dithering_showcase mgfx_shaders)

    add_executable(mgfx_demo_thermal_vision_showcase demo/thermal_vision_showcase/main.cpp)
    target_link_libraries(mgfx_demo_thermal_vision_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_thermal_vision_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_thermal_vision_showcase mgfx_shaders)

    add_executable(mgfx_demo_scanner_vision_showcase demo/scanner_vision_showcase/main.cpp)
    target_link_libraries(mgfx_demo_scanner_vision_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_scanner_vision_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_scanner_vision_showcase mgfx_shaders)

    add_executable(mgfx_demo_motion_blur_test demo/motion_blur_test/main.cpp)
    target_link_libraries(mgfx_demo_motion_blur_test PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_motion_blur_test PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_motion_blur_test mgfx_shaders)
    add_dependencies(mgfx_demo_translucent_grid mgfx_shaders)

    # Phase 4 — asset-loader payoff: load a GLB and a USDZ side-by-side
    # through UniversalAssetLoader → Engine::adopt → SceneHandle. The
    # smallest end-to-end proof that scene::gltf::GLTFLoader and
    # scene::usd::USDLoader produce engine-renderable output. Links to
    # mGFX::scene for the loaders + mGFX::vk for the Engine façade.
    add_executable(mgfx_demo_asset_load demo/asset_load/main.cpp)
    target_link_libraries(mgfx_demo_asset_load PRIVATE mGFX::vk mGFX::scene)
    target_compile_definitions(mgfx_demo_asset_load PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_asset_load mgfx_shaders)

    # 4×4 asset-loaded grid — sibling to procedural_grid / translucent_grid,
    # but every cell loads a real GLB / USDZ / USDC / glTF from
    # `mGFX/assets/gfx-assets/` via UniversalAssetLoader. Curated for a
    # variety-per-row layout: GLB sabers / USDZ sabers / drones+misc /
    # rooms+character. Failed loads fall back to a red procedural cube so
    # the failure mode is visible. MGFX_DEMO_ASSET_DIR resolves at compile
    # time so the demo runs from any working directory.
    add_executable(mgfx_demo_asset_grid demo/asset_grid/main.cpp)
    target_link_libraries(mgfx_demo_asset_grid PRIVATE mGFX::vk mGFX::scene)
    target_compile_definitions(mgfx_demo_asset_grid PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
        MGFX_DEMO_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/gfx-assets/"
    )
    add_dependencies(mgfx_demo_asset_grid mgfx_shaders)

    # Phase 6 — Auto-Exposure showcase.
    add_executable(mgfx_demo_auto_exposure demo/auto_exposure/main.cpp)
    target_link_libraries(mgfx_demo_auto_exposure PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_auto_exposure PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_auto_exposure mgfx_shaders)

    # Phase 6 — GPU-driven Culling showcase.
    add_executable(mgfx_demo_gpu_culling demo/gpu_culling/main.cpp)
    target_link_libraries(mgfx_demo_gpu_culling PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_gpu_culling PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_gpu_culling mgfx_shaders)

    # Procedural City Generation showcase.
    add_executable(mgfx_demo_procedural_city demo/procedural_city/main.cpp)
    target_link_libraries(mgfx_demo_procedural_city PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_procedural_city PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_procedural_city mgfx_shaders)

    # Procedural Tree Generation showcase.
    add_executable(mgfx_demo_procedural_tree demo/procedural_tree/main.cpp)
    target_link_libraries(mgfx_demo_procedural_tree PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_procedural_tree PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_procedural_tree mgfx_shaders)

    # Phase 7 — Cinematic Showcase
    add_executable(mgfx_demo_cinematic_showcase demo/cinematic_showcase/main.cpp)
    target_link_libraries(mgfx_demo_cinematic_showcase PRIVATE mGFX::vk mGFX::scene)
    target_compile_definitions(mgfx_demo_cinematic_showcase PRIVATE 
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/Inter-SemiBold.ttf"
    )

    add_executable(mgfx_demo_skinning_showcase demo/skinning_showcase/main.cpp)
    target_link_libraries(mgfx_demo_skinning_showcase PRIVATE mGFX::vk mGFX::scene)
    target_compile_definitions(mgfx_demo_skinning_showcase PRIVATE 
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    )
    add_dependencies(mgfx_demo_cinematic_showcase mgfx_shaders)

    # Torus Showcase Demo
    add_executable(mgfx_demo_torus_showcase demo/torus_showcase/main.cpp)
    target_link_libraries(mgfx_demo_torus_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_torus_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_torus_showcase mgfx_shaders)

    # Torus Knot Showcase Demo
    add_executable(mgfx_demo_torus_knot_showcase demo/torus_knot_showcase/main.cpp)
    target_link_libraries(mgfx_demo_torus_knot_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_torus_knot_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_torus_knot_showcase mgfx_shaders)

    # Weather Showcase Demo
    add_executable(mgfx_demo_weather_showcase demo/weather_showcase/main.cpp)
    target_link_libraries(mgfx_demo_weather_showcase PRIVATE mGFX::vk)
    target_compile_definitions(mgfx_demo_weather_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
    )
    add_dependencies(mgfx_demo_weather_showcase mgfx_shaders)

    # Streaming Showcase Demo (Phase 75/76 Async Load/Adopt)
    add_executable(mgfx_demo_streaming_showcase demo/streaming_showcase/main.cpp)
    target_link_libraries(mgfx_demo_streaming_showcase PRIVATE mGFX::vk mGFX::scene)
    target_compile_definitions(mgfx_demo_streaming_showcase PRIVATE
        MGFX_DEMO_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        MGFX_DEMO_FONT_PATH="${MGFX_DEMO_FONT_PATH}"
        MGFX_DEMO_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/gfx-assets/"
    )
    add_dependencies(mgfx_demo_streaming_showcase mgfx_shaders)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────
if(MGFX_BUILD_TESTS)
    enable_testing()
    
    add_executable(mgfx_test_schema tests/test_schema.cpp)
    target_link_libraries(mgfx_test_schema PRIVATE mGFX::core)
    add_test(NAME RenderSchemaValidator COMMAND mgfx_test_schema "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    
    add_executable(mgfx_test_math tests/test_math.cpp)
    target_link_libraries(mgfx_test_math PRIVATE mGFX::core)
    add_test(NAME MaterialPackMath COMMAND mgfx_test_math)
endif()
# Install (placeholder — phase 5+)
# ─────────────────────────────────────────────────────────────────────────────
include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS mgfx_core
    EXPORT mGFXTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
# shaders/lib/ contains GLSL includes required at shader compile time
# (atmosphere.glsl etc.). The runtime validator throws if these are absent,
# so they must ship alongside the library. Callers point cfg.shaderSourceDir
# at the installed location.
install(DIRECTORY shaders/lib/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/mgfx/shaders/lib
    FILES_MATCHING PATTERN "*.glsl"
)

# ─────────────────────────────────────────────────────────────────────────────
# Status banner
# ─────────────────────────────────────────────────────────────────────────────
message(STATUS "mGFX ${PROJECT_VERSION}")
message(STATUS "  C++ standard: ${CMAKE_CXX_STANDARD}")
if(MGFX_BUILD_BACKEND)
    message(STATUS "  Vulkan:       ${Vulkan_VERSION} (${Vulkan_LIBRARY})")
    message(STATUS "  GLFW:         found")
else()
    message(STATUS "  Vulkan min:   1.3 (when backend enabled)")
endif()
message(STATUS "  Tests:        ${MGFX_BUILD_TESTS}")
message(STATUS "  Backend:      ${MGFX_BUILD_BACKEND}")
message(STATUS "  Demo:         ${MGFX_BUILD_DEMO}")

if(MGFX_BUILD_TESTS)
    add_executable(mgfx_test_pixelsort_parity tests/test_postfx_pixelsort_parity.cpp)
    target_link_libraries(mgfx_test_pixelsort_parity PRIVATE mGFX::core)
    add_test(NAME PixelSortParity COMMAND mgfx_test_pixelsort_parity)
endif()

if(MGFX_BUILD_TESTS)
    add_executable(mgfx_test_ssgi_parity tests/test_postfx_ssgi_parity.cpp)
    target_link_libraries(mgfx_test_ssgi_parity PRIVATE mGFX::core)
    add_test(NAME SSGIParity COMMAND mgfx_test_ssgi_parity)

    add_executable(mgfx_test_scannervision_parity tests/test_postfx_scannervision_parity.cpp)
    target_link_libraries(mgfx_test_scannervision_parity PRIVATE mGFX::core)
    add_test(NAME ScannerVisionParity COMMAND mgfx_test_scannervision_parity)

    add_executable(mgfx_test_sscs_parity tests/test_postfx_sscs_parity.cpp)
    target_link_libraries(mgfx_test_sscs_parity PRIVATE mGFX::core)
    add_test(NAME SSCSSParity COMMAND mgfx_test_sscs_parity)

    add_executable(mgfx_test_volumetricfog_parity tests/test_postfx_volumetricfog_parity.cpp)
    target_link_libraries(mgfx_test_volumetricfog_parity PRIVATE mGFX::core)
    add_test(NAME VolumetricFogParity COMMAND mgfx_test_volumetricfog_parity)

    add_executable(mgfx_test_vrs_parity tests/test_postfx_vrs_parity.cpp)
    target_link_libraries(mgfx_test_vrs_parity PRIVATE mGFX::core)
    add_test(NAME VRSParity COMMAND mgfx_test_vrs_parity)

    add_executable(mgfx_test_sssr_parity tests/test_postfx_sssr_parity.cpp)
    target_link_libraries(mgfx_test_sssr_parity PRIVATE mGFX::core)
    add_test(NAME SSSRParity COMMAND mgfx_test_sssr_parity)

    add_executable(mgfx_test_volumetricfog_inject_parity tests/test_postfx_volumetricfog_inject_parity.cpp)
    target_link_libraries(mgfx_test_volumetricfog_inject_parity PRIVATE mGFX::core)
    add_test(NAME VolumetricFogInjectParity COMMAND mgfx_test_volumetricfog_inject_parity)

    add_executable(mgfx_test_autoexposure_parity tests/test_postfx_autoexposure_parity.cpp)
    target_link_libraries(mgfx_test_autoexposure_parity PRIVATE mGFX::core)
    add_test(NAME AutoExposureParity COMMAND mgfx_test_autoexposure_parity)

    add_executable(mgfx_test_lightcull_parity tests/test_postfx_lightcull_parity.cpp)
    target_link_libraries(mgfx_test_lightcull_parity PRIVATE mGFX::core)
    add_test(NAME LightCullParity COMMAND mgfx_test_lightcull_parity)

    add_executable(mgfx_test_taa_parity tests/test_postfx_taa_parity.cpp)
    target_link_libraries(mgfx_test_taa_parity PRIVATE mGFX::core)
    add_test(NAME TAAParity COMMAND mgfx_test_taa_parity)

    add_executable(mgfx_test_async tests/test_async.cpp)
    target_link_libraries(mgfx_test_async PRIVATE mGFX::core mgfx_vk)
    add_test(NAME AsyncSystems COMMAND mgfx_test_async)
endif()
