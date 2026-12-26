cmake_minimum_required(VERSION 3.22)
project(InstantGS_Metal LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "This CMakeLists.txt builds the Apple Silicon Metal port on macOS.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(INSTANTGS_BUILD_VIEWER "Build native Metal viewer (requires GLFW3)" ON)
option(INSTANTGS_BUILD_CLI "Build standalone native training CLI" ON)
option(INSTANTGS_BUILD_TESTS "Build C++ Metal verification tests" ON)
option(INSTANTGS_USE_COLMAP_SPARSE "Build built-in Metal SfM CLI (instantgs-sfm-metal) using ColmapSparse" ON)
set(INSTANTGS_COLMAP_SPARSE_DIR "" CACHE PATH "Optional path to colmap-metal checkout or ColmapSparse.xcframework")

# Compile Metal shaders into a single metallib placed alongside executables.
set(METAL_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders")
set(METAL_SHADER_SOURCES
    "${METAL_SHADER_DIR}/scan_and_sort.metal"
    "${METAL_SHADER_DIR}/preprocess.metal"
    "${METAL_SHADER_DIR}/binning.metal"
    "${METAL_SHADER_DIR}/forward.metal"
    "${METAL_SHADER_DIR}/loss.metal"
    "${METAL_SHADER_DIR}/backward.metal"
    "${METAL_SHADER_DIR}/backward_step.metal"
    "${METAL_SHADER_DIR}/adam.metal"
    "${METAL_SHADER_DIR}/knn.metal"
    "${METAL_SHADER_DIR}/structure_tensor.metal"
    "${METAL_SHADER_DIR}/densification.metal"
    "${METAL_SHADER_DIR}/viewer_overlays.metal"
    "${METAL_SHADER_DIR}/bilagrid.metal"
    "${METAL_SHADER_DIR}/tsdf.metal"
    "${METAL_SHADER_DIR}/sog_gpu.metal"
    "${METAL_SHADER_DIR}/image_prep.metal"
)

set(METAL_AIR_FILES "")
foreach(shader ${METAL_SHADER_SOURCES})
    get_filename_component(name ${shader} NAME_WE)
    set(air_file "${CMAKE_CURRENT_BINARY_DIR}/metal_air/${name}.air")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/metal_air")
    set(_shader_deps "${shader}")
    file(STRINGS "${shader}" _shader_includes REGEX "^[ \t]*#include[ \t]+\"[^\"]+\"")
    foreach(_inc_line ${_shader_includes})
        string(REGEX REPLACE "^[ \t]*#include[ \t]+\"([^\"]+)\".*$" "\\1" _inc_file "${_inc_line}")
        if(EXISTS "${METAL_SHADER_DIR}/${_inc_file}")
            list(APPEND _shader_deps "${METAL_SHADER_DIR}/${_inc_file}")
        endif()
    endforeach()
    if(EXISTS "${METAL_SHADER_DIR}/shader_types.h")
        list(APPEND _shader_deps "${METAL_SHADER_DIR}/shader_types.h")
    endif()
    list(REMOVE_DUPLICATES _shader_deps)
    add_custom_command(
        OUTPUT "${air_file}"
        COMMAND xcrun -sdk macosx metal -std=metal4.1 -O2 -I "${METAL_SHADER_DIR}" -c "${shader}" -o "${air_file}"
        DEPENDS ${_shader_deps}
        COMMENT "Compiling Metal shader ${name}.metal"
        VERBATIM
    )
    list(APPEND METAL_AIR_FILES "${air_file}")
endforeach()

set(METALLIB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/instantgs_metal.metallib")
add_custom_command(
    OUTPUT "${METALLIB_OUTPUT}"
    COMMAND xcrun -sdk macosx metallib ${METAL_AIR_FILES} -o "${METALLIB_OUTPUT}"
    DEPENDS ${METAL_AIR_FILES}
    COMMENT "Linking instantgs_metal.metallib"
    VERBATIM
)
add_custom_target(instantgs_metallib ALL DEPENDS "${METALLIB_OUTPUT}")

# Shared Metal runtime + forward/backward rasterizer + trainer/densification static library.
add_library(instantgs_metal STATIC
    metal/runtime/metal_context.mm
    metal/rasterizer/metal_rasterizer.mm
    metal/training/metal_trainer.mm
    metal/training/metal_knn.mm
    metal/training/metal_structure_tensor.mm
    metal/training/metal_densification.mm
    metal/training/live_train_session.mm
    metal/cli/colmap_loader.mm
    metal/cli/heic_capture.mm
    metal/cli/plinth_align.mm
    metal/cli/sfm_refine.mm
    metal/common/exporters.cpp
    metal/common/sog_io.mm
    metal/common/mesh_export.mm
)
add_dependencies(instantgs_metal instantgs_metallib)
target_include_directories(instantgs_metal PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders"
)
target_compile_options(instantgs_metal PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(instantgs_metal PUBLIC
    "-framework Metal"
    "-framework QuartzCore"
    "-framework Foundation"
    "-framework Cocoa"
    "-framework IOKit"
    "-framework ImageIO"
    "-framework CoreGraphics"
    "-framework UniformTypeIdentifiers"
    "-framework Accelerate"
    "-framework AVFoundation"
    "-framework CoreVideo"
    z
    compression
)

# Optional libwebp for native PlayCanvas SOG v3 WebP encoding/decoding (prefer static for portable binaries/wheels).
find_path(WEBP_INCLUDE_DIR
    NAMES webp/encode.h
    HINTS /opt/homebrew/opt/webp/include /usr/local/opt/webp/include /opt/homebrew/include /usr/local/include
)
find_library(WEBP_STATIC_LIB
    NAMES libwebp.a
    HINTS /opt/homebrew/opt/webp/lib /usr/local/opt/webp/lib
    NO_DEFAULT_PATH
)
find_library(SHARPYUV_STATIC_LIB
    NAMES libsharpyuv.a
    HINTS /opt/homebrew/opt/webp/lib /usr/local/opt/webp/lib
    NO_DEFAULT_PATH
)
if(WEBP_INCLUDE_DIR AND WEBP_STATIC_LIB)
    target_compile_definitions(instantgs_metal PUBLIC IGS_HAVE_LIBWEBP=1)
    target_include_directories(instantgs_metal PRIVATE "${WEBP_INCLUDE_DIR}")
    if(SHARPYUV_STATIC_LIB)
        target_link_libraries(instantgs_metal PUBLIC "${WEBP_STATIC_LIB}" "${SHARPYUV_STATIC_LIB}")
    else()
        target_link_libraries(instantgs_metal PUBLIC "${WEBP_STATIC_LIB}")
    endif()
    message(STATUS "SOG v3: using static libwebp (${WEBP_STATIC_LIB})")
else()
    find_library(WEBP_SHARED_LIB
        NAMES webp
        HINTS /opt/homebrew/opt/webp/lib /usr/local/opt/webp/lib /opt/homebrew/lib /usr/local/lib
    )
    if(WEBP_INCLUDE_DIR AND WEBP_SHARED_LIB)
        target_compile_definitions(instantgs_metal PUBLIC IGS_HAVE_LIBWEBP=1)
        target_include_directories(instantgs_metal PRIVATE "${WEBP_INCLUDE_DIR}")
        target_link_libraries(instantgs_metal PUBLIC "${WEBP_SHARED_LIB}")
        message(STATUS "SOG v3: using shared libwebp (${WEBP_SHARED_LIB})")
    else()
        target_compile_definitions(instantgs_metal PUBLIC IGS_HAVE_LIBWEBP=0)
        message(STATUS "SOG v3: libwebp not found; using ImageIO lossless PNG fallback")
    endif()
endif()

if(INSTANTGS_BUILD_TESTS)
    enable_testing()
    # Verification & benchmark executable.
    add_executable(instantgs-metal-test
        metal/tests/test_main.mm
    )
    target_compile_options(instantgs-metal-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-test PRIVATE instantgs_metal)

    # Phase 2 training & gradient verification executable.
    add_executable(instantgs-metal-train-test
        metal/tests/test_training.mm
    )
    target_compile_options(instantgs-metal-train-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-train-test PRIVATE instantgs_metal)

    # Phase 3 densification, KNN, structure tensor & dynamic training test executable.
    add_executable(instantgs-metal-phase3-test
        metal/tests/test_densification.mm
    )
    target_compile_options(instantgs-metal-phase3-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-phase3-test PRIVATE instantgs_metal)

    # Phase 4 Apple Silicon optimization verification & benchmark executable.
    add_executable(instantgs-metal-phase4-test
        metal/tests/test_phase4.mm
    )
    target_compile_options(instantgs-metal-phase4-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-phase4-test PRIVATE instantgs_metal)

    # Wave 5 verification executable (masks, undistortion, transforms.json, appearance, low-VRAM LRU).
    add_executable(instantgs-metal-wave5-test
        metal/tests/test_wave5.mm
    )
    target_compile_options(instantgs-metal-wave5-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave5-test PRIVATE instantgs_metal)

    # Wave 6 verification executable (Mip-Splatting, depth supervision/loader, async B=1 pipelining).
    add_executable(instantgs-metal-wave6-test
        metal/tests/test_wave6.mm
    )
    target_compile_options(instantgs-metal-wave6-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave6-test PRIVATE instantgs_metal)

    # Wave 7 verification executable (Metal 4.1 runtime, single-CB indirect pipeline, concurrent waves).
    add_executable(instantgs-metal-wave7-test
        metal/tests/test_wave7.mm
    )
    target_compile_options(instantgs-metal-wave7-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave7-test PRIVATE instantgs_metal)

    # Wave 8 verification executable (BilaGrid, 2DGS/normals, TSDF+USDZ, MetalFX Temporal G-buffer).
    add_executable(instantgs-metal-wave8-test
        metal/tests/test_wave8.mm
    )
    target_compile_options(instantgs-metal-wave8-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave8-test PRIVATE instantgs_metal)

    # Wave 9 verification executable (zero-atomic bilagrid, AMX SOG k-means, MCMC, over-unity decimation, QEM+UV atlas).
    add_executable(instantgs-metal-wave9-test
        metal/tests/test_wave9.mm
    )
    target_compile_options(instantgs-metal-wave9-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave9-test PRIVATE instantgs_metal)

    # Wave 10 verification executable (FP16 compact inference, GPU SOG v3 k-means & decimation, FP16->FP32 TSDF).
    add_executable(instantgs-metal-wave10-test
        metal/tests/test_wave10.mm
    )
    target_compile_options(instantgs-metal-wave10-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave10-test PRIVATE instantgs_metal)

    # Wave 11 verification executable (photo-projected UV baking, 2DGS depth-distortion loss, grad-weighted MCMC, DA3 disparity).
    add_executable(instantgs-metal-wave11-test
        metal/tests/test_wave11.mm
    )
    target_compile_options(instantgs-metal-wave11-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave11-test PRIVATE instantgs_metal)

    # Wave 12 verification executable (SE(3) camera pose optimization, extended lens distortion, raw Polycam/Record3D loaders).
    add_executable(instantgs-metal-wave12-test
        metal/tests/test_wave12.mm
    )
    target_compile_options(instantgs-metal-wave12-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave12-test PRIVATE instantgs_metal)

    # Wave 13 verification executable (11x11 Gaussian D-SSIM, scaled quality schedule, cbm annealing, never-upscale loader, Brush-style refinement).
    add_executable(instantgs-metal-wave13-test
        metal/tests/test_wave13.mm
    )
    target_compile_options(instantgs-metal-wave13-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave13-test PRIVATE instantgs_metal)

    # Wave 14 verification executable (native principal point, optimizer resume, eval_every, FP16 ssim_dm_).
    add_executable(instantgs-metal-wave14-test
        metal/tests/test_wave14.mm
    )
    target_compile_options(instantgs-metal-wave14-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave14-test PRIVATE instantgs_metal)

    # Wave 16 verification executable (Gossamer-inspired parallel tile-list slicing for straggler tiles).
    add_executable(instantgs-metal-wave16-test
        metal/tests/test_wave16.mm
    )
    target_compile_options(instantgs-metal-wave16-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave16-test PRIVATE instantgs_metal)

    # Wave 17 verification executable (Gossamer-inspired PP optimization, final-quarter EMA, linear ColorMatch, IGSQ).
    add_executable(instantgs-metal-wave17-test
        metal/tests/test_wave17.mm
    )
    target_compile_options(instantgs-metal-wave17-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave17-test PRIVATE instantgs_metal)

    # Wave 19 verification executable (Plinth HEIC depth + gravity, ARQuickScan loader, SO(3) gravity prior).
    add_executable(instantgs-metal-wave19-test
        metal/tests/test_wave19.mm
    )
    target_compile_options(instantgs-metal-wave19-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave19-test PRIVATE
        instantgs_metal
        "-framework AVFoundation"
        "-framework CoreVideo"
    )

    # Wave 20 verification executable (ColmapSparse built-in Metal SfM + desktop colmap-metal global_mapper).
    add_executable(instantgs-metal-wave20-test
        metal/tests/test_wave20.mm
    )
    target_compile_options(instantgs-metal-wave20-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-metal-wave20-test PRIVATE
        instantgs_metal
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
    )

    foreach(_t
        instantgs-metal-test
        instantgs-metal-train-test
        instantgs-metal-phase3-test
        instantgs-metal-phase4-test
        instantgs-metal-wave5-test
        instantgs-metal-wave6-test
        instantgs-metal-wave7-test
        instantgs-metal-wave8-test
        instantgs-metal-wave9-test
        instantgs-metal-wave10-test
        instantgs-metal-wave11-test
        instantgs-metal-wave12-test
        instantgs-metal-wave13-test
        instantgs-metal-wave14-test
        instantgs-metal-wave16-test
        instantgs-metal-wave17-test
        instantgs-metal-wave19-test
        instantgs-metal-wave20-test
    )
        add_test(NAME "${_t}" COMMAND "${_t}" WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endforeach()
endif()

if(INSTANTGS_BUILD_CLI)
    # Standalone native Apple Silicon training CLI (COLMAP binary -> InstantGS checkpoint).
    add_executable(instantgs-train
        metal/cli/train_main.mm
    )
    add_dependencies(instantgs-train instantgs_metallib)
    target_include_directories(instantgs-train PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(instantgs-train PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-train PRIVATE
        instantgs_metal
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
    )

    # Native macOS HEIC auxiliary depth & Plinth gravity extraction CLI.
    add_executable(instantgs-heic-extract
        metal/cli/heic_extract_main.mm
    )
    target_include_directories(instantgs-heic-extract PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(instantgs-heic-extract PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-heic-extract PRIVATE
        instantgs_metal
        "-framework AVFoundation"
        "-framework CoreVideo"
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
    )

    # Native macOS Apple Vision foreground masking CLI helper.
    add_executable(instantgs-vision-mask
        metal/cli/vision_mask_main.mm
    )
    target_compile_options(instantgs-vision-mask PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-vision-mask PRIVATE
        "-framework Vision"
        "-framework CoreVideo"
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework Foundation"
    )

    # Optional built-in Metal SfM CLI (ColmapSparse from lanxinger/colmap-metal).
    set(COLMAP_SPARSE_FOUND OFF)
    if(INSTANTGS_USE_COLMAP_SPARSE)
        set(_cs_roots "")
        if(INSTANTGS_COLMAP_SPARSE_DIR)
            list(APPEND _cs_roots "${INSTANTGS_COLMAP_SPARSE_DIR}")
        endif()
        if(DEFINED ENV{COLMAP_METAL_DIR} AND NOT "$ENV{COLMAP_METAL_DIR}" STREQUAL "")
            list(APPEND _cs_roots "$ENV{COLMAP_METAL_DIR}")
        endif()
        list(APPEND _cs_roots
            "/Users/markus/GIT/colmap-metal"
            "${CMAKE_CURRENT_BINARY_DIR}/_deps/colmap_sparse"
        )
        foreach(_r ${_cs_roots})
            if(EXISTS "${_r}/build-ios/slices/macosx-arm64/lib/libColmapSparseNative.a" AND
               EXISTS "${_r}/build-ios/slices/macosx-arm64/resources/sift.metallib")
                set(COLMAP_SPARSE_LIB "${_r}/build-ios/slices/macosx-arm64/lib/libColmapSparseNative.a")
                set(COLMAP_SPARSE_INCLUDE_DIR "${_r}/build-ios/slices/macosx-arm64/include")
                set(COLMAP_SPARSE_METALLIB "${_r}/build-ios/slices/macosx-arm64/resources/sift.metallib")
                set(COLMAP_SPARSE_NOTICES "${_r}/ios/THIRD_PARTY_NOTICES.md")
                set(COLMAP_SPARSE_FOUND ON)
                break()
            elseif(EXISTS "${_r}/Artifacts/ColmapSparse.xcframework/macos-arm64/libColmapSparseNative.a" AND
                   EXISTS "${_r}/ios/Sources/ColmapSparse/Resources/macosx/sift.metallib")
                set(COLMAP_SPARSE_LIB "${_r}/Artifacts/ColmapSparse.xcframework/macos-arm64/libColmapSparseNative.a")
                set(COLMAP_SPARSE_INCLUDE_DIR "${_r}/Artifacts/ColmapSparse.xcframework/macos-arm64/Headers/ColmapSparseNative")
                set(COLMAP_SPARSE_METALLIB "${_r}/ios/Sources/ColmapSparse/Resources/macosx/sift.metallib")
                set(COLMAP_SPARSE_NOTICES "${_r}/ios/THIRD_PARTY_NOTICES.md")
                set(COLMAP_SPARSE_FOUND ON)
                break()
            elseif(EXISTS "${_r}/macos-arm64/libColmapSparseNative.a" AND EXISTS "${_r}/sift.metallib")
                set(COLMAP_SPARSE_LIB "${_r}/macos-arm64/libColmapSparseNative.a")
                set(COLMAP_SPARSE_INCLUDE_DIR "${_r}/macos-arm64/Headers/ColmapSparseNative")
                set(COLMAP_SPARSE_METALLIB "${_r}/sift.metallib")
                set(COLMAP_SPARSE_NOTICES "${_r}/THIRD_PARTY_NOTICES.md")
                set(COLMAP_SPARSE_FOUND ON)
                break()
            endif()
        endforeach()
    endif()

    if(COLMAP_SPARSE_FOUND)
        message(STATUS "ColmapSparse Metal SfM: enabled (${COLMAP_SPARSE_LIB})")
        configure_file("${COLMAP_SPARSE_METALLIB}" "${CMAKE_CURRENT_BINARY_DIR}/sift.metallib" COPYONLY)
        if(EXISTS "${COLMAP_SPARSE_NOTICES}")
            configure_file("${COLMAP_SPARSE_NOTICES}" "${CMAKE_CURRENT_BINARY_DIR}/ColmapSparse_THIRD_PARTY_NOTICES.md" COPYONLY)
        endif()
        add_executable(instantgs-sfm-metal
            metal/cli/sfm_metal_main.mm
        )
        target_include_directories(instantgs-sfm-metal PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${COLMAP_SPARSE_INCLUDE_DIR}"
        )
        target_compile_options(instantgs-sfm-metal PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-sfm-metal PRIVATE
            instantgs_metal
            "${COLMAP_SPARSE_LIB}"
            sqlite3
            "-framework Foundation"
            "-framework CoreGraphics"
            "-framework ImageIO"
            "-framework Accelerate"
            "-framework Metal"
            "-framework UniformTypeIdentifiers"
        )
    else()
        message(STATUS "ColmapSparse Metal SfM: disabled (ColmapSparse.xcframework not found)")
    endif()
endif()

if(INSTANTGS_BUILD_VIEWER)
    # Prefer static libglfw3.a for self-contained distributable apps and CLI binaries.
    find_path(GLFW_INCLUDE_DIR
        NAMES GLFW/glfw3.h
        HINTS /opt/homebrew/opt/glfw/include /usr/local/opt/glfw/include /opt/homebrew/include /usr/local/include
    )
    find_library(GLFW_STATIC_LIB
        NAMES libglfw3.a
        HINTS /opt/homebrew/opt/glfw/lib /usr/local/opt/glfw/lib
    )
    if(GLFW_INCLUDE_DIR AND GLFW_STATIC_LIB)
        set(IGS_GLFW_TARGET "${GLFW_STATIC_LIB}")
        message(STATUS "Viewer GLFW: using static libglfw3.a (${GLFW_STATIC_LIB})")
    else()
        find_package(glfw3 3.3 REQUIRED HINTS /opt/homebrew/opt/glfw /usr/local/opt/glfw)
        set(IGS_GLFW_TARGET glfw)
        message(STATUS "Viewer GLFW: using shared/package target glfw")
    endif()

    # Native Metal viewer executable (reuses pure-C++ InstantGS model/camera + ImGui Metal backend).
    set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/viewer/third_party/imgui")
    add_library(imgui_metal STATIC
        "${IMGUI_DIR}/imgui.cpp"
        "${IMGUI_DIR}/imgui_draw.cpp"
        "${IMGUI_DIR}/imgui_tables.cpp"
        "${IMGUI_DIR}/imgui_widgets.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_metal.mm"
    )
    target_include_directories(imgui_metal PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends")
    if(GLFW_INCLUDE_DIR AND GLFW_STATIC_LIB)
        target_include_directories(imgui_metal PUBLIC "${GLFW_INCLUDE_DIR}")
    endif()
    target_compile_options(imgui_metal PRIVATE -O2)
    set_source_files_properties("${IMGUI_DIR}/backends/imgui_impl_metal.mm" PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    target_link_libraries(imgui_metal PUBLIC
        ${IGS_GLFW_TARGET}
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
        "-framework Cocoa"
        "-framework IOKit"
        "-framework CoreVideo"
    )

    add_executable(instantgs-viewer
        viewer/model.cpp
        viewer/camera.cpp
        metal/viewer/metal_viewer.mm
    )
    add_dependencies(instantgs-viewer instantgs_metallib)
    target_include_directories(instantgs-viewer PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/viewer"
    )
    target_compile_options(instantgs-viewer PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(instantgs-viewer PRIVATE
        instantgs_metal
        imgui_metal
        "-framework MetalFX"
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
    )

    # Copy fonts next to the viewer binary.
    add_custom_command(TARGET instantgs-viewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/viewer/third_party/inter"
            "${CMAKE_CURRENT_BINARY_DIR}/fonts"
        COMMENT "Copying viewer fonts"
    )

    # Optional native macOS InstantGS.app bundle target (ad-hoc signed, Finder double-click ready).
    add_custom_target(instantgs-app
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/metal/macos/build_app_bundle.sh"
            "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS instantgs-viewer instantgs_metallib
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/macos/Info.plist"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/macos/build_app_bundle.sh"
        COMMENT "Building InstantGS.app bundle"
        VERBATIM
    )
endif()

# Native SwiftUI macOS Studio app (PlinthSplat.app) covering the full pipeline.
option(INSTANTGS_BUILD_STUDIO "Build native SwiftUI InstantGS Studio app" ON)
if(INSTANTGS_BUILD_STUDIO)
    add_library(instantgs_studio_bridge STATIC
        metal/studio/Bridge/IGSStudioEngine.mm
        viewer/model.cpp
        viewer/camera.cpp
    )
    add_dependencies(instantgs_studio_bridge instantgs_metallib)
    target_include_directories(instantgs_studio_bridge PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/viewer"
        "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Bridge"
    )
    set_source_files_properties(metal/studio/Bridge/IGSStudioEngine.mm PROPERTIES
        COMPILE_OPTIONS "-O3;-fobjc-arc;-Wall;-Wextra;-Wno-unused-parameter"
    )
    target_link_libraries(instantgs_studio_bridge PUBLIC
        instantgs_metal
        "-framework MetalKit"
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
    )

    set(STUDIO_WEBP_LIB "")
    set(STUDIO_SHARPYUV_LIB "")
    if(WEBP_STATIC_LIB)
        set(STUDIO_WEBP_LIB "${WEBP_STATIC_LIB}")
        if(SHARPYUV_STATIC_LIB)
            set(STUDIO_SHARPYUV_LIB "${SHARPYUV_STATIC_LIB}")
        endif()
    elseif(WEBP_SHARED_LIB)
        set(STUDIO_WEBP_LIB "${WEBP_SHARED_LIB}")
    endif()

    file(GLOB STUDIO_SWIFT_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Sources/*.swift")
    add_custom_target(instantgs-studio ALL
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/build_studio_app.sh"
            "${CMAKE_CURRENT_BINARY_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${STUDIO_WEBP_LIB}"
            "${STUDIO_SHARPYUV_LIB}"
        DEPENDS instantgs_studio_bridge instantgs_metallib
            $<$<TARGET_EXISTS:instantgs-heic-extract>:instantgs-heic-extract>
            $<$<TARGET_EXISTS:instantgs-vision-mask>:instantgs-vision-mask>
            $<$<TARGET_EXISTS:instantgs-sfm-metal>:instantgs-sfm-metal>
            ${STUDIO_SWIFT_SOURCES}
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Bridge/IGSStudioEngine.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Bridge/InstantGSStudio-Bridging-Header.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Resources/Info.plist"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Resources/Plinth.icon/icon.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/Resources/Plinth.icon/Assets/black_smaller.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/studio/build_studio_app.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/scripts/capture_to_splat.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/scripts/neural_pose.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/scripts/auto_mask.py"
        COMMENT "Building PlinthSplat.app (SwiftUI + Metal 4.1)"
        VERBATIM
    )

    if(INSTANTGS_BUILD_TESTS)
        add_executable(instantgs-studio-test
            metal/tests/test_studio.mm
        )
        target_compile_options(instantgs-studio-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-studio-test PRIVATE instantgs_studio_bridge)

        add_executable(instantgs-metal-wave22-test
            metal/tests/test_wave22.mm
        )
        target_compile_options(instantgs-metal-wave22-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-metal-wave22-test PRIVATE
            instantgs_studio_bridge
            "-framework AVFoundation"
            "-framework CoreMedia"
            "-framework CoreVideo"
            "-framework Vision"
        )

        add_executable(instantgs-metal-wave23-test
            metal/tests/test_wave23.mm
        )
        target_compile_options(instantgs-metal-wave23-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-metal-wave23-test PRIVATE
            instantgs_studio_bridge
            "-framework AVFoundation"
            "-framework CoreMedia"
            "-framework CoreVideo"
        )

        add_executable(instantgs-metal-wave24-test
            metal/tests/test_wave24.mm
        )
        target_compile_options(instantgs-metal-wave24-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-metal-wave24-test PRIVATE
            instantgs_studio_bridge
            "-framework AVFoundation"
            "-framework CoreMedia"
            "-framework CoreVideo"
            "-framework Vision"
        )

        add_executable(instantgs-metal-wave25-test
            metal/tests/test_wave25.mm
        )
        target_compile_options(instantgs-metal-wave25-test PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(instantgs-metal-wave25-test PRIVATE
            instantgs_studio_bridge
            "-framework ImageIO"
            "-framework CoreGraphics"
            "-framework UniformTypeIdentifiers"
            "-framework Accelerate"
        )

        foreach(_t
            instantgs-studio-test
            instantgs-metal-wave22-test
            instantgs-metal-wave23-test
            instantgs-metal-wave24-test
            instantgs-metal-wave25-test
        )
            add_test(NAME "${_t}" COMMAND "${_t}" WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        endforeach()
    endif()
endif()

# Optional pybind11 Python bindings (_instantgs_metal + PyTorch MPS autograd wrapper).
option(INSTANTGS_BUILD_PYTHON "Build pybind11 Python bindings (_instantgs_metal)" OFF)
if(INSTANTGS_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_instantgs_metal MODULE metal/python/bindings.cpp)
    add_dependencies(_instantgs_metal instantgs_metallib)
    target_compile_options(_instantgs_metal PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(_instantgs_metal PRIVATE instantgs_metal)
    set(PY_PKG_DIR "${CMAKE_CURRENT_BINARY_DIR}/python/instantgs_metal")
    set(PY_STAGED_INIT "${PY_PKG_DIR}/__init__.py")
    set(PY_STAGED_METALLIB "${PY_PKG_DIR}/instantgs_metal.metallib")
    set_target_properties(_instantgs_metal PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${PY_PKG_DIR}"
    )
    add_custom_command(
        OUTPUT "${PY_STAGED_INIT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PY_PKG_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/python/instantgs_metal/__init__.py"
            "${PY_STAGED_INIT}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/metal/python/instantgs_metal/__init__.py"
        COMMENT "Staging instantgs_metal/__init__.py"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${PY_STAGED_METALLIB}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PY_PKG_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${METALLIB_OUTPUT}"
            "${PY_STAGED_METALLIB}"
        DEPENDS "${METALLIB_OUTPUT}"
        COMMENT "Staging instantgs_metal/instantgs_metal.metallib"
        VERBATIM
    )
    add_custom_target(instantgs_python_staging
        DEPENDS "${PY_STAGED_INIT}" "${PY_STAGED_METALLIB}"
    )
    add_dependencies(_instantgs_metal instantgs_python_staging)
    add_custom_target(instantgs_python_package ALL
        DEPENDS _instantgs_metal instantgs_python_staging
    )
endif()
