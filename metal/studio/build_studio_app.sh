#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
SRC_DIR="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
WEBP_LIB="${3:-}"
SHARPYUV_LIB="${4:-}"

STUDIO_DIR="${SRC_DIR}/metal/studio"
APP="${BUILD_DIR}/InstantGSStudio.app"
MACOS="${APP}/Contents/MacOS"
RESOURCES="${APP}/Contents/Resources"

BRIDGE_LIB="${BUILD_DIR}/libinstantgs_studio_bridge.a"
CORE_LIB="${BUILD_DIR}/libinstantgs_metal.a"
METALLIB="${BUILD_DIR}/instantgs_metal.metallib"

for req in "${BRIDGE_LIB}" "${CORE_LIB}" "${METALLIB}"; do
    if [[ ! -f "${req}" ]]; then
        echo "error: required build artifact missing: ${req}" >&2
        exit 1
    fi
done

rm -rf "${APP}"
mkdir -p "${MACOS}" "${RESOURCES}"

LINK_ARGS=(
    "${BRIDGE_LIB}"
    "${CORE_LIB}"
    -Xlinker -force_load -Xlinker "${BRIDGE_LIB}"
    -lc++
    -lz
    -lcompression
    -framework SwiftUI
    -framework Charts
    -framework Metal
    -framework MetalKit
    -framework QuartzCore
    -framework AppKit
    -framework Foundation
    -framework UniformTypeIdentifiers
    -framework ImageIO
    -framework CoreGraphics
    -framework Accelerate
    -framework AVFoundation
    -framework CoreVideo
    -framework IOKit
    -framework QuickLookUI
    -framework CoreML
    -framework Vision
)

if [[ -n "${WEBP_LIB}" && -f "${WEBP_LIB}" ]]; then
    LINK_ARGS+=("${WEBP_LIB}")
fi
if [[ -n "${SHARPYUV_LIB}" && -f "${SHARPYUV_LIB}" ]]; then
    LINK_ARGS+=("${SHARPYUV_LIB}")
fi

SWIFT_FILES=(
    "${STUDIO_DIR}/Sources/StudioModels.swift"
    "${STUDIO_DIR}/Sources/QuickLookHelper.swift"
    "${STUDIO_DIR}/Sources/NativeCoreMLRunner.swift"
    "${STUDIO_DIR}/Sources/NativeCapturePipeline.swift"
    "${STUDIO_DIR}/Sources/StudioViewModel.swift"
    "${STUDIO_DIR}/Sources/MetalViewportView.swift"
    "${STUDIO_DIR}/Sources/IngestView.swift"
    "${STUDIO_DIR}/Sources/ConfigureView.swift"
    "${STUDIO_DIR}/Sources/LiveTrainingView.swift"
    "${STUDIO_DIR}/Sources/InspectEditView.swift"
    "${STUDIO_DIR}/Sources/ExportStudioView.swift"
    "${STUDIO_DIR}/Sources/BatchQueueView.swift"
    "${STUDIO_DIR}/Sources/ContentView.swift"
    "${STUDIO_DIR}/Sources/InstantGSStudioApp.swift"
)

SDK_VER="$(xcrun -sdk macosx --show-sdk-version)"
xcrun -sdk macosx swiftc \
    -O \
    -swift-version 5 \
    -parse-as-library \
    -target "arm64-apple-macosx${SDK_VER}" \
    -import-objc-header "${STUDIO_DIR}/Bridge/InstantGSStudio-Bridging-Header.h" \
    -I "${STUDIO_DIR}/Bridge" \
    "${SWIFT_FILES[@]}" \
    -o "${MACOS}/InstantGSStudio" \
    "${LINK_ARGS[@]}"

chmod +x "${MACOS}/InstantGSStudio"
cp "${METALLIB}" "${MACOS}/instantgs_metal.metallib"
if [[ -f "${BUILD_DIR}/instantgs-heic-extract" ]]; then
    cp "${BUILD_DIR}/instantgs-heic-extract" "${MACOS}/instantgs-heic-extract"
    chmod +x "${MACOS}/instantgs-heic-extract"
fi
if [[ -f "${BUILD_DIR}/instantgs-sfm-metal" ]]; then
    cp "${BUILD_DIR}/instantgs-sfm-metal" "${MACOS}/instantgs-sfm-metal"
    chmod +x "${MACOS}/instantgs-sfm-metal"
fi
if [[ -f "${BUILD_DIR}/sift.metallib" ]]; then
    cp "${BUILD_DIR}/sift.metallib" "${RESOURCES}/sift.metallib"
fi
if [[ -f "${BUILD_DIR}/ColmapSparse_THIRD_PARTY_NOTICES.md" ]]; then
    cp "${BUILD_DIR}/ColmapSparse_THIRD_PARTY_NOTICES.md" "${RESOURCES}/ColmapSparse_THIRD_PARTY_NOTICES.md"
fi
cp "${STUDIO_DIR}/Resources/Info.plist" "${APP}/Contents/Info.plist"
cp "${SRC_DIR}/metal/scripts/capture_to_splat.py" "${RESOURCES}/capture_to_splat.py"
cp "${SRC_DIR}/metal/scripts/neural_pose.py" "${RESOURCES}/neural_pose.py"
cp "${SRC_DIR}/metal/scripts/auto_mask.py" "${RESOURCES}/auto_mask.py"
chmod +x "${RESOURCES}/capture_to_splat.py" "${RESOURCES}/neural_pose.py" "${RESOURCES}/auto_mask.py"

if [[ -f "${BUILD_DIR}/InstantGS.app/Contents/Resources/AppIcon.icns" ]]; then
    cp "${BUILD_DIR}/InstantGS.app/Contents/Resources/AppIcon.icns" "${RESOURCES}/AppIcon.icns"
fi

codesign --force --deep --sign - "${APP}"
echo "Built and signed ${APP}"
