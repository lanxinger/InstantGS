#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
SRC_DIR="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
WEBP_LIB="${3:-}"
SHARPYUV_LIB="${4:-}"

STUDIO_DIR="${SRC_DIR}/metal/studio"
APP="${BUILD_DIR}/PlinthSplat.app"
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
    "${STUDIO_DIR}/Sources/PlinthDesign.swift"
    "${STUDIO_DIR}/Sources/StudioModels.swift"
    "${STUDIO_DIR}/Sources/QuickLookHelper.swift"
    "${STUDIO_DIR}/Sources/NativeCoreMLRunner.swift"
    "${STUDIO_DIR}/Sources/VGGTMuRunner.swift"
    "${STUDIO_DIR}/Sources/NativeCapturePipeline.swift"
    "${STUDIO_DIR}/Sources/StudioViewModel.swift"
    "${STUDIO_DIR}/Sources/MetalViewportView.swift"
    "${STUDIO_DIR}/Sources/IngestView.swift"
    "${STUDIO_DIR}/Sources/ConfigureView.swift"
    "${STUDIO_DIR}/Sources/LiveTrainingView.swift"
    "${STUDIO_DIR}/Sources/InspectEditView.swift"
    "${STUDIO_DIR}/Sources/ExportStudioView.swift"
    "${STUDIO_DIR}/Sources/BatchQueueView.swift"
    "${STUDIO_DIR}/Sources/ModelsManagerView.swift"
    "${STUDIO_DIR}/Sources/ContentView.swift"
    "${STUDIO_DIR}/Sources/InstantGSStudioApp.swift"
)

SDK_VER="$(xcrun -sdk macosx --show-sdk-version)"
xcrun -sdk macosx swiftc \
    -O \
    -swift-version 5 \
    -parse-as-library \
    -Xcc -DACCELERATE_NEW_LAPACK \
    -target "arm64-apple-macosx${SDK_VER}" \
    -import-objc-header "${STUDIO_DIR}/Bridge/InstantGSStudio-Bridging-Header.h" \
    -I "${STUDIO_DIR}/Bridge" \
    "${SWIFT_FILES[@]}" \
    -o "${MACOS}/PlinthSplat" \
    "${LINK_ARGS[@]}"

chmod +x "${MACOS}/PlinthSplat"
cp "${METALLIB}" "${MACOS}/instantgs_metal.metallib"
if [[ -f "${BUILD_DIR}/instantgs-heic-extract" ]]; then
    cp "${BUILD_DIR}/instantgs-heic-extract" "${MACOS}/instantgs-heic-extract"
    chmod +x "${MACOS}/instantgs-heic-extract"
fi
if [[ -f "${BUILD_DIR}/instantgs-vision-mask" ]]; then
    cp "${BUILD_DIR}/instantgs-vision-mask" "${MACOS}/instantgs-vision-mask"
    chmod +x "${MACOS}/instantgs-vision-mask"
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

rm -f "${RESOURCES}/AppIcon.icns" "${RESOURCES}/Plinth.icns" "${RESOURCES}/Assets.car"
PLINTH_ICON="${STUDIO_DIR}/Resources/Plinth.icon"
if [[ -d "${PLINTH_ICON}" ]] && xcrun --find actool >/dev/null 2>&1; then
    TMP_ICON_PLIST="$(mktemp -t plinth_icon_plist)"
    xcrun actool "${PLINTH_ICON}" \
        --compile "${RESOURCES}" \
        --output-format human-readable-text \
        --notices --warnings --errors \
        --output-partial-info-plist "${TMP_ICON_PLIST}" \
        --app-icon Plinth \
        --include-all-app-icons \
        --enable-on-demand-resources NO \
        --development-region en \
        --target-device mac \
        --minimum-deployment-target 15.0 \
        --platform macosx >/dev/null
    rm -f "${TMP_ICON_PLIST}"
elif [[ -f "${PLINTH_ICON}/Assets/black_smaller.png" ]]; then
    PY_BIN=""
    for cand in "${BUILD_DIR}/venv/bin/python" "$(command -v python3 || true)"; do
        if [[ -n "${cand}" && -x "${cand}" ]] && "${cand}" -c "import PIL" >/dev/null 2>&1; then
            PY_BIN="${cand}"
            break
        fi
    done
    if [[ -n "${PY_BIN}" ]]; then
        ICONSET="${BUILD_DIR}/_PlinthSplatIcon.iconset"
        BASE_PNG="${BUILD_DIR}/_plinth_icon_1024.png"
        rm -rf "${ICONSET}"
        mkdir -p "${ICONSET}"
        "${PY_BIN}" - "${PLINTH_ICON}/Assets/black_smaller.png" "${BASE_PNG}" <<'PYEOF'
import sys
from PIL import Image, ImageDraw

logo_path, out = sys.argv[1], sys.argv[2]
N = 1024
img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
mask = Image.new("L", (N, N), 0)
ImageDraw.Draw(mask).rounded_rectangle((100, 100, N - 100, N - 100), radius=190, fill=255)
bg = Image.new("RGBA", (N, N), (96, 47, 228, 255))
img.paste(bg, (0, 0), mask)
logo = Image.open(logo_path).convert("RGBA").resize((N - 200, N - 200), Image.LANCZOS)
img.paste(logo, (100, 100), Image.composite(logo.split()[3], Image.new("L", logo.size, 0), mask.crop((100, 100, N - 100, N - 100))))
img.save(out)
PYEOF
        for sz in 16 32 128 256 512; do
            sips -z "${sz}" "${sz}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
            sz2=$((sz * 2))
            sips -z "${sz2}" "${sz2}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
        done
        iconutil -c icns "${ICONSET}" -o "${RESOURCES}/Plinth.icns"
        rm -rf "${ICONSET}" "${BASE_PNG}"
    fi
fi

if [[ -f "${PLINTH_ICON}/Assets/black_smaller.png" ]]; then
    cp "${PLINTH_ICON}/Assets/black_smaller.png" "${RESOURCES}/PlinthLogo.png"
fi

# Optional local-only Plinth commercial fonts (never committed to the public repo,
# and excluded automatically when PLINTH_PUBLIC_RELEASE=1).
if [[ "${PLINTH_PUBLIC_RELEASE:-0}" != "1" ]]; then
    FONT_SRC="${PLINTH_FONTS_DIR:-/Users/markus/GIT/plinth/Shared/Resources/LicencedFont}"
    for font_file in \
        "${FONT_SRC}/MintGrotesk/Mint-Grotesk-Bold-V131.otf" \
        "${FONT_SRC}/Maison Mono Regular/MaisonMonoRegular.otf"; do
        if [[ -f "${font_file}" ]]; then
            cp "${font_file}" "${RESOURCES}/$(basename "${font_file}")"
        fi
    done
fi

SIGN_IDENTITY="${PLINTH_SIGN_IDENTITY:--}"
if [[ "${SIGN_IDENTITY}" == "-" ]]; then
    codesign --force --deep --sign - "${APP}"
else
    # Inside-out signing with hardened runtime & timestamp (Apple recommendation for Developer ID).
    if [[ -f "${MACOS}/instantgs_metal.metallib" ]]; then
        codesign --force --timestamp --sign "${SIGN_IDENTITY}" "${MACOS}/instantgs_metal.metallib"
    fi
    for helper in instantgs-heic-extract instantgs-vision-mask instantgs-sfm-metal PlinthSplat; do
        if [[ -f "${MACOS}/${helper}" ]]; then
            codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${MACOS}/${helper}"
        fi
    done
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${APP}"
    codesign --verify --deep --strict --verbose=2 "${APP}"
fi
echo "Built and signed ${APP} (identity: ${SIGN_IDENTITY}, public_release: ${PLINTH_PUBLIC_RELEASE:-0})"
