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
    -o "${MACOS}/PlinthSplat" \
    "${LINK_ARGS[@]}"

chmod +x "${MACOS}/PlinthSplat"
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
else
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
        "${PY_BIN}" - "${BASE_PNG}" <<'PYEOF'
import sys
from PIL import Image, ImageDraw, ImageFilter

out = sys.argv[1]
N = 1024
img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
mask = Image.new("L", (N, N), 0)
ImageDraw.Draw(mask).rounded_rectangle((64, 64, N - 64, N - 64), radius=210, fill=255)
base = Image.new("RGBA", (N, N), (14, 19, 26, 255))
grad = Image.new("RGBA", (N, N), (0, 0, 0, 0))
gd = ImageDraw.Draw(grad)
for y in range(64, N - 64):
    t = (y - 64) / float(N - 128)
    gd.line([(64, y), (N - 64, y)], fill=(int(20*(1-t)+11*t), int(28*(1-t)+15*t), int(38*(1-t)+22*t), 255))
base.alpha_composite(grad)
img.paste(base, (0, 0), mask)
glow = Image.new("RGBA", (N, N), (0, 0, 0, 0))
for cx, cy, rx, ry, ang, col in [
    (430, 470, 210, 125, -26, (72, 224, 190, 210)),
    (595, 535, 220, 130, 28, (56, 178, 255, 195)),
    (515, 420, 150, 95, 10, (160, 255, 225, 220)),
    (505, 595, 170, 100, -14, (123, 233, 205, 170)),
]:
    layer = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=col)
    layer = layer.rotate(ang, center=(cx, cy), resample=Image.BICUBIC)
    layer = layer.filter(ImageFilter.GaussianBlur(radius=42))
    glow.alpha_composite(layer)
core = Image.new("RGBA", (N, N), (0, 0, 0, 0))
ImageDraw.Draw(core).ellipse((450, 450, 574, 574), fill=(235, 255, 248, 230))
core = core.filter(ImageFilter.GaussianBlur(radius=18))
glow.alpha_composite(core)
img.paste(glow, (0, 0), Image.composite(glow.split()[3], Image.new("L", (N, N), 0), mask))
rim = Image.new("RGBA", (N, N), (0, 0, 0, 0))
ImageDraw.Draw(rim).rounded_rectangle((66, 66, N - 66, N - 66), radius=208, outline=(123, 233, 205, 95), width=6)
img.alpha_composite(rim)
img.save(out)
PYEOF
        for sz in 16 32 128 256 512; do
            sips -z "${sz}" "${sz}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
            sz2=$((sz * 2))
            sips -z "${sz2}" "${sz2}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
        done
        iconutil -c icns "${ICONSET}" -o "${RESOURCES}/AppIcon.icns"
        rm -rf "${ICONSET}" "${BASE_PNG}"
    fi
fi

codesign --force --deep --sign - "${APP}"
echo "Built and signed ${APP}"
