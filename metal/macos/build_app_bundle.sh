#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
SRC_DIR="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"

APP="${BUILD_DIR}/InstantGS.app"
MACOS="${APP}/Contents/MacOS"
RESOURCES="${APP}/Contents/Resources"
ICONSET="${BUILD_DIR}/_AppIcon.iconset"

if [[ ! -f "${BUILD_DIR}/instantgs-viewer" ]]; then
    echo "error: ${BUILD_DIR}/instantgs-viewer not found" >&2
    exit 1
fi
if [[ ! -f "${BUILD_DIR}/instantgs_metal.metallib" ]]; then
    echo "error: ${BUILD_DIR}/instantgs_metal.metallib not found" >&2
    exit 1
fi

rm -rf "${APP}" "${ICONSET}"
mkdir -p "${MACOS}" "${RESOURCES}" "${ICONSET}"

cp "${BUILD_DIR}/instantgs-viewer" "${MACOS}/instantgs-viewer"
chmod +x "${MACOS}/instantgs-viewer"
cp "${BUILD_DIR}/instantgs_metal.metallib" "${MACOS}/instantgs_metal.metallib"
if [[ -d "${BUILD_DIR}/fonts" ]]; then
    cp -R "${BUILD_DIR}/fonts" "${RESOURCES}/fonts"
elif [[ -d "${SRC_DIR}/viewer/third_party/inter" ]]; then
    cp -R "${SRC_DIR}/viewer/third_party/inter" "${RESOURCES}/fonts"
fi
cp "${SRC_DIR}/metal/macos/Info.plist" "${APP}/Contents/Info.plist"

# Pick a Python with Pillow if available, else fall back to /usr/bin/python3? Actually build/venv has Pillow.
PY_BIN=""
for cand in "${BUILD_DIR}/venv/bin/python" "$(command -v python3 || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]] && "${cand}" -c "import PIL" >/dev/null 2>&1; then
        PY_BIN="${cand}"
        break
    fi
done

if [[ -n "${PY_BIN}" ]]; then
    BASE_PNG="${BUILD_DIR}/_app_icon_1024.png"
    "${PY_BIN}" - "${BASE_PNG}" <<'PYEOF'
import math, sys
from PIL import Image, ImageDraw, ImageFilter

out = sys.argv[1]
N = 1024
img = Image.new("RGBA", (N, N), (0, 0, 0, 0))

# Dark slate rounded square base
mask = Image.new("L", (N, N), 0)
ImageDraw.Draw(mask).rounded_rectangle((64, 64, N - 64, N - 64), radius=210, fill=255)
base = Image.new("RGBA", (N, N), (14, 19, 26, 255))
# Subtle vertical gradient
grad = Image.new("RGBA", (N, N), (0, 0, 0, 0))
gd = ImageDraw.Draw(grad)
for y in range(64, N - 64):
    t = (y - 64) / float(N - 128)
    r = int(20 * (1 - t) + 11 * t)
    g = int(28 * (1 - t) + 15 * t)
    b = int(38 * (1 - t) + 22 * t)
    gd.line([(64, y), (N - 64, y)], fill=(r, g, b, 255))
base.alpha_composite(grad)
img.paste(base, (0, 0), mask)

# Glowing overlapping Gaussian splat ellipses
glow = Image.new("RGBA", (N, N), (0, 0, 0, 0))
splats = [
    (430, 470, 210, 125, -26, (72, 224, 190, 210)),
    (595, 535, 220, 130, 28, (56, 178, 255, 195)),
    (515, 420, 150, 95, 10, (160, 255, 225, 220)),
    (505, 595, 170, 100, -14, (123, 233, 205, 170)),
]
for cx, cy, rx, ry, ang, col in splats:
    layer = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=col)
    layer = layer.rotate(ang, center=(cx, cy), resample=Image.BICUBIC)
    layer = layer.filter(ImageFilter.GaussianBlur(radius=42))
    glow.alpha_composite(layer)

# Crisp bright core highlights
core = Image.new("RGBA", (N, N), (0, 0, 0, 0))
ImageDraw.Draw(core).ellipse((450, 450, 574, 574), fill=(235, 255, 248, 230))
core = core.filter(ImageFilter.GaussianBlur(radius=18))
glow.alpha_composite(core)

img.paste(glow, (0, 0), Image.composite(glow.split()[3], Image.new("L", (N, N), 0), mask))

# Subtle rim border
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
    rm -f "${BASE_PNG}"
fi
rm -rf "${ICONSET}"

SIGN_IDENTITY="${PLINTH_SIGN_IDENTITY:--}"
if [[ "${SIGN_IDENTITY}" == "-" ]]; then
    codesign --force --deep --sign - "${APP}"
else
    if [[ -f "${MACOS}/instantgs_metal.metallib" ]]; then
        codesign --force --timestamp --sign "${SIGN_IDENTITY}" "${MACOS}/instantgs_metal.metallib"
    fi
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${MACOS}/instantgs-viewer"
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${APP}"
    codesign --verify --deep --strict --verbose=2 "${APP}"
fi
echo "Built and signed ${APP} (identity: ${SIGN_IDENTITY})"
