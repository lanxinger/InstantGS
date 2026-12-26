#!/usr/bin/env bash
set -euo pipefail

# Build, Developer-ID sign, verify, optionally notarize/staple (via `asc`),
# and package public release artifacts for Plinth Splat on Apple Silicon.
#
# Usage:
#   PLINTH_PUBLIC_RELEASE=1 PLINTH_NOTARIZE=1 OUT_DIR=/path/to/out bash metal/scripts/build_release.sh
#
# Environment variables:
#   BUILD_DIR            CMake build directory (default: build)
#   OUT_DIR              Output directory for release artifacts (default: dist/release)
#   PLINTH_PUBLIC_RELEASE 1 to exclude local commercial fonts (default: 1)
#   PLINTH_SIGN_IDENTITY Signing identity (default: "Developer ID Application: Plinth B.V. (7U4MTWHDL9)")
#   PLINTH_NOTARIZE      1 to submit, staple, and validate via `asc notarization` (default: 0)
#   ASC_PROFILE          Optional `asc` keychain profile name
#   PYTHON_BIN           Optional Python executable for building sdist/wheel

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/dist/release}"
export PLINTH_PUBLIC_RELEASE="${PLINTH_PUBLIC_RELEASE:-1}"
export PLINTH_SIGN_IDENTITY="${PLINTH_SIGN_IDENTITY:-Developer ID Application: Plinth B.V. (7U4MTWHDL9)}"
PLINTH_NOTARIZE="${PLINTH_NOTARIZE:-0}"
ASC_PROFILE="${ASC_PROFILE:-}"

VERSION="$(python3 -c '
import plistlib, sys
with open(sys.argv[1], "rb") as f:
    print(plistlib.load(f)["CFBundleShortVersionString"])
' "${ROOT_DIR}/metal/studio/Resources/Info.plist")"

echo "==> Building Plinth Splat v${VERSION} (public_release=${PLINTH_PUBLIC_RELEASE}, notarize=${PLINTH_NOTARIZE})"
echo "    BUILD_DIR=${BUILD_DIR}"
echo "    OUT_DIR=${OUT_DIR}"
echo "    SIGN_IDENTITY=${PLINTH_SIGN_IDENTITY}"

mkdir -p "${OUT_DIR}"

ASC_ARGS=(--no-telemetry)
if [[ -n "${ASC_PROFILE}" ]]; then
    ASC_ARGS+=(--profile "${ASC_PROFILE}")
fi

if [[ "${PLINTH_NOTARIZE}" == "1" ]]; then
    if ! command -v asc >/dev/null 2>&1; then
        echo "error: asc CLI not found in PATH (required when PLINTH_NOTARIZE=1)" >&2
        exit 1
    fi
fi

# 1. Configure & build native targets (respect existing generator if CMakeCache.txt exists)
if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}"
else
    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -G Ninja
fi
cmake --build "${BUILD_DIR}" --target \
    instantgs-train \
    instantgs-viewer \
    instantgs-heic-extract \
    instantgs-vision-mask \
    instantgs-sfm-metal \
    instantgs_studio_bridge \
    instantgs_metal \
    instantgs_metallib \
    -j

# 2. Bundle & Developer-ID sign .app bundles
WEBP_LIB=""
SHARPYUV_LIB=""
for cand in /opt/homebrew/opt/webp/lib/libwebp.a /usr/local/opt/webp/lib/libwebp.a; do
    if [[ -f "${cand}" ]]; then WEBP_LIB="${cand}"; break; fi
done
for cand in /opt/homebrew/opt/webp/lib/libsharpyuv.a /usr/local/opt/webp/lib/libsharpyuv.a; do
    if [[ -f "${cand}" ]]; then SHARPYUV_LIB="${cand}"; break; fi
done

bash "${ROOT_DIR}/metal/studio/build_studio_app.sh" "${BUILD_DIR}" "${ROOT_DIR}" "${WEBP_LIB}" "${SHARPYUV_LIB}"
bash "${ROOT_DIR}/metal/macos/build_app_bundle.sh" "${BUILD_DIR}" "${ROOT_DIR}"

# 3. Verify public-release font hygiene
if [[ "${PLINTH_PUBLIC_RELEASE}" == "1" ]]; then
    OTF_FOUND="$(find "${BUILD_DIR}/PlinthSplat.app/Contents/Resources" -name '*.otf' -print)"
    if [[ -n "${OTF_FOUND}" ]]; then
        echo "error: commercial .otf font found in public release bundle:" >&2
        echo "${OTF_FOUND}" >&2
        exit 1
    fi
    echo "    Font hygiene OK: zero .otf files in PlinthSplat.app"
fi

# 4. Verify zero non-system (/opt/homebrew or /usr/local) runtime dylib dependencies
check_no_homebrew_dylibs() {
    local bin="$1"
    if [[ ! -f "${bin}" ]]; then return 0; fi
    local bad
    bad="$(otool -L "${bin}" | tail -n +2 | awk '{print $1}' | grep -E '^(/opt/homebrew/|/usr/local/)' || true)"
    if [[ -n "${bad}" ]]; then
        echo "error: non-system runtime dylib dependency in ${bin}:" >&2
        echo "${bad}" >&2
        exit 1
    fi
}
for b in \
    "${BUILD_DIR}/PlinthSplat.app/Contents/MacOS/PlinthSplat" \
    "${BUILD_DIR}/PlinthSplat.app/Contents/MacOS/instantgs-sfm-metal" \
    "${BUILD_DIR}/InstantGS.app/Contents/MacOS/instantgs-viewer" \
    "${BUILD_DIR}/instantgs-train" \
    "${BUILD_DIR}/instantgs-viewer" \
    "${BUILD_DIR}/instantgs-heic-extract" \
    "${BUILD_DIR}/instantgs-vision-mask" \
    "${BUILD_DIR}/instantgs-sfm-metal"; do
    check_no_homebrew_dylibs "${b}"
done
echo "    Dylib hygiene OK: zero /opt/homebrew or /usr/local runtime dependencies"

# 5. Stage & Developer-ID sign standalone CLI binaries
CLI_STAGE="${OUT_DIR}/_cli_stage"
rm -rf "${CLI_STAGE}"
mkdir -p "${CLI_STAGE}/plinth-splat-v${VERSION}-macos-arm64"
CLI_DIR="${CLI_STAGE}/plinth-splat-v${VERSION}-macos-arm64"
for bin in instantgs-train instantgs-viewer instantgs-heic-extract instantgs-vision-mask instantgs-sfm-metal; do
    if [[ -f "${BUILD_DIR}/${bin}" ]]; then
        cp "${BUILD_DIR}/${bin}" "${CLI_DIR}/${bin}"
        chmod +x "${CLI_DIR}/${bin}"
        codesign --force --options runtime --timestamp --sign "${PLINTH_SIGN_IDENTITY}" "${CLI_DIR}/${bin}"
    fi
done
if [[ -f "${BUILD_DIR}/instantgs_metal.metallib" ]]; then
    cp "${BUILD_DIR}/instantgs_metal.metallib" "${CLI_DIR}/instantgs_metal.metallib"
    codesign --force --timestamp --sign "${PLINTH_SIGN_IDENTITY}" "${CLI_DIR}/instantgs_metal.metallib"
fi
if [[ -f "${BUILD_DIR}/sift.metallib" ]]; then
    cp "${BUILD_DIR}/sift.metallib" "${CLI_DIR}/sift.metallib"
    codesign --force --timestamp --sign "${PLINTH_SIGN_IDENTITY}" "${CLI_DIR}/sift.metallib"
fi

# 6. Helper for notarizing an .app bundle via `asc`
notarize_and_staple_app() {
    local app_path="$1"
    local final_zip="$2"
    local tmp_zip="${OUT_DIR}/_notary_$(basename "${app_path}").zip"
    rm -f "${tmp_zip}" "${final_zip}"

    echo "==> Packaging ${app_path} for notarization..."
    asc "${ASC_ARGS[@]}" notarization package --file "${app_path}" --output-path "${tmp_zip}"
    echo "==> Submitting $(basename "${tmp_zip}") via asc notarization..."
    asc "${ASC_ARGS[@]}" notarization submit --file "${tmp_zip}" --wait --output table
    echo "==> Stapling ${app_path}..."
    asc "${ASC_ARGS[@]}" notarization staple --file "${app_path}" --confirm --output table
    echo "==> Validating ${app_path}..."
    asc "${ASC_ARGS[@]}" notarization validate --file "${app_path}" --output table
    spctl --assess --type execute --verbose=4 "${app_path}"
    rm -f "${tmp_zip}"

    # Repackage the stapled .app so the release zip carries the offline ticket.
    asc "${ASC_ARGS[@]}" notarization package --file "${app_path}" --output-path "${final_zip}"
}

STUDIO_ZIP="${OUT_DIR}/PlinthSplat-v${VERSION}-macos-arm64.app.zip"
VIEWER_ZIP="${OUT_DIR}/InstantGS-v${VERSION}-macos-arm64.app.zip"
DMG_PATH="${OUT_DIR}/PlinthSplat-v${VERSION}-macos-arm64.dmg"
CLI_TAR="${OUT_DIR}/plinth-splat-v${VERSION}-macos-arm64.tar.gz"

if [[ "${PLINTH_NOTARIZE}" == "1" ]]; then
    notarize_and_staple_app "${BUILD_DIR}/PlinthSplat.app" "${STUDIO_ZIP}"
    notarize_and_staple_app "${BUILD_DIR}/InstantGS.app" "${VIEWER_ZIP}"

    # Notarize standalone CLI binaries (registers CDHashes online with Gatekeeper).
    CLI_NOTARY_ZIP="${OUT_DIR}/_notary_cli.zip"
    rm -f "${CLI_NOTARY_ZIP}"
    ditto -c -k --keepParent "${CLI_DIR}" "${CLI_NOTARY_ZIP}"
    echo "==> Submitting CLI binaries via asc notarization..."
    asc "${ASC_ARGS[@]}" notarization submit --file "${CLI_NOTARY_ZIP}" --wait --output table
    rm -f "${CLI_NOTARY_ZIP}"
else
    rm -f "${STUDIO_ZIP}" "${VIEWER_ZIP}"
    ditto -c -k --keepParent "${BUILD_DIR}/PlinthSplat.app" "${STUDIO_ZIP}"
    ditto -c -k --keepParent "${BUILD_DIR}/InstantGS.app" "${VIEWER_ZIP}"
fi

# 7. Build & sign DMG from the (stapled) PlinthSplat.app
DMG_STAGE="${OUT_DIR}/_dmg_stage"
rm -rf "${DMG_STAGE}" "${DMG_PATH}"
mkdir -p "${DMG_STAGE}"
cp -R "${BUILD_DIR}/PlinthSplat.app" "${DMG_STAGE}/PlinthSplat.app"
ln -s /Applications "${DMG_STAGE}/Applications"
hdiutil create -volname "Plinth Splat ${VERSION}" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${DMG_PATH}"
rm -rf "${DMG_STAGE}"
codesign --force --timestamp --sign "${PLINTH_SIGN_IDENTITY}" "${DMG_PATH}"

if [[ "${PLINTH_NOTARIZE}" == "1" ]]; then
    echo "==> Submitting $(basename "${DMG_PATH}") via asc notarization..."
    asc "${ASC_ARGS[@]}" notarization submit --file "${DMG_PATH}" --wait --output table
    echo "==> Stapling ${DMG_PATH}..."
    asc "${ASC_ARGS[@]}" notarization staple --file "${DMG_PATH}" --confirm --output table
    echo "==> Validating ${DMG_PATH}..."
    asc "${ASC_ARGS[@]}" notarization validate --file "${DMG_PATH}" --output table
fi

# 8. Package CLI tarball
rm -f "${CLI_TAR}"
COPYFILE_DISABLE=1 tar -C "${CLI_STAGE}" -czf "${CLI_TAR}" "plinth-splat-v${VERSION}-macos-arm64"
rm -rf "${CLI_STAGE}"

# 9. Optional Python sdist + wheel
PY_BIN="${PYTHON_BIN:-}"
if [[ -z "${PY_BIN}" ]]; then
    for cand in \
        "/Users/markus/.gemini/antigravity/scratch/InstantGS/build/venv/bin/python" \
        "${BUILD_DIR}/venv/bin/python"; do
        if [[ -x "${cand}" ]] && "${cand}" -c "import build, wheel" >/dev/null 2>&1; then
            PY_BIN="${cand}"
            break
        fi
    done
fi
if [[ -n "${PY_BIN}" ]]; then
    echo "==> Building Python sdist & wheel with ${PY_BIN}..."
    PY_OUT="${OUT_DIR}/_py_dist"
    rm -rf "${PY_OUT}"
    mkdir -p "${PY_OUT}"
    "${PY_BIN}" -m build --sdist --wheel --outdir "${PY_OUT}" "${ROOT_DIR}/metal/python"
    cp "${PY_OUT}"/* "${OUT_DIR}/"
    rm -rf "${PY_OUT}"
else
    echo "==> Skipping Python sdist/wheel (set PYTHON_BIN to a venv with 'build' and 'wheel')"
fi

echo "==> Release artifacts ready in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
