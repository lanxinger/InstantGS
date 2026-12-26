#!/usr/bin/env python3
"""One-command Apple capture (Video / Polycam / ARKit / Record3D / Object Capture / COLMAP) to 3DGS + USDZ pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".mkv", ".avi"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
SFM_CAMERA_MODELS = ("OPENCV", "OPENCV_FISHEYE", "SIMPLE_RADIAL", "RADIAL", "PINHOLE")


def _find_tool(name: str) -> Optional[str]:
    for cand in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}", f"/usr/bin/{name}"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return shutil.which(name)


def find_train_binary(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"instantgs-train binary not found: {p}")
        return p
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / "build" / "instantgs-train",
        Path.cwd() / "build" / "instantgs-train",
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("instantgs-train")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate instantgs-train (build with CMake or pass --train-bin)")


def quat_to_mat3(qx: float, qy: float, qz: float, qw: float) -> list[list[float]]:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]


def convert_record3d(src: Path, out_dir: Path) -> Path:
    """Converts a Record3D export (metadata + rgbd/) into Nerfstudio transforms.json + PNG16 depth."""
    meta_path = src / "metadata"
    rgbd_dir = src / "rgbd"
    meta = json.loads(meta_path.read_text())
    w = int(meta["w"])
    h = int(meta["h"])
    K = meta.get("K", [1, 0, 0, 0, 1, 0, 0, 0, 1])
    # Record3D stores 3x3 column-major K.
    fx = float(K[0])
    fy = float(K[4])
    cx = float(K[6])
    cy = float(K[7])
    poses = meta.get("poses", [])

    conv_dir = out_dir / "_record3d_converted"
    if conv_dir.is_symlink() or conv_dir.is_file():
        conv_dir.unlink()
    elif conv_dir.exists():
        shutil.rmtree(conv_dir)
    img_dir = conv_dir / "images"
    dep_dir = conv_dir / "depths"
    img_dir.mkdir(parents=True, exist_ok=True)
    dep_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for i, p in enumerate(poses):
        # Record3D pose: [qx, qy, qz, qw, tx, ty, tz] in OpenGL camera-to-world convention.
        img_src = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = rgbd_dir / f"{i}{ext}"
            if cand.is_file():
                img_src = cand
                break
        if img_src is None:
            continue
        img_dst = img_dir / img_src.name
        if not img_dst.exists():
            os.symlink(img_src.resolve(), img_dst)

        qx, qy, qz, qw, tx, ty, tz = [float(v) for v in p[:7]]
        R = quat_to_mat3(qx, qy, qz, qw)
        c2w = [
            [R[0][0], R[0][1], R[0][2], tx],
            [R[1][0], R[1][1], R[1][2], ty],
            [R[2][0], R[2][1], R[2][2], tz],
            [0.0, 0.0, 0.0, 1.0],
        ]
        frame = {
            "file_path": f"images/{img_src.name}",
            "transform_matrix": c2w,
        }
        dep_src = rgbd_dir / f"{i}.depth"
        if dep_src.is_file():
            try:
                import numpy as np
                from PIL import Image
                import liblzfse  # type: ignore

                raw = liblzfse.decompress(dep_src.read_bytes())
                depth_f32 = np.frombuffer(raw, dtype=np.float32)
                dw = int(meta.get("dw", w))
                dh = int(meta.get("dh", h))
                if depth_f32.size == dw * dh:
                    depth_mm = np.clip(depth_f32.reshape(dh, dw) * 1000.0, 0.0, 65535.0).astype(np.uint16)
                    dep_dst = dep_dir / f"{i}.png"
                    Image.fromarray(depth_mm).save(dep_dst)
                    frame["depth_file_path"] = f"depths/{i}.png"
            except Exception:
                pass
        frames.append(frame)

    if not frames:
        raise RuntimeError(f"No usable RGB frames found in Record3D export: {src}")

    tf = {
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "w": w,
        "h": h,
        "depth_unit_scale_factor": 0.001,
        "frames": frames,
    }
    (conv_dir / "transforms.json").write_text(json.dumps(tf, indent=2))
    return conv_dir


def find_ffmpeg() -> str:
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.isfile(cand):
            return cand
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg not found (install via 'brew install ffmpeg')")


def frame_sharpness_laplacian(img_path: Path) -> float:
    """Computes variance of the discrete 4-neighbor Laplacian on downscaled grayscale image."""
    import numpy as np
    from PIL import Image

    with Image.open(img_path) as im:
        gray = im.convert("L")
        if max(gray.size) > 640:
            scale = 640.0 / float(max(gray.size))
            gray = gray.resize((max(8, int(gray.width * scale)), max(8, int(gray.height * scale))))
        arr = np.asarray(gray, dtype=np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        4.0 * arr[1:-1, 1:-1]
        - arr[:-2, 1:-1]
        - arr[2:, 1:-1]
        - arr[1:-1, :-2]
        - arr[1:-1, 2:]
    )
    return float(np.var(lap))


_SFM_WORK_MARKER = ".instantgs_sfm_work"


def _paths_overlap(a: Path, b: Path) -> bool:
    """Returns True if resolved paths are equal or one is nested inside the other."""
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _validate_owned_or_empty_dir(work_dir: Path) -> None:
    """Refuses to overwrite or delete a pre-existing directory not owned by staging."""
    if not work_dir.exists() and not work_dir.is_symlink():
        return
    if work_dir.is_symlink() or not work_dir.is_dir():
        raise ValueError(
            f"Refusing to delete unowned existing path {work_dir}. Choose a fresh output directory."
        )
    if (work_dir / _SFM_WORK_MARKER).is_file():
        return
    if any(work_dir.iterdir()):
        raise ValueError(
            f"Refusing to delete unowned existing directory {work_dir}. Choose a fresh output directory."
        )


def extract_sharp_video_frames(video_path: Path, out_dir: Path, fps: float = 2.0, max_frames: int = 150) -> Path:
    """Extracts candidate frames with ffmpeg and keeps the sharpest frame per temporal bin."""
    ffmpeg = find_ffmpeg()
    raw_dir = out_dir / "_video_raw_frames"
    work_dir = out_dir / "video_frames"
    img_dir = work_dir / "images"
    if _paths_overlap(video_path, raw_dir) or _paths_overlap(video_path, work_dir):
        raise ValueError(
            f"Output staging directory under {out_dir} overlaps input video {video_path}. "
            "Choose an output directory outside the input."
        )
    for d in (raw_dir, img_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={max(0.1, float(fps)):.4f}",
        "-q:v", "2",
        str(raw_dir / "frame_%05d.jpg"),
    ]
    subprocess.check_call(cmd)
    raw_frames = sorted(raw_dir.glob("frame_*.jpg"))
    if not raw_frames:
        raise RuntimeError(f"ffmpeg extracted zero frames from {video_path}")

    max_f = max(1, int(max_frames))
    if len(raw_frames) <= max_f:
        selected = raw_frames
    else:
        selected = []
        n = len(raw_frames)
        for b in range(max_f):
            lo = (b * n) // max_f
            hi = max(lo + 1, ((b + 1) * n) // max_f)
            best = max(raw_frames[lo:hi], key=frame_sharpness_laplacian)
            selected.append(best)

    for idx, src_f in enumerate(selected):
        shutil.move(str(src_f), str(img_dir / f"frame_{idx:05d}.jpg"))
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[capture_to_splat] Extracted {len(selected)} sharp frames (from {len(raw_frames)} candidates) -> {img_dir}")
    return work_dir


def find_heic_extract_binary(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / "build" / "instantgs-heic-extract",
        repo_root / "build" / "PlinthSplat.app" / "Contents" / "MacOS" / "instantgs-heic-extract",
        repo_root / "build" / "InstantGSStudio.app" / "Contents" / "MacOS" / "instantgs-heic-extract",
        Path.cwd() / "build" / "instantgs-heic-extract",
        Path(__file__).resolve().parent / "instantgs-heic-extract",
        Path(__file__).resolve().parent.parent / "MacOS" / "instantgs-heic-extract",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    found = shutil.which("instantgs-heic-extract")
    if found:
        return Path(found)
    return None


def _is_plinth_sidecar_depth(name: str) -> bool:
    low = name.lower()
    return low.endswith("_depth.tif") or low.endswith("_depth.tiff")


def discover_unposed_images(src: Path) -> list[Path]:
    """Lists unposed photo files in src/images (if present) or directly in src."""
    search_dir = (src / "images") if (src / "images").is_dir() else src
    if not search_dir.is_dir():
        return []
    out = [
        p for p in sorted(search_dir.iterdir(), key=lambda x: x.name)
        if p.is_file()
        and not p.name.startswith(".")
        and not _is_plinth_sidecar_depth(p.name)
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return out


def _convert_image_to_jpeg(src: Path, dst: Path) -> None:
    """Converts HEIC/HEIF/WebP/TIFF to JPEG, preferring macOS sips (preserves EXIF)."""
    sips = _find_tool("sips")
    if sips and src.suffix.lower() in {".heic", ".heif", ".tif", ".tiff", ".webp"}:
        res = subprocess.run(
            [sips, "-s", "format", "jpeg", "-s", "formatOptions", "95", str(src), "--out", str(dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return
    from PIL import Image

    with Image.open(src) as im:
        exif = im.info.get("exif")
        rgb = im.convert("RGB")
        if exif:
            rgb.save(dst, format="JPEG", quality=95, exif=exif)
        else:
            rgb.save(dst, format="JPEG", quality=95)


def prepare_unposed_images(
    src: Path,
    out_dir: Path,
    max_frames: int = 0,
    blur_filter: bool = False,
) -> tuple[Path, int]:
    """Stages unposed photos into out_dir/sfm_work/images (converting HEIC/TIFF/WebP, optional blur filter)."""
    imgs = discover_unposed_images(src)
    if len(imgs) < 2:
        raise RuntimeError(f"Need at least 2 images for pose estimation; found {len(imgs)} in {src}")

    search_dir = (src / "images") if (src / "images").is_dir() else src
    work_dir = out_dir / "sfm_work"
    if _paths_overlap(work_dir, src) or _paths_overlap(work_dir, search_dir):
        raise ValueError(
            f"Output staging directory {work_dir} overlaps input photos in {src}. "
            "Choose an output directory outside the source photos."
        )
    for p in imgs:
        if _paths_overlap(work_dir, p) or _paths_overlap(work_dir, p.parent):
            raise ValueError(
                f"Output staging directory {work_dir} overlaps input photo {p}. "
                "Choose an output directory outside the source photos."
            )
    _validate_owned_or_empty_dir(work_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".sfm_work_stage_", dir=out_dir))
    img_dir = stage_dir / "images"
    dep_dir = stage_dir / "depths"
    try:
        (stage_dir / _SFM_WORK_MARKER).write_text("instantgs\n")
        img_dir.mkdir(parents=True, exist_ok=True)

        # First stage/convert so sharpness scoring works even for HEIC/HEIF.
        # Enforce unique lowercased stems across all extensions so COLMAP loader and
        # neural/Plinth depth maps (<stem>.npy) never collide for mixed-format inputs.
        heic_extract = find_heic_extract_binary()
        has_heic_or_sidecar = any(p.suffix.lower() in {".heic", ".heif"} for p in imgs)
        if not has_heic_or_sidecar and search_dir.is_dir():
            for sp in search_dir.iterdir():
                low = sp.name.lower()
                if _is_plinth_sidecar_depth(low) or low.endswith("_gravity.txt"):
                    has_heic_or_sidecar = True
                    break

        staged: list[Path] = []
        used_stems: set[str] = set()
        batch_entries: list[dict[str, object]] = []
        for idx, p in enumerate(imgs):
            ext = p.suffix.lower()
            stem = p.stem
            target_ext = ext if ext in {".jpg", ".jpeg", ".png"} else ".jpg"
            cand_stem = stem
            if cand_stem.lower() in used_stems:
                cand_stem = f"{stem}_{idx:04d}"
                suffix_n = 1
                while cand_stem.lower() in used_stems:
                    cand_stem = f"{stem}_{idx:04d}_{suffix_n}"
                    suffix_n += 1
            used_stems.add(cand_stem.lower())
            dst = img_dir / f"{cand_stem}{target_ext}"
            if heic_extract and has_heic_or_sidecar:
                dep_dir.mkdir(parents=True, exist_ok=True)
                skip_img = ext in {".jpg", ".jpeg", ".png"}
                if skip_img:
                    try:
                        os.symlink(p.resolve(), dst)
                    except OSError:
                        shutil.copy2(p, dst)
                batch_entries.append({
                    # Keep logical (non-resolved) path so sibling sidecars (<stem>_depth.TIF / _gravity.TXT)
                    # are discovered even when the input directory contains symlinked photos.
                    "src": os.path.abspath(str(p)),
                    "dst_image": str(dst),
                    "dst_depth": str(dep_dir / f"{cand_stem}.npy"),
                    "stem": cand_stem,
                    "skip_image_write": skip_img,
                })
            elif ext in {".jpg", ".jpeg", ".png"}:
                try:
                    os.symlink(p.resolve(), dst)
                except OSError:
                    shutil.copy2(p, dst)
            else:
                _convert_image_to_jpeg(p, dst)
            staged.append(dst)

        if batch_entries and heic_extract:
            manifest_path = stage_dir / "_heic_manifest.json"
            meta_out = stage_dir / "plinth_meta.json"
            manifest_path.write_text(json.dumps(batch_entries))
            try:
                subprocess.check_call([
                    str(heic_extract),
                    "--batch-manifest", str(manifest_path),
                    "--out-meta", str(meta_out),
                ])
            finally:
                manifest_path.unlink(missing_ok=True)
            if dep_dir.is_dir() and not any(dep_dir.glob("*.npy")):
                shutil.rmtree(dep_dir, ignore_errors=True)
            if meta_out.is_file():
                try:
                    pm = json.loads(meta_out.read_text())
                    if pm.get("has_depth") or pm.get("has_gravity"):
                        print(
                            f"[capture_to_splat] Extracted Plinth HEIC metadata: "
                            f"{pm.get('depth_count', 0)} depth ({pm.get('metric_depth_count', 0)} metric), "
                            f"{pm.get('gravity_count', 0)} gravity"
                        )
                except Exception:
                    pass

        if blur_filter and len(staged) > 4:
            scores = [frame_sharpness_laplacian(p) for p in staged]
            sorted_scores = sorted(scores)
            median = sorted_scores[len(sorted_scores) // 2]
            thresh = 0.35 * median
            kept = [p for p, sc in zip(staged, scores) if sc >= thresh]
            min_keep = max(2, len(staged) // 2)
            if len(kept) < min_keep:
                order = sorted(range(len(staged)), key=lambda i: scores[i], reverse=True)[:min_keep]
                keep_set = {staged[i] for i in order}
            else:
                keep_set = set(kept)
            dropped = 0
            for p in staged:
                if p not in keep_set:
                    p.unlink(missing_ok=True)
                    (dep_dir / f"{p.stem}.npy").unlink(missing_ok=True)
                    dropped += 1
            staged = [p for p in staged if p in keep_set]
            if dropped > 0:
                print(f"[capture_to_splat] Blur filter dropped {dropped} blurry images ({len(staged)} kept)")

        max_f = int(max_frames)
        if max_f > 0 and len(staged) > max_f:
            selected: list[Path] = []
            n = len(staged)
            for b in range(max_f):
                lo = (b * n) // max_f
                hi = max(lo + 1, ((b + 1) * n) // max_f)
                best = max(staged[lo:hi], key=frame_sharpness_laplacian)
                selected.append(best)
            keep_set = set(selected)
            for p in staged:
                if p not in keep_set:
                    p.unlink(missing_ok=True)
                    (dep_dir / f"{p.stem}.npy").unlink(missing_ok=True)
            staged = selected

        # Re-validate right before swap so we never clobber an unowned dir.
        _validate_owned_or_empty_dir(work_dir)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        stage_dir.rename(work_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    print(f"[capture_to_splat] Staged {len(staged)} unposed images -> {work_dir / 'images'}")
    return work_dir, len(staged)


def _count_colmap_registered_images(model_dir: Path) -> int:
    images_bin = model_dir / "images.bin"
    if images_bin.is_file() and images_bin.stat().st_size >= 8:
        import struct
        with images_bin.open("rb") as f:
            return int(struct.unpack("<Q", f.read(8))[0])
    images_txt = model_dir / "images.txt"
    if images_txt.is_file():
        count = 0
        expect_pts = False
        for raw in images_txt.read_text().splitlines():
            s = raw.strip()
            if s.startswith("#"):
                continue
            if expect_pts:
                expect_pts = False
                continue
            if not s:
                continue
            count += 1
            expect_pts = True
        return count
    return 0


def _select_largest_sparse_component(sparse_dir: Path) -> int:
    """Ensures sparse/0 holds the component with the most registered views."""
    components: list[tuple[int, Path]] = []
    for child in sorted(sparse_dir.iterdir()):
        if not child.is_dir():
            continue
        has_cam = (child / "cameras.bin").is_file() or (child / "cameras.txt").is_file()
        has_img = (child / "images.bin").is_file() or (child / "images.txt").is_file()
        if has_cam and has_img:
            components.append((_count_colmap_registered_images(child), child))
    if not components:
        raise RuntimeError(f"SfM produced no valid sparse reconstruction in {sparse_dir}")
    components.sort(key=lambda t: t[0], reverse=True)
    best_n, best_dir = components[0]
    target = sparse_dir / "0"
    if best_dir != target:
        backup = sparse_dir / "_orig_0"
        if backup.exists():
            shutil.rmtree(backup)
        if target.exists():
            target.rename(backup)
        best_dir.rename(target)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        print(f"[capture_to_splat] Selected largest SfM component ({best_n} registered views) -> {target}")
    return best_n


_COLMAP_CAPS_CACHE: dict[str, dict[str, bool]] = {}


def find_sfm_metal_binary(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return p
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / "build" / "instantgs-sfm-metal",
        repo_root / "build" / "PlinthSplat.app" / "Contents" / "MacOS" / "instantgs-sfm-metal",
        repo_root / "build" / "InstantGSStudio.app" / "Contents" / "MacOS" / "instantgs-sfm-metal",
        Path.cwd() / "build" / "instantgs-sfm-metal",
        Path(__file__).resolve().parent / "instantgs-sfm-metal",
        Path(__file__).resolve().parent.parent / "MacOS" / "instantgs-sfm-metal",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    found = shutil.which("instantgs-sfm-metal")
    return Path(found) if found else None


def probe_colmap_capabilities(colmap_bin: str) -> dict[str, bool]:
    cached = _COLMAP_CAPS_CACHE.get(colmap_bin)
    if cached is not None:
        return cached
    caps = {"is_metal": False, "has_global_mapper": False}
    try:
        res = subprocess.run([colmap_bin, "-h"], capture_output=True, text=True, timeout=10)
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        caps["is_metal"] = "with Metal" in text
        caps["has_global_mapper"] = "global_mapper" in text
    except Exception:
        pass
    _COLMAP_CAPS_CACHE[colmap_bin] = caps
    return caps


def find_colmap_binary(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        if os.path.isfile(explicit) and os.access(explicit, os.X_OK):
            return explicit
        return None
    env_bin = os.environ.get("COLMAP_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin

    candidates: list[str] = []
    for name in ("colmap-metal", "colmap"):
        found = shutil.which(name)
        if found and found not in candidates:
            candidates.append(found)
    for fixed in (
        "/opt/homebrew/bin/colmap",
        "/usr/local/bin/colmap",
        "/Users/markus/GIT/colmap-metal/build-mac/mvs-ON/src/colmap/exe/colmap",
        "/Users/markus/GIT/colmap-metal/build-mac/mvs-OFF/src/colmap/exe/colmap",
        "/Users/markus/GIT/colmap-metal/build-metal/src/colmap/exe/colmap",
        "/Users/markus/GIT/colmap-metal/install/bin/colmap",
    ):
        if os.path.isfile(fixed) and os.access(fixed, os.X_OK) and fixed not in candidates:
            candidates.append(fixed)
    if not candidates:
        return None
    # Prefer Metal-enabled colmap builds over CPU-only builds.
    for c in candidates:
        if probe_colmap_capabilities(c)["is_metal"]:
            return c
    return candidates[0]


def _remap_plinth_after_colmap_sparse(work_dir: Path, name_map_path: Path) -> None:
    """Remaps plinth_meta.json and depths/*.npy via fresh staging dicts/dirs to avoid collisions."""
    if not name_map_path.is_file():
        return
    name_map = json.loads(name_map_path.read_text())
    dep_dir = work_dir / "depths"
    if dep_dir.is_dir():
        remapped_dep = work_dir / "_depths_cs_remap"
        if remapped_dep.exists():
            shutil.rmtree(remapped_dep)
        remapped_dep.mkdir(parents=True, exist_ok=True)
        for pub_name, info in name_map.items():
            orig_stem = info.get("orig_stem", "")
            pub_stem = Path(pub_name).stem
            src_d = dep_dir / f"{orig_stem}.npy"
            if src_d.is_file():
                dst_d = remapped_dep / f"{pub_stem}.npy"
                shutil.copy2(src_d, dst_d)
        if any(remapped_dep.glob("*.npy")):
            old_dep = work_dir / "_depths_pre_cs"
            if old_dep.exists():
                shutil.rmtree(old_dep)
            dep_dir.rename(old_dep)
            remapped_dep.rename(dep_dir)
            shutil.rmtree(old_dep, ignore_errors=True)
        else:
            shutil.rmtree(remapped_dep, ignore_errors=True)
    meta_path = work_dir / "plinth_meta.json"
    if meta_path.is_file():
        pm = json.loads(meta_path.read_text())
        orig_by_name = dict(pm.get("by_name", {}))
        orig_by_stem = dict(pm.get("by_stem", {}))
        new_by_name: dict[str, dict] = {}
        new_by_stem: dict[str, dict] = {}
        for pub_name, info in name_map.items():
            orig_name = info.get("orig_name", "")
            orig_stem = info.get("orig_stem", "")
            pub_stem = Path(pub_name).stem
            entry = orig_by_name.get(orig_name) or orig_by_stem.get(orig_stem)
            if not entry:
                continue
            alias = dict(entry)
            alias["image_name"] = pub_name
            alias["stem"] = pub_stem
            if alias.get("has_depth") and (dep_dir / f"{pub_stem}.npy").is_file():
                alias["depth_name"] = f"{pub_stem}.npy"
            new_by_name[pub_name] = alias
            new_by_stem[pub_stem] = alias
        pm["by_name"] = new_by_name
        pm["by_stem"] = new_by_stem
        meta_path.write_text(json.dumps(pm, indent=2, sort_keys=True))


def _remap_masks_after_colmap_sparse(dataset_dir: Path, masks_dir_str: str) -> Optional[str]:
    """Aliases explicit masks from original filenames to ColmapSparse 000001.jpg names."""
    name_map_path = dataset_dir / "_cs_name_map.json"
    if not name_map_path.is_file():
        return masks_dir_str
    src_masks = Path(masks_dir_str)
    if not src_masks.is_dir():
        return masks_dir_str
    name_map = json.loads(name_map_path.read_text())
    dst_masks = dataset_dir / "masks"
    same_dir = src_masks.resolve() == dst_masks.resolve()
    staging_masks = dataset_dir / "_masks_cs_remap"
    if staging_masks.exists():
        shutil.rmtree(staging_masks)
    staging_masks.mkdir(parents=True, exist_ok=True)
    # Build stem -> mask file lookup (case-insensitive).
    by_stem: dict[str, Path] = {}
    for mp in sorted(src_masks.iterdir()):
        if mp.is_file() and not mp.name.startswith("."):
            by_stem.setdefault(mp.stem.lower(), mp)
            by_stem.setdefault(mp.name.lower(), mp)
    copied = 0
    for pub_name, info in name_map.items():
        orig_name = info.get("orig_name", "")
        orig_stem = info.get("orig_stem", "")
        pub_stem = Path(pub_name).stem
        mp = (
            by_stem.get(orig_name.lower())
            or by_stem.get(orig_stem.lower())
            or by_stem.get(f"{orig_name}.png".lower())
        )
        if mp is not None:
            dst = staging_masks / f"{pub_stem}{mp.suffix}"
            if same_dir:
                shutil.copy2(mp, dst)
            else:
                try:
                    os.symlink(mp.resolve(), dst)
                except OSError:
                    shutil.copy2(mp, dst)
            copied += 1
    if copied == 0:
        shutil.rmtree(staging_masks, ignore_errors=True)
        return masks_dir_str
    old_masks = dataset_dir / "_masks_pre_cs"
    if old_masks.exists():
        shutil.rmtree(old_masks)
    if dst_masks.exists():
        dst_masks.rename(old_masks)
    staging_masks.rename(dst_masks)
    if old_masks.exists():
        shutil.rmtree(old_masks, ignore_errors=True)
    print(f"[capture_to_splat] Remapped {copied} masks to ColmapSparse names -> {dst_masks}")
    return str(dst_masks)


def _build_mask_lookup(mask_dir: Path) -> tuple[dict[str, str], dict[str, Path]]:
    """Loads optional BiRefNet manifest map plus case-insensitive stem/name lookup."""
    manifest_map: dict[str, str] = {}
    manifest_path = mask_dir / ".birefnet_cache_manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text())
            raw_map = data.get("mask_map", {})
            if isinstance(raw_map, dict):
                manifest_map = {str(k): str(v) for k, v in raw_map.items()}
        except Exception:
            pass
    by_stem: dict[str, Path] = {}
    for mp in sorted(mask_dir.rglob("*")):
        if mp.is_file() and not mp.name.startswith(".") and mp.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
            by_stem.setdefault(mp.stem.lower(), mp)
            by_stem.setdefault(mp.name.lower(), mp)
    return manifest_map, by_stem


def _resolve_mask_for_image(
    img_p: Path,
    mask_dir: Path,
    manifest_map: dict[str, str],
    by_stem: dict[str, Path],
) -> Optional[Path]:
    canon = str(img_p.resolve())
    rel_m = manifest_map.get(canon)
    if rel_m:
        cand = mask_dir / rel_m
        if cand.is_file():
            return cand
    return (
        by_stem.get(img_p.name.lower())
        or by_stem.get(img_p.stem.lower())
        or by_stem.get(f"{img_p.name}.png".lower())
    )


def _stage_colmap_mask_dir(
    img_dir: Path,
    mask_dir: Path,
    out_mask_dir: Path,
    invert_masks: bool = False,
) -> Path:
    """Writes COLMAP-compatible <image_name>.png masks matching each image's exact (W, H)."""
    import numpy as np
    from PIL import Image

    if out_mask_dir.exists():
        shutil.rmtree(out_mask_dir)
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    manifest_map, by_stem = _build_mask_lookup(mask_dir)
    exts = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
    matched = 0
    unmatched = 0
    for img_p in sorted(img_dir.iterdir(), key=lambda p: p.name):
        if not img_p.is_file() or img_p.suffix.lower() not in exts:
            continue
        with Image.open(img_p) as im:
            w, h = im.size
        mp = _resolve_mask_for_image(img_p, mask_dir, manifest_map, by_stem)
        dst = out_mask_dir / f"{img_p.name}.png"
        if mp is not None:
            with Image.open(mp) as mim:
                m_gray = mim.convert("L")
                if m_gray.size != (w, h):
                    m_gray = m_gray.resize((w, h), resample=Image.NEAREST)
                arr = np.asarray(m_gray, dtype=np.uint8)
            if invert_masks:
                arr = (255 - arr).astype(np.uint8)
            arr = np.where(arr > 127, 255, 0).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(dst)
            matched += 1
        else:
            print(f"[capture_to_splat] WARNING: no mask found for {img_p.name}; using full-frame fallback mask.")
            Image.fromarray(np.full((h, w), 255, dtype=np.uint8), mode="L").save(dst)
            unmatched += 1
    print(f"[capture_to_splat] Staged {matched} COLMAP masks ({unmatched} fallback) -> {out_mask_dir}")
    return out_mask_dir


def _create_masked_sfm_images(
    img_dir: Path,
    mask_dir: Path,
    out_img_dir: Path,
    invert_masks: bool = False,
) -> tuple[Path, list[Optional[Path]]]:
    """Creates eroded/feathered mid-gray masked image copies for ColmapSparse or neural pose."""
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps

    if out_img_dir.exists():
        shutil.rmtree(out_img_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    manifest_map, by_stem = _build_mask_lookup(mask_dir)
    exts = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
    resolved_masks: list[Optional[Path]] = []
    for img_p in sorted(img_dir.iterdir(), key=lambda p: p.name):
        if not img_p.is_file() or img_p.suffix.lower() not in exts:
            continue
        mp = _resolve_mask_for_image(img_p, mask_dir, manifest_map, by_stem)
        resolved_masks.append(mp)
        dst = out_img_dir / img_p.name
        if mp is None:
            try:
                os.symlink(img_p.resolve(), dst)
            except OSError:
                shutil.copy2(img_p, dst)
            continue
        with Image.open(img_p) as im:
            raw_exif = im.getexif()
            orig_orient = raw_exif.get(274, 1) if raw_exif else 1
            raw_rgb = im.convert("RGB")
            w, h = raw_rgb.size
            with Image.open(mp) as mim:
                m_gray = mim.convert("L")
                if m_gray.size != (w, h):
                    # If mask matches transposed dimensions, align cleanly.
                    if orig_orient in (5, 6, 7, 8) and m_gray.size == (h, w):
                        m_gray = m_gray.resize((w, h), resample=Image.NEAREST)
                    else:
                        m_gray = m_gray.resize((w, h), resample=Image.NEAREST)
                if invert_masks:
                    m_gray = ImageOps.invert(m_gray)
                # Erode 2 px + box feather 2 px to suppress false mask-contour SIFT keypoints.
                eroded = m_gray.filter(ImageFilter.MinFilter(5))
                feathered = eroded.filter(ImageFilter.BoxBlur(2))
                alpha = (np.asarray(feathered, dtype=np.float32) / 255.0)[..., None]
            arr = np.asarray(raw_rgb, dtype=np.float32)
            comp = np.clip(arr * alpha + 128.0 * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
            out_im = Image.fromarray(comp, mode="RGB")
            save_kwargs: dict[str, object] = {}
            if dst.suffix.lower() in (".jpg", ".jpeg"):
                save_kwargs["quality"] = 95
                if raw_exif and len(raw_exif) > 0:
                    save_kwargs["exif"] = raw_exif.tobytes()
            out_im.save(dst, **save_kwargs)
    return out_img_dir, resolved_masks


def _restore_unmasked_colmap_sparse_images(
    work_dir: Path,
    orig_img_dir: Path,
    name_map_path: Path,
) -> None:
    """Restores original unmasked RGB images over ColmapSparse's published 000001.jpg outputs."""
    from PIL import Image, ImageOps

    if not name_map_path.is_file():
        return
    name_map = json.loads(name_map_path.read_text())
    pub_dir = work_dir / "images"
    for pub_name, info in name_map.items():
        orig_name = info.get("orig_name", "")
        if not orig_name:
            continue
        src_p = orig_img_dir / orig_name
        pub_p = pub_dir / pub_name
        if not src_p.is_file() or not pub_p.is_file():
            continue
        with Image.open(pub_p) as pim:
            pub_w, pub_h = pim.size
        with Image.open(src_p) as sim:
            raw_exif = sim.getexif()
            orient = raw_exif.get(274, 1) if raw_exif else 1
            same_size = (sim.size == (pub_w, pub_h))
            both_jpeg = src_p.suffix.lower() in (".jpg", ".jpeg") and pub_p.suffix.lower() in (".jpg", ".jpeg")
            if same_size and both_jpeg and orient in (None, 1):
                shutil.copy2(src_p, pub_p)
                continue
            rgb = ImageOps.exif_transpose(sim).convert("RGB")
            if rgb.size != (pub_w, pub_h):
                rgb = rgb.resize((pub_w, pub_h), resample=Image.LANCZOS)
            save_kwargs: dict[str, object] = {}
            if pub_p.suffix.lower() in (".jpg", ".jpeg"):
                save_kwargs["quality"] = 95
            rgb.save(pub_p, **save_kwargs)


def _prepare_pre_pose_masks(
    work_dir: Path,
    out_dir: Path,
    masks_dir: Optional[str],
    mask_backend: str,
    mask_model: str,
    mask_coreml: Optional[Path],
    mask_coreml_output: str,
    mask_res: int,
    mask_batch: int,
    mask_threshold: float,
    mask_dilate: int,
    mask_erode: int,
    mask_soft: bool,
) -> Path:
    """Returns explicit masks directory or runs foreground masking on unposed work_dir/images before posing."""
    if masks_dir is not None and masks_dir != "none":
        cand = Path(masks_dir)
        if cand.is_dir():
            print(f"[capture_to_splat] Turntable mode: reusing explicit pre-pose masks from {cand}")
            return cand
        raise FileNotFoundError(f"Turntable mode: explicit masks directory not found: {cand}")
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from auto_mask import generate_birefnet_masks

    label = "Apple Vision" if mask_backend == "vision" else "BiRefNet"
    print(f"[capture_to_splat] Turntable mode: running {label} foreground masking BEFORE posing...")
    gen = generate_birefnet_masks(
        dataset_dir=work_dir,
        out_dir=out_dir,
        mode="on",
        backend=mask_backend,
        model_id=mask_model,
        coreml_path=mask_coreml,
        coreml_output=mask_coreml_output,
        resolution=mask_res,
        batch_size=mask_batch,
        threshold=mask_threshold,
        dilate_px=mask_dilate,
        erode_px=mask_erode,
        invert=False,
        soft=mask_soft,
    )
    if gen is None:
        raise RuntimeError(f"Turntable mode requires {label} masks (or explicit --masks DIR).")
    return gen


COLMAP_SPARSE_CAMERA_MODELS = ("PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV")


def run_colmap_sparse_metal(
    work_dir: Path,
    n_frames: int,
    camera_model: str = "OPENCV",
    shared_intrinsics: bool = True,
    matcher: str = "auto",
    min_reg_frac: float = 0.5,
    sfm_images_dir: Optional[Path] = None,
) -> tuple[Path, int, str]:
    """Runs built-in ColmapSparse Metal SfM (instantgs-sfm-metal) in-process."""
    sfm_bin = find_sfm_metal_binary()
    if sfm_bin is None:
        raise RuntimeError(
            "Built-in Metal SfM binary (instantgs-sfm-metal) not found. "
            "Rebuild with INSTANTGS_USE_COLMAP_SPARSE=ON or pick another pose backend."
        )
    if camera_model not in COLMAP_SPARSE_CAMERA_MODELS:
        raise RuntimeError(
            f"Built-in ColmapSparse does not support camera model '{camera_model}' "
            f"(supported: {', '.join(COLMAP_SPARSE_CAMERA_MODELS)}). Use --pose-backend colmap-metal or colmap."
        )
    img_dir = work_dir / "images"
    input_img_dir = sfm_images_dir if sfm_images_dir is not None else img_dir
    cs_out = work_dir / "_cs_out"
    name_map = work_dir / "_cs_name_map.json"
    if cs_out.exists():
        shutil.rmtree(cs_out)
    name_map.unlink(missing_ok=True)

    cs_model = camera_model
    cmd = [
        str(sfm_bin),
        "--images", str(input_img_dir),
        "--out", str(cs_out),
        "--name-map", str(name_map),
        "--camera-model", cs_model,
        "--shared-intrinsics", "1" if shared_intrinsics else "0",
        "--matcher", matcher,
        "--min-reg-frac", f"{min_reg_frac:.3f}",
    ]
    plinth_meta = work_dir / "plinth_meta.json"
    if plinth_meta.is_file():
        cmd.extend(["--plinth-meta", str(plinth_meta)])
    print(f"[capture_to_splat] Running built-in Metal SfM (ColmapSparse, {n_frames} images, {cs_model})...")
    subprocess.check_call(cmd)

    sparse_dst = work_dir / "sparse"
    if sparse_dst.exists():
        shutil.rmtree(sparse_dst)
    sparse_dst.mkdir(parents=True, exist_ok=True)
    shutil.move(str(cs_out / "sparse" / "0"), str(sparse_dst / "0"))
    # Replace staged images with ColmapSparse's registered exported images/ so filenames match sparse/0.
    old_imgs = work_dir / "_images_pre_cs"
    if old_imgs.exists():
        shutil.rmtree(old_imgs)
    img_dir.rename(old_imgs)
    shutil.move(str(cs_out / "images"), str(img_dir))
    if sfm_images_dir is not None:
        _restore_unmasked_colmap_sparse_images(work_dir, old_imgs, name_map)
    shutil.rmtree(old_imgs, ignore_errors=True)
    shutil.rmtree(cs_out, ignore_errors=True)
    _remap_plinth_after_colmap_sparse(work_dir, name_map)

    registered = _count_colmap_registered_images(sparse_dst / "0")
    if registered < 2:
        raise RuntimeError(f"ColmapSparse registered fewer than 2 views ({registered}).")
    return work_dir, registered, "ColmapSparse-Metal"


def run_sfm(
    work_dir: Path,
    n_frames: int,
    sfm_backend: str = "auto",
    camera_model: str = "OPENCV",
    shared_intrinsics: bool = True,
    matcher: str = "auto",
    ordered_sequence: bool = False,
    colmap_bin: Optional[str] = None,
    mask_path: Optional[Path] = None,
) -> tuple[Path, int, str]:
    """Runs colmap-metal (global_mapper/mapper), GLOMAP, or COLMAP SfM on work_dir/images."""
    colmap = find_colmap_binary(colmap_bin)
    glomap = _find_tool("glomap")
    img_dir = work_dir / "images"

    if sfm_backend == "glomap" and not glomap:
        if colmap and probe_colmap_capabilities(colmap)["has_global_mapper"]:
            sfm_backend = "colmap-metal"
        else:
            raise RuntimeError(
                "GLOMAP not found (install via 'brew install glomap' or switch pose backend to COLMAP-Metal / Neural)."
            )
    if not colmap:
        raise RuntimeError(
            f"Prepared images are saved in {img_dir}; "
            "use built-in ColmapSparse, install colmap-metal / COLMAP ('brew install colmap'), or pick DA3 / VGGT."
        )

    caps = probe_colmap_capabilities(colmap)
    is_metal = caps["is_metal"]
    has_global = caps["has_global_mapper"]
    if sfm_backend == "colmap-metal" and not has_global:
        print("[capture_to_splat] Warning: colmap binary lacks global_mapper; falling back to incremental mapper.")

    use_colmap_global = (
        (sfm_backend == "colmap-metal" and has_global)
        or (sfm_backend == "auto" and has_global and glomap is None)
    )
    use_glomap = (not use_colmap_global) and (
        sfm_backend == "glomap" or (sfm_backend == "auto" and glomap is not None)
    )

    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    cam_model = camera_model if camera_model in SFM_CAMERA_MODELS else "OPENCV"
    fe_cmd = [
        colmap, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(img_dir),
        "--ImageReader.camera_model", cam_model,
        "--ImageReader.single_camera", "1" if shared_intrinsics else "0",
    ]
    if is_metal:
        fe_cmd.extend(["--FeatureExtraction.use_gpu", "1"])
    if mask_path is not None:
        fe_cmd.extend(["--ImageReader.mask_path", str(mask_path)])
    subprocess.check_call(fe_cmd)

    if matcher == "sequential" or (matcher == "auto" and ordered_sequence and n_frames > 120):
        matcher_cmd = "sequential_matcher"
    else:
        matcher_cmd = "exhaustive_matcher"
    m_cmd = [colmap, matcher_cmd, "--database_path", str(db_path)]
    if is_metal:
        m_cmd.extend(["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"])
    subprocess.check_call(m_cmd)

    if use_colmap_global:
        tag = "COLMAP-Metal-Global" if is_metal else "COLMAP-Global"
        print(f"[capture_to_splat] Running {tag} ({n_frames} images, {cam_model}, {matcher_cmd})...")
        subprocess.check_call([
            colmap, "global_mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
        ])
        backend_used = tag
    elif use_glomap and glomap:
        print(f"[capture_to_splat] Running GLOMAP global mapper ({n_frames} images, {cam_model}, {matcher_cmd})...")
        subprocess.check_call([
            glomap, "mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
        ])
        backend_used = "GLOMAP+MetalSIFT" if is_metal else "GLOMAP"
    else:
        tag = "COLMAP-Metal" if is_metal else "COLMAP"
        print(f"[capture_to_splat] Running {tag} incremental mapper ({n_frames} images, {cam_model}, {matcher_cmd})...")
        subprocess.check_call([
            colmap, "mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
        ])
        backend_used = tag

    registered = _select_largest_sparse_component(sparse_dir)
    if registered < 2:
        raise RuntimeError(f"{backend_used} registered fewer than 2 views ({registered}).")
    return work_dir, registered, backend_used


def run_colmap_sfm(work_dir: Path, n_frames: int) -> Path:
    """Backward-compatible wrapper around run_sfm()."""
    wdir, _, _ = run_sfm(work_dir, n_frames, sfm_backend="colmap", ordered_sequence=True)
    return wdir


def _mat3_to_quat_wxyz(R: list[list[float]]) -> tuple[float, float, float, float]:
    """Converts a 3x3 rotation matrix (row-major) to unit quaternion (qw, qx, qy, qz)."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2][1] - R[1][2]) / s
        qy = (R[0][2] - R[2][0]) / s
        qz = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        qw = (R[2][1] - R[1][2]) / s
        qx = 0.25 * s
        qy = (R[0][1] + R[1][0]) / s
        qz = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        qw = (R[0][2] - R[2][0]) / s
        qx = (R[0][1] + R[1][0]) / s
        qy = 0.25 * s
        qz = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        qw = (R[1][0] - R[0][1]) / s
        qx = (R[0][2] + R[2][0]) / s
        qy = (R[1][2] + R[2][1]) / s
        qz = 0.25 * s
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (qw / n, qx / n, qy / n, qz / n)


def _quat_wxyz_to_mat3(qw: float, qx: float, qy: float, qz: float) -> list[list[float]]:
    return quat_to_mat3(qx, qy, qz, qw)


def _rotation_between_unit_vectors(a: list[float], b: list[float]) -> list[list[float]]:
    """Minimal SO(3) rotation matrix R such that R @ a == b for unit vectors a, b."""
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    if dot > 0.9999999:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if dot < -0.9999999:
        # 180-degree rotation around any axis orthogonal to a.
        ref = [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 0.0, 1.0]
        vx = a[1] * ref[2] - a[2] * ref[1]
        vy = a[2] * ref[0] - a[0] * ref[2]
        vz = a[0] * ref[1] - a[1] * ref[0]
        vn = math.sqrt(vx * vx + vy * vy + vz * vz)
        vx, vy, vz = vx / vn, vy / vn, vz / vn
        return [
            [2 * vx * vx - 1, 2 * vx * vy,     2 * vx * vz],
            [2 * vy * vx,     2 * vy * vy - 1, 2 * vy * vz],
            [2 * vz * vx,     2 * vz * vy,     2 * vz * vz - 1],
        ]
    vx = a[1] * b[2] - a[2] * b[1]
    vy = a[2] * b[0] - a[0] * b[2]
    vz = a[0] * b[1] - a[1] * b[0]
    k = 1.0 / (1.0 + dot)
    return [
        [1.0 + k * (-vz * vz - vy * vy), k * vx * vy - vz,              k * vx * vz + vy],
        [k * vx * vy + vz,              1.0 + k * (-vz * vz - vx * vx), k * vy * vz - vx],
        [k * vx * vz - vy,              k * vy * vz + vx,              1.0 + k * (-vy * vy - vx * vx)],
    ]


def _mat3_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [
        [sum(A[r][k] * B[k][c] for k in range(3)) for c in range(3)]
        for r in range(3)
    ]


def _mat3_t(A: list[list[float]]) -> list[list[float]]:
    return [[A[c][r] for c in range(3)] for r in range(3)]


def _mat3_vec(A: list[list[float]], v: list[float]) -> list[float]:
    return [
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    ]


def _colmap_cam_num_params(model_id: int) -> int:
    return {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 8: 4, 9: 5}.get(model_id, 4)


def _colmap_cam_name_to_id(name: str) -> int:
    return {
        "SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "RADIAL": 3,
        "OPENCV": 4, "OPENCV_FISHEYE": 5, "FULL_OPENCV": 6,
        "SIMPLE_RADIAL_FISHEYE": 8, "RADIAL_FISHEYE": 9,
    }.get(name, 1)


def _read_colmap_cameras_any(model_dir: Path) -> dict[int, tuple[int, int, int, list[float]]]:
    import struct
    cams: dict[int, tuple[int, int, int, list[float]]] = {}
    cbin = model_dir / "cameras.bin"
    if cbin.is_file():
        with cbin.open("rb") as f:
            count = struct.unpack("<Q", f.read(8))[0]
            for _ in range(count):
                cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
                np_cnt = _colmap_cam_num_params(mid)
                params = list(struct.unpack(f"<{np_cnt}d", f.read(8 * np_cnt)))
                cams[cid] = (mid, w, h, params)
        return cams
    ctxt = model_dir / "cameras.txt"
    if ctxt.is_file():
        for raw in ctxt.read_text().splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cid = int(parts[0])
            mid = _colmap_cam_name_to_id(parts[1])
            w, h = int(parts[2]), int(parts[3])
            params = [float(x) for x in parts[4:]]
            cams[cid] = (mid, w, h, params)
    return cams


_PLY_TO_NP_DTYPE = {
    "char": "<i1", "int8": "<i1",
    "uchar": "<u1", "uint8": "<u1",
    "short": "<i2", "int16": "<i2",
    "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4",
    "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4",
    "double": "<f8", "float64": "<f8",
}


def _read_ply_vertices(path: Path):
    """Reads vertex table from binary_little_endian or ASCII PLY with arbitrary scalar properties."""
    import numpy as np

    header_lines: list[str] = []
    fmt = ""
    count = 0
    in_vertex = False
    props: list[tuple[str, str]] = []
    with path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF in PLY header: {path}")
            line = raw.decode("ascii", errors="replace").rstrip("\r\n")
            header_lines.append(line)
            if line == "format binary_little_endian 1.0":
                fmt = "binary_le"
            elif line == "format ascii 1.0":
                fmt = "ascii"
            elif line.startswith("element vertex "):
                count = int(line.split()[2])
                in_vertex = True
            elif line.startswith("element "):
                in_vertex = False
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                if len(parts) < 3 or parts[1] == "list":
                    raise RuntimeError(f"Unsupported PLY vertex property in {path}: {line}")
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                break
        if fmt not in ("binary_le", "ascii"):
            raise RuntimeError(f"Unsupported PLY format in {path}: {fmt}")
        names = [n for n, _ in props]
        if not all(k in names for k in ("x", "y", "z")):
            raise RuntimeError(f"PLY missing x/y/z vertex properties: {path}")
        dtype = np.dtype([(n, _PLY_TO_NP_DTYPE[t]) for n, t in props])
        if fmt == "binary_le":
            arr = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count).copy()
            trailing = f.read()
        else:
            arr = np.zeros(count, dtype=dtype)
            for i in range(count):
                row_tokens = f.readline().decode("ascii", errors="replace").split()
                for j, (n, t) in enumerate(props):
                    val = float(row_tokens[j]) if ("f" in _PLY_TO_NP_DTYPE[t]) else int(row_tokens[j])
                    arr[n][i] = val
            trailing = f.read()
    return header_lines, fmt, dtype, arr, trailing


def _write_ply_vertices(path: Path, header_lines: list[str], fmt: str, dtype, arr, trailing: bytes) -> None:
    with path.open("wb") as f:
        for line in header_lines:
            f.write((line + "\n").encode("ascii"))
        if fmt == "binary_le":
            f.write(arr.astype(dtype, copy=False).tobytes())
        else:
            names = list(dtype.names)
            is_flt = [dtype.fields[n][0].kind == "f" for n in names]
            for i in range(len(arr)):
                toks = [f"{float(arr[n][i]):.10g}" if fl else str(int(arr[n][i])) for n, fl in zip(names, is_flt)]
                f.write((" ".join(toks) + "\n").encode("ascii"))
        if trailing:
            f.write(trailing)


def _extract_observed_point_ids(rec, is_bin: bool) -> set[int]:
    """Extracts valid POINT3D_IDs (>= 0) observed in a COLMAP image record."""
    import struct
    obs: set[int] = set()
    if is_bin:
        blob = rec[10]
        n = len(blob) // 24
        for k in range(n):
            pid = struct.unpack_from("<q", blob, k * 24 + 16)[0]
            if pid >= 0:
                obs.add(int(pid))
    else:
        tokens = rec[10].split()
        for k in range(2, len(tokens), 3):
            pid = int(tokens[k])
            if pid >= 0:
                obs.add(pid)
    return obs


def align_colmap_with_plinth_meta(
    work_dir: Path,
    meta_path: Path,
) -> tuple[bool, Optional[str], bool]:
    """Levels COLMAP sparse/0 using Plinth gravity and scales to meters via LiDAR depth.

    Returns (has_extracted_depths, depth_mode_or_none, has_gravity), where depth_mode_or_none is:
      - "metric"       : metric LiDAR depth aligned to COLMAP world in true meters
      - "pearson"      : depth-valued maps (e.g. unaligned metric depth when scale alignment skipped)
      - "pearson_disp" : disparity-valued maps (AVDepthData relative disparity)
      - None           : no extracted depth maps
    """
    import struct
    import numpy as np

    if not meta_path.is_file():
        return (False, None, False)
    pm = json.loads(meta_path.read_text())
    by_stem = pm.get("by_stem", {})
    by_name = pm.get("by_name", {})
    dep_dir = work_dir / "depths"
    has_depths = bool(pm.get("has_depth")) and dep_dir.is_dir() and any(dep_dir.glob("*.npy"))
    has_any_gravity = bool(pm.get("has_gravity"))

    # Determine dominant depth representation (depth vs disparity) and drop minority files to avoid mixed units.
    depth_entries = [e for e in by_stem.values() if isinstance(e, dict) and e.get("has_depth")]
    disp_count = sum(1 for e in depth_entries if e.get("is_disparity"))
    depth_count = len(depth_entries) - disp_count
    dominant_is_disp = has_depths and (disp_count > depth_count)
    if has_depths and disp_count > 0 and depth_count > 0:
        for e in depth_entries:
            if bool(e.get("is_disparity")) != dominant_is_disp:
                dname = e.get("depth_name") or f"{e.get('stem', '')}.npy"
                (dep_dir / dname).unlink(missing_ok=True)
        has_depths = any(dep_dir.glob("*.npy"))
    has_any_metric = bool(pm.get("has_metric_depth")) and has_depths and not dominant_is_disp
    fallback_mode = ("pearson_disp" if dominant_is_disp else "pearson") if has_depths else None

    if not has_any_gravity and not has_depths:
        return (False, None, False)

    model_dir = work_dir / "sparse" / "0"
    if not model_dir.is_dir():
        return (has_depths, fallback_mode, False)

    cams = _read_colmap_cameras_any(model_dir)
    is_bin = (model_dir / "images.bin").is_file()
    is_txt = (not is_bin) and (model_dir / "images.txt").is_file()
    if not is_bin and not is_txt:
        return (has_depths, False, False)

    # Read images (preserving raw trailing blobs/lines verbatim).
    images = []
    if is_bin:
        with (model_dir / "images.bin").open("rb") as f:
            num_imgs = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_imgs):
                img_id = struct.unpack("<i", f.read(4))[0]
                qw, qx, qy, qz, tx, ty, tz = struct.unpack("<7d", f.read(56))
                cam_id = struct.unpack("<i", f.read(4))[0]
                name_b = bytearray()
                while True:
                    ch = f.read(1)
                    if not ch or ch == b"\x00":
                        break
                    name_b.extend(ch)
                name = name_b.decode("utf-8", errors="replace")
                num_pts2d = struct.unpack("<Q", f.read(8))[0]
                pts_blob = f.read(num_pts2d * 24)
                images.append([img_id, qw, qx, qy, qz, tx, ty, tz, cam_id, name, pts_blob])
    else:
        lines = (model_dir / "images.txt").read_text().splitlines()
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            if not s or s.startswith("#"):
                i += 1
                continue
            parts = s.split(maxsplit=9)
            img_id = int(parts[0])
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            cam_id = int(parts[8])
            name = parts[9]
            pts_line = lines[i + 1] if i + 1 < len(lines) else ""
            images.append([img_id, qw, qx, qy, qz, tx, ty, tz, cam_id, name, pts_line])
            i += 2

    def _lookup(name: str) -> Optional[dict]:
        entry = by_name.get(name)
        if entry is None:
            entry = by_stem.get(Path(name).stem)
        return entry

    # 1. Gravity-aligned world leveling: rotate world so robust mean gravity -> (0, +1, 0).
    gravity_views: dict[str, list[float]] = {}
    gw_samples: list[tuple[str, list[float]]] = []
    for rec in images:
        name = rec[9]
        entry = _lookup(name)
        if not entry or not entry.get("has_gravity"):
            continue
        gc = entry.get("gravity_cam")
        if not isinstance(gc, list) or len(gc) < 3:
            continue
        gn = math.sqrt(gc[0] * gc[0] + gc[1] * gc[1] + gc[2] * gc[2])
        if gn < 1e-6:
            continue
        g_cam = [float(gc[0]) / gn, float(gc[1]) / gn, float(gc[2]) / gn]
        gravity_views[name] = g_cam
        R_wc = _quat_wxyz_to_mat3(rec[1], rec[2], rec[3], rec[4])
        g_w = _mat3_vec(_mat3_t(R_wc), g_cam)
        gw_samples.append((name, g_w))

    leveled = False
    R_level = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if gw_samples:
        def _mean_unit(vecs: list[list[float]]) -> list[float]:
            sx = sum(v[0] for v in vecs)
            sy = sum(v[1] for v in vecs)
            sz = sum(v[2] for v in vecs)
            n = math.sqrt(sx * sx + sy * sy + sz * sz)
            return [sx / n, sy / n, sz / n] if n > 1e-9 else [0.0, 1.0, 0.0]

        g_mean = _mean_unit([v for _, v in gw_samples])
        if len(gw_samples) >= 3:
            cos_25 = math.cos(math.radians(25.0))
            inliers = [v for _, v in gw_samples if (v[0] * g_mean[0] + v[1] * g_mean[1] + v[2] * g_mean[2]) >= cos_25]
            if len(inliers) >= 2:
                g_mean = _mean_unit(inliers)

        R_level = _rotation_between_unit_vectors(g_mean, [0.0, 1.0, 0.0])
        R_level_t = _mat3_t(R_level)
        outliers_15 = 0
        ang_sum = 0.0
        for name, gw in gw_samples:
            aligned = _mat3_vec(R_level, gw)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, aligned[1]))))
            ang_sum += ang
            if ang > 15.0:
                outliers_15 += 1
        for rec in images:
            R_wc = _quat_wxyz_to_mat3(rec[1], rec[2], rec[3], rec[4])
            # R'_w2c = R_w2c @ R_level^T; t'_w2c = -R'_w2c @ (R_level @ c_w) = t_w2c.
            R_new = _mat3_mul(R_wc, R_level_t)
            rec[1], rec[2], rec[3], rec[4] = _mat3_to_quat_wxyz(R_new)
        leveled = True
        print(
            f"[capture_to_splat] Gravity-leveled world using {len(gw_samples)} views "
            f"(mean residual {ang_sum / len(gw_samples):.2f} deg"
            f"{f', {outliers_15} views > 15 deg' if outliers_15 else ''})"
        )

    # Read points3D (.bin, .txt, and/or .ply — neural_pose.py exports points3D.ply).
    p3d_bin = model_dir / "points3D.bin"
    p3d_txt = model_dir / "points3D.txt"
    p3d_ply = model_dir / "points3D.ply"
    p3d_is_bin = p3d_bin.is_file()
    p3d_is_txt = (not p3d_is_bin) and p3d_txt.is_file()
    p3d_has_ply = p3d_ply.is_file()
    pts3d = []
    pt_by_id: dict[int, tuple[float, float, float]] = {}
    if p3d_is_bin:
        with p3d_bin.open("rb") as f:
            num_pts = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_pts):
                pid = struct.unpack("<Q", f.read(8))[0]
                x, y, z = struct.unpack("<3d", f.read(24))
                rgb_err = f.read(11)  # 3 uint8 + 1 double
                tlen = struct.unpack("<Q", f.read(8))[0]
                tblob = f.read(tlen * 8)
                pts3d.append([pid, x, y, z, rgb_err, tlen, tblob])
    elif p3d_is_txt:
        for raw in p3d_txt.read_text().splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(maxsplit=4)
            pid = int(parts[0])
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            tail = parts[4] if len(parts) > 4 else ""
            pts3d.append([pid, x, y, z, tail])

    ply_data = _read_ply_vertices(p3d_ply) if p3d_has_ply else None
    ply_xyz = None
    if ply_data is not None:
        ply_arr = ply_data[3]
        ply_xyz = np.column_stack([
            np.asarray(ply_arr["x"], dtype=np.float64),
            np.asarray(ply_arr["y"], dtype=np.float64),
            np.asarray(ply_arr["z"], dtype=np.float64),
        ])

    if leveled:
        R_level_np = np.asarray(R_level, dtype=np.float64)
        for pt in pts3d:
            np_pos = _mat3_vec(R_level, [pt[1], pt[2], pt[3]])
            pt[1], pt[2], pt[3] = np_pos[0], np_pos[1], np_pos[2]
        if ply_xyz is not None and len(ply_xyz) > 0:
            ply_xyz = ply_xyz @ R_level_np.T

    for pt in pts3d:
        pt_by_id[int(pt[0])] = (float(pt[1]), float(pt[2]), float(pt[3]))

    # 2. LiDAR metric scale alignment against visible sparse 3D points.
    metric_aligned = False
    have_any_cloud = bool(pts3d) or (ply_xyz is not None and len(ply_xyz) > 0)
    if has_any_metric and have_any_cloud:
        full_xyz = (
            np.asarray([[pt[1], pt[2], pt[3]] for pt in pts3d], dtype=np.float64)
            if pts3d else ply_xyz
        )
        metric_recs = []
        for rec in images:
            entry = _lookup(rec[9])
            if entry and entry.get("has_depth") and entry.get("is_metric_depth") and not entry.get("is_disparity"):
                dname = entry.get("depth_name") or f"{Path(rec[9]).stem}.npy"
                dpath = dep_dir / dname
                if dpath.is_file():
                    metric_recs.append((rec, dpath, entry))
        if metric_recs:
            step = max(1, len(metric_recs) // 48)
            sampled = metric_recs[::step][:48]
            # Check whether COLMAP POINT3D_ID observation tracks are present for occlusion-safe matching.
            obs_sets = [
                _extract_observed_point_ids(rec, is_bin) if pt_by_id else set()
                for rec, _, _ in sampled
            ]
            use_tracks = bool(pt_by_id) and any(
                any(pid in pt_by_id for pid in oset) for oset in obs_sets
            )
            ratios: list[float] = []
            for (rec, dpath, entry), oset in zip(sampled, obs_sets):
                cam = cams.get(rec[8])
                if not cam:
                    continue
                if use_tracks:
                    obs_pts = [pt_by_id[pid] for pid in oset if pid in pt_by_id]
                    if not obs_pts:
                        continue
                    xyz_arr = np.asarray(obs_pts, dtype=np.float64)
                else:
                    xyz_arr = full_xyz
                mid, cw, ch, cparams = cam
                two_focal = mid in (1, 4, 5, 6)
                fx = cparams[0]
                fy = cparams[1] if two_focal else cparams[0]
                cx = cparams[2] if two_focal else cparams[1]
                cy = cparams[3] if two_focal else cparams[2]
                depth = np.load(dpath)
                if depth.ndim != 2:
                    continue
                dh, dw = depth.shape
                sx = float(dw) / float(max(1, cw))
                sy = float(dh) / float(max(1, ch))
                R_wc = np.asarray(_quat_wxyz_to_mat3(rec[1], rec[2], rec[3], rec[4]), dtype=np.float64)
                t_wc = np.asarray([rec[5], rec[6], rec[7]], dtype=np.float64)
                pc = xyz_arr @ R_wc.T + t_wc
                zc = pc[:, 2]
                mask = zc > 0.05
                if not np.any(mask):
                    continue
                pc_v = pc[mask]
                zc_v = zc[mask]
                u = np.rint((fx * (pc_v[:, 0] / zc_v) + cx) * sx).astype(np.int32)
                v = np.rint((fy * (pc_v[:, 1] / zc_v) + cy) * sy).astype(np.int32)
                inb = (u >= 1) & (u < dw - 1) & (v >= 1) & (v < dh - 1)
                if not np.any(inb):
                    continue
                u = u[inb]
                v = v[inb]
                zc_v = zc_v[inb]
                if use_tracks:
                    for ui, vi, zi in zip(u.tolist(), v.tolist(), zc_v.tolist()):
                        patch = depth[vi - 1 : vi + 2, ui - 1 : ui + 2]
                        if np.all(np.isfinite(patch)) and np.all((patch > 0.1) & (patch < 10.0)):
                            pmin = float(patch.min())
                            pmax = float(patch.max())
                            if pmax <= 1.15 * pmin:
                                ratios.append(float(depth[vi, ui]) / zi)
                else:
                    # Without tracks (e.g., neural PLY clouds), keep only frontmost z-buffer surface pixels.
                    zbuf = np.full((dh, dw), np.inf, dtype=np.float64)
                    np.minimum.at(zbuf, (v, u), zc_v)
                    for ui, vi in zip(*np.where(np.isfinite(zbuf))[::-1]):
                        if ui < 1 or ui >= dw - 1 or vi < 1 or vi >= dh - 1:
                            continue
                        zi = float(zbuf[vi, ui])
                        zpatch = zbuf[vi - 1 : vi + 2, ui - 1 : ui + 2]
                        if zi > 1.05 * float(np.min(zpatch)):
                            continue
                        patch = depth[vi - 1 : vi + 2, ui - 1 : ui + 2]
                        if np.all(np.isfinite(patch)) and np.all((patch > 0.1) & (patch < 10.0)):
                            pmin = float(patch.min())
                            pmax = float(patch.max())
                            if pmax <= 1.15 * pmin:
                                ratios.append(float(depth[vi, ui]) / zi)
            if len(ratios) >= 20:
                rarr = np.asarray(ratios, dtype=np.float64)
                med = float(np.median(rarr))
                mad = float(np.median(np.abs(rarr - med)))
                rel_mad = mad / max(med, 1e-6)
                if med > 0.0 and rel_mad <= 0.35:
                    for rec in images:
                        rec[5] *= med
                        rec[6] *= med
                        rec[7] *= med
                    for pt in pts3d:
                        pt[1] *= med
                        pt[2] *= med
                        pt[3] *= med
                    if ply_xyz is not None and len(ply_xyz) > 0:
                        ply_xyz = ply_xyz * med
                    metric_aligned = True
                    print(
                        f"[capture_to_splat] Metric-aligned COLMAP scale to LiDAR meters: "
                        f"scale={med:.4f}x ({len(ratios)} correspondences, rel_mad={rel_mad:.3f}, "
                        f"mode={'tracks' if use_tracks else 'zbuf'})"
                    )
                else:
                    print(
                        f"[capture_to_splat] Skipping LiDAR metric scale alignment "
                        f"(median={med:.4f}, rel_mad={rel_mad:.3f} > 0.35)"
                    )

    # Write updated COLMAP files if leveled or metric-aligned.
    if leveled or metric_aligned:
        if is_bin:
            with (model_dir / "images.bin").open("wb") as f:
                f.write(struct.pack("<Q", len(images)))
                for rec in images:
                    f.write(struct.pack("<i7di", rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], rec[7], rec[8]))
                    f.write(rec[9].encode("utf-8") + b"\x00")
                    pts_blob = rec[10]
                    f.write(struct.pack("<Q", len(pts_blob) // 24))
                    f.write(pts_blob)
        elif is_txt:
            out_lines = ["# Image list aligned by InstantGS Wave 19 Plinth gravity/LiDAR\n"]
            for rec in images:
                out_lines.append(
                    f"{rec[0]} {rec[1]:.10g} {rec[2]:.10g} {rec[3]:.10g} {rec[4]:.10g} "
                    f"{rec[5]:.10g} {rec[6]:.10g} {rec[7]:.10g} {rec[8]} {rec[9]}\n"
                )
                out_lines.append(f"{rec[10]}\n")
            (model_dir / "images.txt").write_text("".join(out_lines))

        if p3d_is_bin:
            with p3d_bin.open("wb") as f:
                f.write(struct.pack("<Q", len(pts3d)))
                for pt in pts3d:
                    f.write(struct.pack("<Q3d", pt[0], pt[1], pt[2], pt[3]))
                    f.write(pt[4])
                    f.write(struct.pack("<Q", pt[5]))
                    f.write(pt[6])
        elif p3d_is_txt:
            out_lines = ["# 3D point list aligned by InstantGS Wave 19 Plinth gravity/LiDAR\n"]
            for pt in pts3d:
                out_lines.append(f"{pt[0]} {pt[1]:.10g} {pt[2]:.10g} {pt[3]:.10g} {pt[4]}\n")
            p3d_txt.write_text("".join(out_lines))
        if ply_data is not None and ply_xyz is not None:
            hdr, pfmt, pdtype, parr, ptrailing = ply_data
            parr["x"] = ply_xyz[:, 0].astype(pdtype.fields["x"][0])
            parr["y"] = ply_xyz[:, 1].astype(pdtype.fields["y"][0])
            parr["z"] = ply_xyz[:, 2].astype(pdtype.fields["z"][0])
            _write_ply_vertices(p3d_ply, hdr, pfmt, pdtype, parr, ptrailing)

    # Persist gravity.json for optional --opt_poses SO(3) gravity prior.
    if gravity_views:
        gjson = {
            "world_gravity": [0.0, 1.0, 0.0],
            "views": gravity_views,
        }
        (work_dir / "gravity.json").write_text(json.dumps(gjson, indent=2, sort_keys=True))

    resolved_dm = "metric" if metric_aligned else fallback_mode
    return (has_depths, resolved_dm, bool(gravity_views))


def detect_capture(
    src: Path,
    out_dir: Path,
    video_fps: float = 2.0,
    max_frames: int = 150,
    pose_backend: str = "auto",
    camera_model: str = "OPENCV",
    shared_intrinsics: bool = True,
    matcher: str = "auto",
    blur_filter: bool = False,
    photo_max_frames: int = 0,
    neural_model: Optional[str] = None,
    neural_max_points: int = 120000,
    neural_conf_percentile: float = 25.0,
    colmap_bin: Optional[str] = None,
    refine_arquickscan: bool = False,
    turntable: bool = False,
    min_reg_frac: float = 0.5,
    neural_fallback_max_views: int = 64,
    masks_dir: Optional[str] = None,
    invert_masks: bool = False,
    mask_backend: str = "birefnet",
    mask_model: str = "ZhengPeng7/BiRefNet",
    mask_coreml: Optional[Path] = None,
    mask_coreml_output: str = "logits",
    mask_res: int = 1024,
    mask_batch: int = 2,
    mask_threshold: float = 0.5,
    mask_dilate: int = 0,
    mask_erode: int = 0,
    mask_soft: bool = False,
    out_state: Optional[dict] = None,
) -> tuple[Path, str, Optional[Path], int]:
    """Returns (dataset_dir, capture_kind, depths_dir, image_count)."""
    def _maybe_pre_pose_masks(work_dir: Path) -> Optional[Path]:
        if not turntable:
            return None
        return _prepare_pre_pose_masks(
            work_dir, out_dir,
            masks_dir=masks_dir,
            mask_backend=mask_backend,
            mask_model=mask_model,
            mask_coreml=mask_coreml,
            mask_coreml_output=mask_coreml_output,
            mask_res=mask_res,
            mask_batch=mask_batch,
            mask_threshold=mask_threshold,
            mask_dilate=mask_dilate,
            mask_erode=mask_erode,
            mask_soft=mask_soft,
        )

    def _run_best_sfm(
        work_dir: Path,
        n_imgs: int,
        ordered: bool,
        pre_pose_masks: Optional[Path] = None,
    ) -> tuple[Optional[Path], int, str]:
        sfm_metal = find_sfm_metal_binary()
        colmap_path = find_colmap_binary(colmap_bin)
        colmap_is_metal = bool(colmap_path and probe_colmap_capabilities(colmap_path)["is_metal"])
        min_required = max(2, math.ceil(float(n_imgs) * float(min_reg_frac))) if min_reg_frac > 0.0 else 2
        masked_sfm_dir: Optional[Path] = None
        masked_paths: Optional[list[Optional[Path]]] = None
        colmap_mask_dir: Optional[Path] = None

        def _ensure_masked_images() -> tuple[Optional[Path], Optional[list[Optional[Path]]]]:
            nonlocal masked_sfm_dir, masked_paths
            if pre_pose_masks is None:
                return None, None
            if masked_sfm_dir is None:
                masked_sfm_dir, masked_paths = _create_masked_sfm_images(
                    work_dir / "images", pre_pose_masks, work_dir / "_images_masked_sfm",
                    invert_masks=invert_masks,
                )
            return masked_sfm_dir, masked_paths

        def _ensure_colmap_masks() -> Optional[Path]:
            nonlocal colmap_mask_dir
            if pre_pose_masks is None:
                return None
            if colmap_mask_dir is None:
                colmap_mask_dir = _stage_colmap_mask_dir(
                    work_dir / "images", pre_pose_masks, work_dir / "_colmap_masks",
                    invert_masks=invert_masks,
                )
            return colmap_mask_dir

        def _record_final_masks(remapped_for_cs: bool) -> None:
            if pre_pose_masks is None or out_state is None:
                return
            if remapped_for_cs:
                remapped = _remap_masks_after_colmap_sparse(work_dir, str(pre_pose_masks))
                out_state["masks_dir"] = remapped
                out_state["masks_remapped"] = True
            else:
                out_state["masks_dir"] = str(pre_pose_masks)

        def _cleanup_temp_masks() -> None:
            if masked_sfm_dir is not None:
                shutil.rmtree(masked_sfm_dir, ignore_errors=True)
            if colmap_mask_dir is not None:
                shutil.rmtree(colmap_mask_dir, ignore_errors=True)

        try:
            if pose_backend == "colmap-sparse":
                m_dir, _ = _ensure_masked_images()
                _, reg, used = run_colmap_sparse_metal(
                    work_dir, n_imgs, camera_model=camera_model,
                    shared_intrinsics=shared_intrinsics, matcher=matcher,
                    min_reg_frac=min_reg_frac, sfm_images_dir=m_dir,
                )
                _record_final_masks(remapped_for_cs=True)
                return None, reg, used

            if pose_backend == "auto":
                cs_model_ok = camera_model in COLMAP_SPARSE_CAMERA_MODELS
                cs_ok = (sfm_metal is not None and cs_model_ok and 2 <= n_imgs <= 256)
                prefer_desktop_metal = (
                    (turntable and colmap_path is not None)
                    or (colmap_is_metal and not ordered and n_imgs > 128)
                )
                candidates: list[str] = []
                if prefer_desktop_metal:
                    if colmap_path is not None:
                        candidates.append("desktop")
                    if cs_ok:
                        candidates.append("colmap-sparse")
                else:
                    if cs_ok:
                        candidates.append("colmap-sparse")
                    if colmap_path is not None:
                        candidates.append("desktop")

                best_partial_reg = 0
                best_partial_used = ""
                best_partial_is_cs = False
                best_partial_masks_dir: Optional[str] = None
                partial_bak = work_dir / "_sparse_partial_bak"
                orig_imgs_bak = work_dir / "_images_orig_bak"
                orig_depths_bak = work_dir / "_depths_orig_bak"
                orig_plinth_bak = work_dir / "_plinth_orig_bak"
                cs_published = False
                for p_bak in (partial_bak, orig_imgs_bak, orig_depths_bak, orig_plinth_bak):
                    if p_bak.is_dir():
                        shutil.rmtree(p_bak, ignore_errors=True)
                    elif p_bak.exists():
                        p_bak.unlink(missing_ok=True)
                last_err: Optional[Exception] = None

                def _cleanup_backups() -> None:
                    for p_bak in (partial_bak, orig_imgs_bak, orig_depths_bak, orig_plinth_bak):
                        if p_bak.is_dir():
                            shutil.rmtree(p_bak, ignore_errors=True)
                        elif p_bak.exists():
                            p_bak.unlink(missing_ok=True)

                def _link_copy_fallback(src_p: str, dst_p: str) -> None:
                    try:
                        os.link(src_p, dst_p)
                    except OSError:
                        shutil.copy2(src_p, dst_p)

                def _save_partial_snapshot(is_cs: bool) -> None:
                    nonlocal best_partial_is_cs, best_partial_masks_dir
                    if partial_bak.exists():
                        shutil.rmtree(partial_bak, ignore_errors=True)
                    partial_bak.mkdir(parents=True, exist_ok=True)
                    if (work_dir / "sparse").is_dir():
                        shutil.copytree(work_dir / "sparse", partial_bak / "sparse")
                    if (work_dir / "images").is_dir():
                        shutil.copytree(work_dir / "images", partial_bak / "images", copy_function=_link_copy_fallback)
                    if (work_dir / "depths").is_dir():
                        shutil.copytree(work_dir / "depths", partial_bak / "depths", copy_function=_link_copy_fallback)
                    if (work_dir / "masks").is_dir():
                        shutil.copytree(work_dir / "masks", partial_bak / "masks", copy_function=_link_copy_fallback)
                    if (work_dir / "plinth_meta.json").is_file():
                        shutil.copy2(work_dir / "plinth_meta.json", partial_bak / "plinth_meta.json")
                    if (work_dir / "_cs_name_map.json").is_file():
                        shutil.copy2(work_dir / "_cs_name_map.json", partial_bak / "_cs_name_map.json")
                    best_partial_is_cs = is_cs
                    best_partial_masks_dir = out_state.get("masks_dir") if out_state is not None else None

                def _restore_partial_snapshot() -> None:
                    if not partial_bak.is_dir():
                        return
                    if (partial_bak / "sparse").is_dir():
                        shutil.rmtree(work_dir / "sparse", ignore_errors=True)
                        shutil.copytree(partial_bak / "sparse", work_dir / "sparse")
                    if (partial_bak / "images").is_dir():
                        shutil.rmtree(work_dir / "images", ignore_errors=True)
                        shutil.copytree(partial_bak / "images", work_dir / "images", copy_function=_link_copy_fallback)
                    if (partial_bak / "depths").is_dir():
                        shutil.rmtree(work_dir / "depths", ignore_errors=True)
                        shutil.copytree(partial_bak / "depths", work_dir / "depths", copy_function=_link_copy_fallback)
                    if (partial_bak / "masks").is_dir():
                        shutil.rmtree(work_dir / "masks", ignore_errors=True)
                        shutil.copytree(partial_bak / "masks", work_dir / "masks", copy_function=_link_copy_fallback)
                    if (partial_bak / "plinth_meta.json").is_file():
                        shutil.copy2(partial_bak / "plinth_meta.json", work_dir / "plinth_meta.json")
                    if (partial_bak / "_cs_name_map.json").is_file():
                        shutil.copy2(partial_bak / "_cs_name_map.json", work_dir / "_cs_name_map.json")
                    if out_state is not None and best_partial_masks_dir is not None:
                        out_state["masks_dir"] = best_partial_masks_dir
                        if best_partial_is_cs:
                            out_state["masks_remapped"] = True
                        else:
                            out_state.pop("masks_remapped", None)

                def _backup_orig_safe() -> None:
                    if orig_imgs_bak.exists():
                        return
                    shutil.copytree(work_dir / "images", orig_imgs_bak, copy_function=_link_copy_fallback)
                    if (work_dir / "depths").is_dir():
                        shutil.copytree(work_dir / "depths", orig_depths_bak, copy_function=_link_copy_fallback)
                    if (work_dir / "plinth_meta.json").is_file():
                        shutil.copy2(work_dir / "plinth_meta.json", orig_plinth_bak)

                def _restore_orig_safe() -> None:
                    nonlocal cs_published
                    if not cs_published or not orig_imgs_bak.exists():
                        return
                    shutil.rmtree(work_dir / "images", ignore_errors=True)
                    shutil.copytree(orig_imgs_bak, work_dir / "images", copy_function=_link_copy_fallback)
                    if orig_depths_bak.is_dir():
                        shutil.rmtree(work_dir / "depths", ignore_errors=True)
                        shutil.copytree(orig_depths_bak, work_dir / "depths", copy_function=_link_copy_fallback)
                    if orig_plinth_bak.is_file():
                        shutil.copy2(orig_plinth_bak, work_dir / "plinth_meta.json")
                    if (work_dir / "masks").is_dir() and out_state and out_state.get("masks_remapped"):
                        shutil.rmtree(work_dir / "masks", ignore_errors=True)
                        out_state.pop("masks_remapped", None)
                    cs_published = False

                try:
                    for cand in candidates:
                        try:
                            if cand == "colmap-sparse":
                                m_dir, _ = _ensure_masked_images()
                                _backup_orig_safe()
                                _, reg, used = run_colmap_sparse_metal(
                                    work_dir, n_imgs, camera_model=camera_model,
                                    shared_intrinsics=shared_intrinsics, matcher=matcher,
                                    min_reg_frac=min_reg_frac, sfm_images_dir=m_dir,
                                )
                                cs_published = True
                                if reg >= min_required:
                                    _record_final_masks(remapped_for_cs=True)
                                    return None, reg, used
                                if reg > best_partial_reg:
                                    best_partial_reg, best_partial_used = reg, used
                                    _record_final_masks(remapped_for_cs=True)
                                    _save_partial_snapshot(is_cs=True)
                                last_err = RuntimeError(
                                    f"{used} registered only {reg}/{n_imgs} views (< {min_required} required)."
                                )
                                print(f"[capture_to_splat] {last_err}")
                                # Restore original filenames/sidecars before trying desktop or neural fallback.
                                _restore_orig_safe()
                            else:
                                _restore_orig_safe()
                                cm_mask = _ensure_colmap_masks()
                                _, reg, used = run_sfm(
                                    work_dir, n_imgs, sfm_backend="auto",
                                    camera_model=camera_model, shared_intrinsics=shared_intrinsics,
                                    matcher=matcher, ordered_sequence=ordered, colmap_bin=colmap_path,
                                    mask_path=cm_mask,
                                )
                                if reg >= min_required:
                                    _record_final_masks(remapped_for_cs=False)
                                    return None, reg, used
                                if reg > best_partial_reg:
                                    best_partial_reg, best_partial_used = reg, used
                                    _record_final_masks(remapped_for_cs=False)
                                    _save_partial_snapshot(is_cs=False)
                                last_err = RuntimeError(
                                    f"{used} registered only {reg}/{n_imgs} views (< {min_required} required)."
                                )
                                print(f"[capture_to_splat] {last_err}")
                        except Exception as exc:
                            last_err = exc
                            if cand == "colmap-sparse":
                                _restore_orig_safe()
                            print(f"[capture_to_splat] SfM candidate '{cand}' failed ({exc}).")

                    # No SfM candidate met min_reg_frac: fall back to neural pose (within safe view budget).
                    can_neural = (neural_fallback_max_views <= 0 or n_imgs <= neural_fallback_max_views)
                    if can_neural:
                        from neural_pose import try_auto_neural_pose_pipeline
                        _restore_orig_safe()
                        # Clear any stale partial SfM model before publishing neural fallback output
                        # so colmap_loader.mm never mixes old .bin cameras/points with neural depths.
                        shutil.rmtree(work_dir / "sparse", ignore_errors=True)
                        m_dir, m_paths = _ensure_masked_images()
                        print(
                            f"[capture_to_splat] SfM did not meet {min_required}/{n_imgs} views; "
                            "attempting automatic neural pose fallback (DA3-Pose / VGGT-1B)..."
                        )
                        auto_res = None
                        try:
                            auto_res = try_auto_neural_pose_pipeline(
                                work_dir, out_dir, model_id=neural_model,
                                max_points=neural_max_points, conf_percentile=neural_conf_percentile,
                                inference_images_dir=m_dir, mask_paths=m_paths, invert_masks=invert_masks,
                            )
                        except Exception as exc:
                            last_err = exc
                            print(f"[capture_to_splat] WARNING: Neural pose fallback failed ({exc}).")
                        if auto_res is not None:
                            dep_dir, reg, used = auto_res
                            _record_final_masks(remapped_for_cs=False)
                            print(f"[capture_to_splat] Neural fallback succeeded: {used}-Fallback ({reg} views).")
                            return dep_dir, reg, f"{used}-Fallback"
                    else:
                        print(
                            f"[capture_to_splat] Skipping automatic neural pose fallback "
                            f"({n_imgs} views > neural_fallback_max_views={neural_fallback_max_views})."
                        )

                    if best_partial_reg >= 2:
                        _restore_partial_snapshot()
                        print(
                            f"[capture_to_splat] WARNING: Keeping partial SfM reconstruction "
                            f"{best_partial_used} ({best_partial_reg}/{n_imgs} views)."
                        )
                        return None, best_partial_reg, best_partial_used

                    detail = f" Last error: {last_err}" if last_err is not None else ""
                    raise RuntimeError(
                        f"No pose backend registered enough views for {n_imgs} images "
                        f"(camera model '{camera_model}', min_reg_frac={min_reg_frac:.2f}).{detail} "
                        "Try --pose-backend da3|vggt, lower --min-reg-frac, or install colmap-metal."
                    )
                finally:
                    _cleanup_backups()

            cm_mask = _ensure_colmap_masks()
            _, reg, used = run_sfm(
                work_dir, n_imgs,
                sfm_backend=pose_backend if pose_backend in ("colmap-metal", "glomap", "colmap") else "auto",
                camera_model=camera_model, shared_intrinsics=shared_intrinsics,
                matcher=matcher, ordered_sequence=ordered, colmap_bin=colmap_path,
                mask_path=cm_mask,
            )
            _record_final_masks(remapped_for_cs=False)
            return None, reg, used
        finally:
            _cleanup_temp_masks()

    if src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS:
        work_dir = extract_sharp_video_frames(src, out_dir, fps=video_fps, max_frames=max_frames)
        n_imgs = sum(1 for p in (work_dir / "images").glob("*.jpg"))
        pre_pose_masks = _maybe_pre_pose_masks(work_dir)
        tt_suffix = "+Turntable" if turntable else ""
        if pose_backend in ("vggt", "da3"):
            from neural_pose import run_neural_pose_pipeline
            m_dir: Optional[Path] = None
            m_paths: Optional[list[Optional[Path]]] = None
            try:
                if pre_pose_masks is not None:
                    m_dir, m_paths = _create_masked_sfm_images(
                        work_dir / "images", pre_pose_masks, work_dir / "_images_masked_sfm",
                        invert_masks=invert_masks,
                    )
                dep_dir, reg = run_neural_pose_pipeline(
                    work_dir, out_dir, backend=pose_backend, model_id=neural_model,
                    max_points=neural_max_points, conf_percentile=neural_conf_percentile,
                    inference_images_dir=m_dir, mask_paths=m_paths, invert_masks=invert_masks,
                )
            finally:
                if m_dir is not None:
                    shutil.rmtree(m_dir, ignore_errors=True)
            if pre_pose_masks is not None and out_state is not None:
                out_state["masks_dir"] = str(pre_pose_masks)
            return work_dir, f"Video+{pose_backend.upper()}{tt_suffix}", dep_dir, reg
        if (
            pose_backend == "auto"
            and find_sfm_metal_binary() is None
            and find_colmap_binary(colmap_bin) is None
            and (neural_fallback_max_views <= 0 or n_imgs <= neural_fallback_max_views)
        ):
            from neural_pose import try_auto_neural_pose_pipeline
            m_dir = None
            m_paths = None
            try:
                if pre_pose_masks is not None:
                    m_dir, m_paths = _create_masked_sfm_images(
                        work_dir / "images", pre_pose_masks, work_dir / "_images_masked_sfm",
                        invert_masks=invert_masks,
                    )
                auto_res = try_auto_neural_pose_pipeline(
                    work_dir, out_dir, model_id=neural_model,
                    max_points=neural_max_points, conf_percentile=neural_conf_percentile,
                    inference_images_dir=m_dir, mask_paths=m_paths, invert_masks=invert_masks,
                )
            finally:
                if m_dir is not None:
                    shutil.rmtree(m_dir, ignore_errors=True)
            if auto_res is not None:
                dep_dir, reg, used = auto_res
                if pre_pose_masks is not None and out_state is not None:
                    out_state["masks_dir"] = str(pre_pose_masks)
                return work_dir, f"Video+{used}{tt_suffix}", dep_dir, reg
        dep_dir, reg, used = _run_best_sfm(work_dir, n_imgs, ordered=True, pre_pose_masks=pre_pose_masks)
        return work_dir, f"Video+{used}{tt_suffix}", dep_dir, reg

    if (src / "ARQuickScan.json").is_file():
        qs = json.loads((src / "ARQuickScan.json").read_text())
        n_frames = len(qs.get("frames", []))
        if refine_arquickscan:
            sfm_bin = find_sfm_metal_binary()
            if sfm_bin is None:
                raise RuntimeError("instantgs-sfm-metal not found for --refine-arquickscan")
            refined_dir = out_dir / "refined_quickscan"
            if src.resolve() == refined_dir.resolve():
                print(f"[capture_to_splat] Input is already refined at {refined_dir}; reusing without deleting.")
                return refined_dir, "PlinthQuickScan+Refined+Depth", None, n_frames
            staging_dir = out_dir / f".refined_quickscan_stage_{os.getpid()}"
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            print(f"[capture_to_splat] Refining {n_frames} ARQuickScan poses with Metal SIFT BA...")
            subprocess.check_call([
                str(sfm_bin),
                "--refine-arquickscan", str(src),
                "--out", str(staging_dir),
            ])
            if refined_dir.exists():
                shutil.rmtree(refined_dir)
            staging_dir.rename(refined_dir)
            return refined_dir, "PlinthQuickScan+Refined+Depth", None, n_frames
        return src, "PlinthQuickScan+Depth", None, n_frames

    if (src / "metadata").is_file() and (src / "rgbd").is_dir():
        meta = json.loads((src / "metadata").read_text())
        rgbd_dir = src / "rgbd"
        poses = meta.get("poses", [])
        n_frames = sum(
            1 for i in range(len(poses))
            if any((rgbd_dir / f"{i}{ext}").is_file() for ext in (".jpg", ".jpeg", ".png"))
        )
        has_lzfse_depth = any(rgbd_dir.glob("*.depth"))
        kind = "Record3D+Depth" if has_lzfse_depth else "Record3D"
        return src, kind, None, n_frames

    kf_dir = src / "keyframes"
    if (kf_dir / "corrected_images").is_dir() and (kf_dir / "corrected_cameras").is_dir():
        img_dir = kf_dir / "corrected_images"
        cam_dir = kf_dir / "corrected_cameras"
        n_frames = sum(
            1 for cf in cam_dir.glob("*.json")
            if any((img_dir / f"{cf.stem}{ext}").is_file() for ext in (".jpg", ".jpeg", ".png"))
        )
        has_dep = (kf_dir / "depth").is_dir() and any((kf_dir / "depth").iterdir())
        return src, ("Polycam+Depth" if has_dep else "Polycam"), None, n_frames
    if (kf_dir / "images").is_dir() and (kf_dir / "cameras").is_dir():
        img_dir = kf_dir / "images"
        cam_dir = kf_dir / "cameras"
        n_frames = sum(
            1 for cf in cam_dir.glob("*.json")
            if any((img_dir / f"{cf.stem}{ext}").is_file() for ext in (".jpg", ".jpeg", ".png"))
        )
        has_dep = (kf_dir / "depth").is_dir() and any((kf_dir / "depth").iterdir())
        return src, ("Polycam+Depth" if has_dep else "Polycam"), None, n_frames

    for name in ("transforms.json", "transforms_train.json"):
        tf_path = src / name
        if tf_path.is_file():
            tf = json.loads(tf_path.read_text())
            frames = tf.get("frames", [])
            has_json_depth = any("depth_file_path" in f for f in frames)
            dep_dir = None
            if not has_json_depth:
                for cand in ("depths", "depth"):
                    if (src / cand).is_dir():
                        dep_dir = src / cand
                        break
            kind = "Polycam/ARKit/Nerfstudio"
            if has_json_depth or dep_dir is not None:
                kind += "+Depth"
            return src, kind, dep_dir, len(frames)

    if (src / "sparse").is_dir():
        dep_dir = None
        for cand in ("depths", "depth"):
            if (src / cand).is_dir():
                dep_dir = src / cand
                break
        n_imgs = 0
        for cand in ("images", "images_2"):
            if (src / cand).is_dir():
                n_imgs = sum(1 for p in (src / cand).iterdir() if p.is_file())
                break
        return src, "COLMAP", dep_dir, n_imgs

    # Unposed photo folder (images/ or direct image files)
    unposed = discover_unposed_images(src)
    if len(unposed) >= 2:
        work_dir, n_imgs = prepare_unposed_images(
            src, out_dir, max_frames=photo_max_frames, blur_filter=blur_filter
        )
        plinth_meta = work_dir / "plinth_meta.json"
        pre_pose_masks = _maybe_pre_pose_masks(work_dir)
        tt_suffix = "+Turntable" if turntable else ""
        if pose_backend in ("vggt", "da3"):
            from neural_pose import run_neural_pose_pipeline
            m_dir: Optional[Path] = None
            m_paths: Optional[list[Optional[Path]]] = None
            try:
                if pre_pose_masks is not None:
                    m_dir, m_paths = _create_masked_sfm_images(
                        work_dir / "images", pre_pose_masks, work_dir / "_images_masked_sfm",
                        invert_masks=invert_masks,
                    )
                dep_dir, reg = run_neural_pose_pipeline(
                    work_dir, out_dir, backend=pose_backend, model_id=neural_model,
                    max_points=neural_max_points, conf_percentile=neural_conf_percentile,
                    inference_images_dir=m_dir, mask_paths=m_paths, invert_masks=invert_masks,
                )
            finally:
                if m_dir is not None:
                    shutil.rmtree(m_dir, ignore_errors=True)
            if pre_pose_masks is not None and out_state is not None:
                out_state["masks_dir"] = str(pre_pose_masks)
            kind = f"UnposedImages+{pose_backend.upper()}{tt_suffix}"
            if plinth_meta.is_file():
                p_has_dep, p_dm, p_grav = align_colmap_with_plinth_meta(work_dir, plinth_meta)
                if p_has_dep:
                    dep_dir = work_dir / "depths"
                    kind += "+Depth" if p_dm == "metric" else ("+RelDisparity" if p_dm == "pearson_disp" else "+UnalignedDepth")
                if p_grav:
                    kind += "+Gravity"
            return work_dir, kind, dep_dir, reg
        if (
            pose_backend == "auto"
            and find_sfm_metal_binary() is None
            and find_colmap_binary(colmap_bin) is None
            and (neural_fallback_max_views <= 0 or n_imgs <= neural_fallback_max_views)
        ):
            from neural_pose import try_auto_neural_pose_pipeline
            m_dir = None
            m_paths = None
            try:
                if pre_pose_masks is not None:
                    m_dir, m_paths = _create_masked_sfm_images(
                        work_dir / "images", pre_pose_masks, work_dir / "_images_masked_sfm",
                        invert_masks=invert_masks,
                    )
                auto_res = try_auto_neural_pose_pipeline(
                    work_dir, out_dir, model_id=neural_model,
                    max_points=neural_max_points, conf_percentile=neural_conf_percentile,
                    inference_images_dir=m_dir, mask_paths=m_paths, invert_masks=invert_masks,
                )
            finally:
                if m_dir is not None:
                    shutil.rmtree(m_dir, ignore_errors=True)
            if auto_res is not None:
                dep_dir, reg, used = auto_res
                if pre_pose_masks is not None and out_state is not None:
                    out_state["masks_dir"] = str(pre_pose_masks)
                kind = f"UnposedImages+{used}{tt_suffix}"
                if plinth_meta.is_file():
                    p_has_dep, p_dm, p_grav = align_colmap_with_plinth_meta(work_dir, plinth_meta)
                    if p_has_dep:
                        dep_dir = work_dir / "depths"
                        kind += "+Depth" if p_dm == "metric" else ("+RelDisparity" if p_dm == "pearson_disp" else "+UnalignedDepth")
                    if p_grav:
                        kind += "+Gravity"
                return work_dir, kind, dep_dir, reg
        dep_dir, reg, used = _run_best_sfm(work_dir, n_imgs, ordered=False, pre_pose_masks=pre_pose_masks)
        kind = f"UnposedImages+{used}{tt_suffix}"
        if plinth_meta.is_file():
            p_has_dep, p_dm, p_grav = align_colmap_with_plinth_meta(work_dir, plinth_meta)
            if p_has_dep:
                dep_dir = work_dir / "depths"
                kind += "+Depth" if p_dm == "metric" else ("+RelDisparity" if p_dm == "pearson_disp" else "+UnalignedDepth")
            if p_grav:
                kind += "+Gravity"
        return work_dir, kind, dep_dir, reg

    raise RuntimeError(
        f"Unrecognized capture layout at {src} (expected transforms.json, sparse/, Record3D metadata+rgbd/, video, or >=2 unposed images)"
    )


def depth_to_disparity(depth_f32):
    """Converts Depth Anything V3 positive relative depth to strictly positive float32 disparity for pearson_disp."""
    import numpy as np

    arr = np.asarray(depth_f32, dtype=np.float32)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    pos = arr[arr > 0.0]
    if pos.size == 0:
        return np.ones_like(arr, dtype=np.float32)
    floor = max(1.0e-4, float(np.percentile(pos, 1)) * 0.1)
    disp = np.where(arr > 0.0, 1.0 / np.maximum(arr, floor), 0.0).astype(np.float32)
    return np.ascontiguousarray(disp)


def _file_signature(path: Path) -> dict[str, object]:
    """Computes size + SHA-256 fingerprint for cache validation."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": h.hexdigest()}


def _coreml_signature(coreml_path: Path) -> dict[str, object]:
    """Computes lightweight metadata fingerprint for a CoreML model file or .mlpackage dir."""
    resolved = coreml_path.resolve()
    if resolved.is_file():
        st = resolved.stat()
        return {"path": str(resolved), "entries": [["", st.st_size, st.st_mtime_ns]]}
    entries: list[list[object]] = []
    if resolved.is_dir():
        for p in sorted(resolved.rglob("*")):
            if p.is_file():
                st = p.stat()
                entries.append([p.relative_to(resolved).as_posix(), st.st_size, st.st_mtime_ns])
    return {"path": str(resolved), "entries": entries}


def _discover_dataset_images(dataset_dir: Path) -> list[tuple[str, Path]]:
    """Returns list of (relative_stem_key, image_path) preserving unique paths per frame."""
    results: list[tuple[str, Path]] = []
    ds_abs = os.path.normpath(os.path.abspath(str(dataset_dir)))
    for name in ("transforms.json", "transforms_train.json"):
        tf_path = dataset_dir / name
        if tf_path.is_file():
            tf = json.loads(tf_path.read_text())
            seen_paths: set[Path] = set()
            seen_keys: set[str] = set()
            for f in tf.get("frames", []):
                fp = f.get("file_path", "")
                if not fp:
                    continue
                raw_p = Path(fp)
                if raw_p.is_absolute():
                    p = raw_p
                    logical_p = Path(os.path.normpath(os.path.abspath(str(raw_p))))
                else:
                    p = dataset_dir / fp
                    logical_p = Path(os.path.normpath(os.path.join(ds_abs, fp)))
                if not p.is_file():
                    for ext in (".jpg", ".jpeg", ".png"):
                        cand = p.with_suffix(ext)
                        if cand.is_file():
                            p = cand
                            break
                if p.is_file():
                    canon = p.resolve()
                    if canon in seen_paths:
                        continue
                    seen_paths.add(canon)
                    rel_posix = Path(os.path.relpath(str(logical_p), ds_abs)).as_posix()
                    if rel_posix != ".." and not rel_posix.startswith("../"):
                        rel_stem = Path(rel_posix).with_suffix("").as_posix()
                    else:
                        parent_name = logical_p.parent.name
                        stem = logical_p.stem
                        rel_stem = f"{parent_name}/{stem}" if parent_name and parent_name not in (".", "..") else stem
                    if rel_stem in seen_keys:
                        digest = hashlib.sha256(str(canon).encode("utf-8")).hexdigest()[:8]
                        rel_stem = f"{rel_stem}_{digest}"
                    seen_keys.add(rel_stem)
                    results.append((rel_stem, p))
            if results:
                return results
    for cand_name in ("images", "images_2"):
        img_dir = dataset_dir / cand_name
        if img_dir.is_dir():
            for p in sorted(img_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
                    rel = p.relative_to(img_dir).with_suffix("").as_posix()
                    results.append((rel, p))
            if results:
                return results
    # Native raw Polycam keyframes/
    kf_dir = dataset_dir / "keyframes"
    for kf_sub in ("corrected_images", "images"):
        img_dir = kf_dir / kf_sub
        if img_dir.is_dir():
            for p in sorted(img_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    results.append((p.stem, p))
            if results:
                return results
    # Plinth ARQuickScan.json
    qs_path = dataset_dir / "ARQuickScan.json"
    if qs_path.is_file():
        qs = json.loads(qs_path.read_text())
        for f in qs.get("frames", []):
            fn = f.get("imageFilename", "")
            if fn and (dataset_dir / fn).is_file():
                results.append((Path(fn).stem, dataset_dir / fn))
        if results:
            return results
    # Native raw Record3D rgbd/
    rgbd_dir = dataset_dir / "rgbd"
    if (dataset_dir / "metadata").is_file() and rgbd_dir.is_dir():
        for p in sorted(rgbd_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                results.append((p.stem, p))
        if results:
            return results
    return results


def _resize_depth_to(depth_arr, width: int, height: int):
    import numpy as np
    from PIL import Image

    if depth_arr.shape[1] == width and depth_arr.shape[0] == height:
        return np.ascontiguousarray(depth_arr, dtype=np.float32)
    pil_d = Image.fromarray(np.asarray(depth_arr, dtype=np.float32), mode="F")
    return np.ascontiguousarray(
        np.asarray(pil_d.resize((width, height), resample=Image.BILINEAR), dtype=np.float32)
    )


def run_depth_anything_v3_coreml(image_paths: list[tuple[str, Path]], out_dir: Path, coreml_path: Path) -> None:
    import coremltools as ct  # type: ignore
    import numpy as np
    from PIL import Image

    model = ct.models.MLModel(str(coreml_path), compute_units=ct.ComputeUnit.ALL)
    spec = model.get_spec()
    in_desc = spec.description.input[0]
    in_name = in_desc.name
    in_w, in_h = 504, 504
    if in_desc.type.HasField("imageType"):
        in_w = int(in_desc.type.imageType.width)
        in_h = int(in_desc.type.imageType.height)
    out_name = spec.description.output[0].name

    for rel_stem, img_p in image_paths:
        dst = out_dir / f"{rel_stem}.npy"
        if dst.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            inp = rgb.resize((in_w, in_h), resample=Image.BICUBIC)
        pred = model.predict({in_name: inp})
        raw = np.asarray(pred[out_name], dtype=np.float32).squeeze()
        if raw.ndim != 2:
            raise RuntimeError(f"Unexpected CoreML depth output shape: {raw.shape}")
        depth = _resize_depth_to(raw, orig_w, orig_h)
        np.save(dst, depth_to_disparity(depth))


def run_depth_anything_v3_mps(
    image_paths: list[tuple[str, Path]],
    out_dir: Path,
    model_id: str,
    batch_size: int = 4,
) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from depth_anything_3.api import DepthAnything3  # type: ignore

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[capture_to_splat] Loading Depth Anything V3 ({model_id}) on {device}...")
    model = DepthAnything3.from_pretrained(model_id).to(device=device)
    model.eval()

    pending = [(rel, p) for rel, p in image_paths if not (out_dir / f"{rel}.npy").is_file()]
    bs = max(1, int(batch_size))
    with torch.no_grad():
        for i in range(0, len(pending), bs):
            chunk = pending[i : i + bs]
            paths_str = [str(p) for _, p in chunk]
            pred = model.inference(paths_str)
            depths = np.asarray(pred.depth, dtype=np.float32)
            for j, (rel_stem, img_p) in enumerate(chunk):
                with Image.open(img_p) as im:
                    orig_w, orig_h = im.size
                d_map = _resize_depth_to(depths[j], orig_w, orig_h)
                dst = out_dir / f"{rel_stem}.npy"
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(dst, depth_to_disparity(d_map))


def _write_cache_manifest(manifest_path: Path, data: dict[str, object]) -> None:
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, sort_keys=True))
    os.replace(tmp_path, manifest_path)


def generate_monocular_depths(
    dataset_dir: Path,
    out_dir: Path,
    mode: str = "auto",
    model_id: str = "depth-anything/DA3MONO-LARGE",
    coreml_path: Optional[Path] = None,
    batch_size: int = 4,
    backend_fn=None,
) -> Optional[Path]:
    """Generates Depth Anything V3 disparity .npy maps for pearson_disp supervision."""
    if mode == "off":
        return None
    image_paths = _discover_dataset_images(dataset_dir)
    if not image_paths:
        return None
    dep_dir = out_dir / "_da3_depths"
    dep_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dep_dir / ".da3_cache_manifest.json"

    backend_kind = "custom" if backend_fn is not None else ("coreml" if coreml_path is not None else "mps")
    cfg_key: dict[str, object] = {
        "backend": backend_kind,
        "model_id": model_id if backend_kind != "coreml" else "",
        "coreml": _coreml_signature(coreml_path) if (coreml_path is not None and coreml_path.exists()) else None,
    }

    prev_frames: dict[str, object] = {}
    prev_depth_map: dict[str, object] = {}
    config_matches = False
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text())
            if loaded.get("version") == 1 and loaded.get("config") == cfg_key and isinstance(loaded.get("frames"), dict):
                prev_frames = loaded["frames"]
                if isinstance(loaded.get("depth_map"), dict):
                    prev_depth_map = loaded["depth_map"]
                config_matches = True
        except Exception:
            prev_frames = {}
            prev_depth_map = {}
            config_matches = False

    if not config_matches:
        # Invalidate manifest before removing or replacing any cached depth map so an
        # interrupted run can never leave stale config metadata pointing at partial files.
        manifest_path.unlink(missing_ok=True)
        for stale in list(dep_dir.rglob("*.npy")):
            stale.unlink(missing_ok=True)

    current_sigs: dict[str, dict[str, object]] = {}
    current_canon: dict[str, str] = {}
    missing: list[tuple[str, Path]] = []
    valid_keys: set[str] = set()
    for rel_stem, img_p in image_paths:
        valid_keys.add(rel_stem)
        sig = _file_signature(img_p)
        current_sigs[rel_stem] = sig
        current_canon[rel_stem] = str(img_p.resolve())
        dst = dep_dir / f"{rel_stem}.npy"
        if config_matches and prev_frames.get(rel_stem) == sig and dst.is_file():
            continue
        dst.unlink(missing_ok=True)
        missing.append((rel_stem, img_p))

    removed_orphan = False
    for existing in list(dep_dir.rglob("*.npy")):
        rel_key = existing.relative_to(dep_dir).with_suffix("").as_posix()
        if rel_key not in valid_keys:
            existing.unlink(missing_ok=True)
            removed_orphan = True

    def _build_depth_map() -> dict[str, str]:
        return {
            current_canon[rel_stem]: f"{rel_stem}.npy"
            for rel_stem, _ in image_paths
            if (dep_dir / f"{rel_stem}.npy").is_file()
        }

    def _commit_manifest() -> None:
        recorded = {
            rel_stem: current_sigs[rel_stem]
            for rel_stem, _ in image_paths
            if (dep_dir / f"{rel_stem}.npy").is_file()
        }
        _write_cache_manifest(
            manifest_path,
            {"version": 1, "config": cfg_key, "frames": recorded, "depth_map": _build_depth_map()},
        )

    if not missing:
        if removed_orphan or prev_depth_map != _build_depth_map():
            _commit_manifest()
        print(f"[capture_to_splat] Reusing {len(image_paths)} cached DA3 disparity maps in {dep_dir}")
        return dep_dir

    # Invalidate manifest before generating replacement depth maps so an interrupted
    # run with a different model cannot mix results across cache hits.
    manifest_path.unlink(missing_ok=True)

    if backend_fn is not None:
        backend_fn(missing, dep_dir)
        _commit_manifest()
        return dep_dir

    if coreml_path is not None:
        if not coreml_path.exists():
            msg = f"Depth Anything V3 CoreML package not found: {coreml_path}"
            if mode == "on":
                raise FileNotFoundError(msg)
            print(f"[capture_to_splat] {msg}; continuing without mono depth.")
            return None
        try:
            run_depth_anything_v3_coreml(missing, dep_dir, coreml_path)
            _commit_manifest()
            print(f"[capture_to_splat] Generated {len(missing)} DA3 CoreML disparity maps -> {dep_dir}")
            return dep_dir
        except Exception as exc:
            if mode == "on":
                raise
            print(f"[capture_to_splat] DA3 CoreML unavailable ({exc}); continuing without mono depth.")
            return None

    try:
        import depth_anything_3  # type: ignore  # noqa: F401
    except ImportError:
        msg = (
            "Depth Anything V3 not installed "
            "(install via: pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3)"
        )
        if mode == "on":
            raise RuntimeError(msg)
        print(f"[capture_to_splat] {msg}; continuing without mono depth.")
        return None

    try:
        run_depth_anything_v3_mps(missing, dep_dir, model_id=model_id, batch_size=batch_size)
        _commit_manifest()
        print(f"[capture_to_splat] Generated {len(missing)} DA3 MPS disparity maps -> {dep_dir}")
        return dep_dir
    except Exception as exc:
        if mode == "on":
            raise
        print(f"[capture_to_splat] DA3 MPS inference failed ({exc}); continuing without mono depth.")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Video file or capture folder (Polycam, ARKit, Record3D, Nerfstudio, or COLMAP)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output directory for model + exports")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("-r", "--resolution", type=int, default=-1)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--2dgs", dest="use_2dgs", action="store_true", help="Enable 2DGS planar disks + normal loss")
    ap.add_argument("--lambda-normal", type=float, default=None)
    ap.add_argument("--no-bilagrid", action="store_true", help="Disable per-view bilateral grid")
    ap.add_argument("--no-depths", action="store_true", help="Disable depth supervision even if present")
    ap.add_argument("--mono-depth", choices=("auto", "on", "off"), default="auto",
                    help="Run Depth Anything V3 monocular depth when no LiDAR/sensor depth is present")
    ap.add_argument("--depth-model", default="depth-anything/DA3MONO-LARGE",
                    help="Hugging Face model ID for Depth Anything V3 MPS backend")
    ap.add_argument("--depth-coreml", type=Path, default=None,
                    help="Optional path to a Depth Anything V3 CoreML .mlpackage")
    ap.add_argument("--depth-batch", type=int, default=4, help="Batch size for DA3 MPS inference")
    ap.add_argument("--lambda-depth", type=float, default=0.1, help="Initial depth supervision weight")
    ap.add_argument("--depth-mode", choices=("inv", "metric", "pearson", "pearson_disp"), default=None,
                    help="Explicit depth supervision mode override")
    ap.add_argument("--depth-scale", type=float, default=0.0, help="Optional depth unit scale override (0=auto)")
    ap.add_argument("--lambda-distort", type=float, default=None, help="Optional 2DGS depth-distortion weight")
    ap.add_argument("--lambda-opacity-reg", type=float, default=None, help="Optional opacity regularization weight")
    ap.add_argument("--masks", default=None, help="Optional masks directory or 'none'")
    ap.add_argument("--alpha-masks", action="store_true", help="Use image alpha channel as training mask")
    ap.add_argument("--invert-masks", action="store_true", help="Invert training masks")
    ap.add_argument("--auto-mask", choices=("off", "on", "auto"), default="off",
                    help="Run foreground auto-masking (off|on|auto)")
    ap.add_argument("--mask-backend", choices=("birefnet", "vision"), default="birefnet",
                    help="Foreground auto-masking backend: 'birefnet' (default) or 'vision' (fast Apple Vision)")
    ap.add_argument("--mask-model", default="ZhengPeng7/BiRefNet",
                    help="Hugging Face model ID for BiRefNet MPS backend")
    ap.add_argument("--mask-coreml", type=Path, default=None,
                    help="Optional path to a BiRefNet CoreML .mlpackage")
    ap.add_argument("--mask-coreml-output", choices=("logits", "probs"), default="logits",
                    help="CoreML BiRefNet output semantics: 'logits' (apply sigmoid) or 'probs' (already in [0,1])")
    ap.add_argument("--mask-res", type=int, default=1024,
                    help="BiRefNet inference resolution (multiple of 32)")
    ap.add_argument("--mask-batch", type=int, default=2,
                    help="Batch size for BiRefNet MPS inference")
    ap.add_argument("--mask-threshold", type=float, default=0.5,
                    help="Foreground probability threshold in [0, 1]")
    ap.add_argument("--mask-dilate", type=int, default=0,
                    help="Mask dilation radius in pixels")
    ap.add_argument("--mask-erode", type=int, default=0,
                    help="Mask erosion radius in pixels")
    ap.add_argument("--mask-soft", action="store_true",
                    help="Save 8-bit soft alpha matte instead of binary 0/255 PNG")
    ap.add_argument("--no-undistort", action="store_true", help="Disable automatic lens undistortion")
    ap.add_argument("--sh-degree", type=int, default=None, help="Max spherical harmonics degree (0..3)")
    ap.add_argument("--batch-size", type=int, default=0, help="Explicit views per training step (0=auto/progressive)")
    ap.add_argument("--low-vram", action="store_true", help="Force bounded LRU image cache")
    ap.add_argument("--mcmc", action="store_true", help="Enable 3DGS-MCMC relocation densification")
    ap.add_argument("--decimate", type=int, default=0, help="Mass-preserving splat decimation target count for exports")
    ap.add_argument("--sog-palette", type=int, default=0, help="SOG v3 SH k-means palette size (0=auto)")
    ap.add_argument("--mesh-res", type=int, default=256, help="TSDF grid max resolution for USDZ export")
    ap.add_argument("--mesh-views", type=int, default=64, help="Views integrated into TSDF")
    ap.add_argument("--mesh-faces", type=int, default=0, help="QEM mesh decimation target face count")
    ap.add_argument("--mesh-texture", action="store_true", help="Bake UV atlas JPEG texture onto USDZ/GLB mesh")
    ap.add_argument("--mesh-atlas-res", type=int, default=2048, help="Mesh UV atlas resolution")
    ap.add_argument("--video-fps", type=float, default=2.0, help="Candidate frame rate when input is a video file")
    ap.add_argument("--max-frames", type=int, default=150, help="Max sharp frames kept when input is a video file")
    ap.add_argument("--photo-max-frames", type=int, default=0, help="Optional max images kept for unposed photo folders (0=all)")
    ap.add_argument("--pose-backend", choices=("auto", "colmap-sparse", "colmap-metal", "glomap", "colmap", "vggt", "da3"), default="auto",
                    help="Pose estimation backend for unposed photo folders and videos")
    ap.add_argument("--turntable", action="store_true",
                    help="Turntable capture mode: run BiRefNet (or explicit --masks) before posing to mask out static background")
    ap.add_argument("--min-reg-frac", type=float, default=0.5,
                    help="Minimum fraction of registered views before auto mode falls back from SfM to neural pose (default: 0.5)")
    ap.add_argument("--neural-fallback-max-views", type=int, default=64,
                    help="Maximum view count eligible for automatic SfM -> neural pose fallback (0=unlimited)")
    ap.add_argument("--colmap-bin", default=None, help="Explicit path to colmap / colmap-metal executable")
    ap.add_argument("--refine-arquickscan", action="store_true",
                    help="Refine ARQuickScan.json camera poses with built-in Metal SIFT bundle adjustment")
    ap.add_argument("--camera-model", choices=SFM_CAMERA_MODELS, default="OPENCV",
                    help="COLMAP/GLOMAP camera distortion model")
    ap.add_argument("--per-image-intrinsics", action="store_true",
                    help="Estimate independent intrinsics per image instead of a shared camera")
    ap.add_argument("--matcher", choices=("auto", "exhaustive", "sequential"), default="auto",
                    help="Feature matching strategy for COLMAP/GLOMAP")
    ap.add_argument("--blur-filter", action="store_true",
                    help="Drop motion-blurred outlier photos before pose estimation")
    ap.add_argument("--neural-model", default=None,
                    help="Optional Hugging Face model ID override for VGGT or DA3-Pose")
    ap.add_argument("--neural-max-points", type=int, default=120000,
                    help="Max dense unprojected points exported by neural pose initialization")
    ap.add_argument("--neural-conf-percentile", type=float, default=25.0,
                    help="Lower confidence percentile dropped during neural point unprojection")
    ap.add_argument("--opt-poses", action="store_true",
                    help="Enable joint camera SE(3) pose refinement during Metal training")
    ap.add_argument("--pose-lr", type=float, default=1e-4, help="Initial SE(3) camera pose learning rate")
    ap.add_argument("--pose-from-iter", type=int, default=100, help="Iteration to start SE(3) pose optimization")
    ap.add_argument("--pose-reg", type=float, default=1e-4, help="L2 prior weight toward initial camera poses")
    ap.add_argument("--gravity-reg", type=float, default=None, help="SO(3) gravity prior weight when gravity.json is present")
    ap.add_argument("--prepare-only", action="store_true",
                    help="Run capture prep / SfM / neural pose / mono depth, write _prepared_dataset.json, and skip CLI training")
    ap.add_argument("--no-sog", action="store_true", help="Skip PlayCanvas SOG v3 export")
    ap.add_argument("--no-usdz", action="store_true", help="Skip TSDF USDZ mesh export")
    ap.add_argument("--train-bin", default=None, help="Explicit path to instantgs-train binary")
    args = ap.parse_args()

    src = args.input.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_state: dict = {}
    dataset_dir, kind, dep_dir, n_imgs = detect_capture(
        src, out_dir,
        video_fps=args.video_fps,
        max_frames=args.max_frames,
        pose_backend=args.pose_backend,
        camera_model=args.camera_model,
        shared_intrinsics=not args.per_image_intrinsics,
        matcher=args.matcher,
        blur_filter=args.blur_filter,
        photo_max_frames=args.photo_max_frames,
        neural_model=args.neural_model,
        neural_max_points=args.neural_max_points,
        neural_conf_percentile=args.neural_conf_percentile,
        colmap_bin=args.colmap_bin,
        refine_arquickscan=args.refine_arquickscan,
        turntable=args.turntable,
        min_reg_frac=args.min_reg_frac,
        neural_fallback_max_views=args.neural_fallback_max_views,
        masks_dir=args.masks,
        invert_masks=args.invert_masks,
        mask_backend=args.mask_backend,
        mask_model=args.mask_model,
        mask_coreml=args.mask_coreml,
        mask_coreml_output=args.mask_coreml_output,
        mask_res=args.mask_res,
        mask_batch=args.mask_batch,
        mask_threshold=args.mask_threshold,
        mask_dilate=args.mask_dilate,
        mask_erode=args.mask_erode,
        mask_soft=args.mask_soft,
        out_state=prep_state,
    )
    print(f"[capture_to_splat] Detected {kind} ({n_imgs} views) at {dataset_dir}")

    is_neural_pose = ("VGGT" in kind) or ("DA3" in kind)
    has_gravity_meta = ("Gravity" in kind) or ("PlinthQuickScan" in kind) or (dataset_dir / "gravity.json").is_file()
    resolved_depth_dir: Optional[Path] = dep_dir
    if "+RelDisparity" in kind and dep_dir is not None:
        resolved_depth_mode: Optional[str] = "pearson_disp"
    elif "+UnalignedDepth" in kind and dep_dir is not None:
        resolved_depth_mode = "pearson"
    elif "+Depth" in kind and dep_dir is not None:
        resolved_depth_mode = "metric"
    elif is_neural_pose and dep_dir is not None:
        resolved_depth_mode = "pearson_disp"
    elif dep_dir is not None:
        resolved_depth_mode = "metric"
    else:
        resolved_depth_mode = None
    if not args.no_depths and resolved_depth_dir is None and "Depth" not in kind and args.mono_depth != "off":
        mono_dir = generate_monocular_depths(
            dataset_dir, out_dir,
            mode=args.mono_depth,
            model_id=args.depth_model,
            coreml_path=args.depth_coreml,
            batch_size=args.depth_batch,
        )
        if mono_dir is not None:
            resolved_depth_dir = mono_dir
            resolved_depth_mode = "pearson_disp"

    def _dataset_has_existing_masks(ds_dir: Path) -> bool:
        existing_masks_dir = ds_dir / "masks"
        if existing_masks_dir.is_dir() and any(p.is_file() for p in existing_masks_dir.rglob("*")):
            return True
        for tf_name in ("transforms.json", "transforms_train.json", "transforms_test.json"):
            tf_path = ds_dir / tf_name
            if not tf_path.is_file():
                continue
            try:
                tf = json.loads(tf_path.read_text())
                if any(bool(f.get("mask_path")) for f in tf.get("frames", [])):
                    return True
            except Exception:
                pass
        return False

    resolved_masks_dir: Optional[str] = prep_state.get("masks_dir") or args.masks
    if prep_state.get("masks_dir"):
        print(f"[capture_to_splat] Reusing pre-pose masks for training -> {resolved_masks_dir}")
    elif resolved_masks_dir is not None and resolved_masks_dir != "none" and "ColmapSparse" in kind:
        resolved_masks_dir = _remap_masks_after_colmap_sparse(dataset_dir, resolved_masks_dir)
    if not prep_state.get("masks_dir") and args.masks is None and args.auto_mask != "off":
        if args.auto_mask == "auto" and _dataset_has_existing_masks(dataset_dir):
            print(f"[capture_to_splat] Existing masks detected for {dataset_dir}; skipping BiRefNet auto-mask.")
        else:
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            try:
                from auto_mask import generate_birefnet_masks
            except ImportError as exc:
                if args.auto_mask == "auto":
                    print(f"[capture_to_splat] BiRefNet auto-mask unavailable ({exc}); continuing without auto-masks.")
                    generate_birefnet_masks = None  # type: ignore[assignment]
                else:
                    raise

            # Always pass invert=False here so --invert-masks is applied solely by instantgs-train
            # (prevents double-inversion and lets users toggle inversion without regenerating masks).
            if generate_birefnet_masks is not None:
                mask_dir = generate_birefnet_masks(
                    dataset_dir=dataset_dir,
                    out_dir=out_dir,
                    mode=args.auto_mask,
                    backend=args.mask_backend,
                    model_id=args.mask_model,
                    coreml_path=args.mask_coreml,
                    coreml_output=args.mask_coreml_output,
                    resolution=args.mask_res,
                    batch_size=args.mask_batch,
                    threshold=args.mask_threshold,
                    dilate_px=args.mask_dilate,
                    erode_px=args.mask_erode,
                    invert=False,
                    soft=args.mask_soft,
                )
                if mask_dir is not None:
                    resolved_masks_dir = str(mask_dir)

    if args.prepare_only:
        prep_meta = {
            "dataset_dir": str(dataset_dir),
            "depths_dir": str(resolved_depth_dir) if resolved_depth_dir is not None else None,
            "depth_mode": resolved_depth_mode,
            "masks_dir": resolved_masks_dir,
            "capture_kind": kind,
            "image_count": int(n_imgs),
            "registered_views": int(n_imgs),
            "recommend_opt_poses": bool(is_neural_pose),
            "has_gravity": bool(has_gravity_meta),
        }
        prep_path = out_dir / "_prepared_dataset.json"
        _write_cache_manifest(prep_path, prep_meta)
        print(f"PREPARED_JSON={prep_path}")
        return 0

    train_bin = find_train_binary(args.train_bin)

    model_dir = out_dir / "model"
    splat_out = out_dir / "scene.splat"
    spz_out = out_dir / "scene.spz"
    sog_out = out_dir / "scene.sog"
    usdz_out = out_dir / "scene.usdz"

    cmd = [
        str(train_bin),
        "-s", str(dataset_dir),
        "-m", str(model_dir),
        "--iterations", str(args.iterations),
        "-r", str(args.resolution),
        "--mip_splatting",
        "--export_splat", str(splat_out),
        "--export_spz", str(spz_out),
    ]
    if not args.no_sog:
        cmd.extend(["--export_sog", str(sog_out)])
        if args.sog_palette > 0:
            cmd.extend(["--sog_palette", str(args.sog_palette)])
    if args.eval:
        cmd.append("--eval")
    if not args.no_bilagrid:
        cmd.append("--bilagrid")
    if args.use_2dgs:
        cmd.append("--2dgs")
    if args.lambda_normal is not None:
        cmd.extend(["--lambda_normal", str(args.lambda_normal)])
    if args.lambda_distort is not None:
        cmd.extend(["--lambda_distort", str(args.lambda_distort)])
    if args.lambda_opacity_reg is not None:
        cmd.extend(["--lambda_opacity_reg", str(args.lambda_opacity_reg)])
    if resolved_masks_dir is not None:
        cmd.extend(["--masks", resolved_masks_dir])
    if args.alpha_masks:
        cmd.append("--alpha_masks")
    if args.invert_masks:
        cmd.append("--invert_masks")
    if args.no_undistort:
        cmd.append("--no_undistort")
    if args.sh_degree is not None:
        cmd.extend(["--sh_degree", str(args.sh_degree)])
    if args.batch_size > 0:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.no_depths:
        cmd.extend(["--depths", "none"])
    elif resolved_depth_dir is not None or "Depth" in kind:
        if resolved_depth_dir is not None:
            cmd.extend(["--depths", str(resolved_depth_dir), "--lambda_depth", str(args.lambda_depth)])
        else:
            cmd.extend(["--lambda_depth", str(args.lambda_depth)])
        dm = args.depth_mode or resolved_depth_mode
        if dm:
            cmd.extend(["--depth_mode", dm])
        if args.depth_scale > 0.0:
            cmd.extend(["--depth_scale", str(args.depth_scale)])
    if args.opt_poses or is_neural_pose:
        cmd.extend([
            "--opt_poses",
            "--pose_lr", str(args.pose_lr),
            "--pose_from_iter", str(args.pose_from_iter),
            "--pose_reg", str(args.pose_reg),
        ])
        if args.gravity_reg is not None:
            cmd.extend(["--gravity_reg", str(args.gravity_reg)])
        elif has_gravity_meta:
            cmd.extend(["--gravity_reg", "0.02"])
    if args.mcmc:
        cmd.append("--mcmc")
    if args.decimate > 0:
        cmd.extend(["--decimate", str(args.decimate)])
    if args.low_vram or n_imgs > 180:
        cmd.append("--low_vram")
    if not args.no_usdz:
        cmd.extend([
            "--export_usdz", str(usdz_out),
            "--mesh_res", str(args.mesh_res),
            "--mesh_views", str(args.mesh_views),
        ])
        if args.mesh_faces > 0:
            cmd.extend(["--mesh_faces", str(args.mesh_faces)])
        if args.mesh_texture:
            cmd.extend(["--mesh_texture", "--mesh_atlas_res", str(args.mesh_atlas_res)])

    print("[capture_to_splat] Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    print(f"[capture_to_splat] Done! Outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
