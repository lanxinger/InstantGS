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


def extract_sharp_video_frames(video_path: Path, out_dir: Path, fps: float = 2.0, max_frames: int = 150) -> Path:
    """Extracts candidate frames with ffmpeg and keeps the sharpest frame per temporal bin."""
    ffmpeg = find_ffmpeg()
    raw_dir = out_dir / "_video_raw_frames"
    work_dir = out_dir / "video_frames"
    img_dir = work_dir / "images"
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


def discover_unposed_images(src: Path) -> list[Path]:
    """Lists unposed photo files in src/images (if present) or directly in src."""
    search_dir = (src / "images") if (src / "images").is_dir() else src
    if not search_dir.is_dir():
        return []
    out = [
        p for p in sorted(search_dir.iterdir(), key=lambda x: x.name)
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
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

    work_dir = out_dir / "sfm_work"
    img_dir = work_dir / "images"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    # First stage/convert so sharpness scoring works even for HEIC/HEIF.
    # Enforce unique lowercased stems across all extensions so COLMAP loader and
    # neural depth maps (<stem>.npy) never collide for mixed-format inputs (e.g. frame.jpg + frame.png).
    staged: list[Path] = []
    used_stems: set[str] = set()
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
        if ext in {".jpg", ".jpeg", ".png"}:
            try:
                os.symlink(p.resolve(), dst)
            except OSError:
                shutil.copy2(p, dst)
        else:
            _convert_image_to_jpeg(p, dst)
        staged.append(dst)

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
        staged = selected

    print(f"[capture_to_splat] Staged {len(staged)} unposed images -> {img_dir}")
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


def run_sfm(
    work_dir: Path,
    n_frames: int,
    sfm_backend: str = "auto",
    camera_model: str = "OPENCV",
    shared_intrinsics: bool = True,
    matcher: str = "auto",
    ordered_sequence: bool = False,
) -> tuple[Path, int, str]:
    """Runs GLOMAP or COLMAP SfM on work_dir/images. Returns (work_dir, registered_views, backend_used)."""
    colmap = _find_tool("colmap")
    glomap = _find_tool("glomap")
    img_dir = work_dir / "images"

    if sfm_backend == "glomap" and not glomap:
        raise RuntimeError(
            "GLOMAP not found (install via 'brew install glomap' or switch pose backend to COLMAP / Neural)."
        )
    if not colmap:
        raise RuntimeError(
            f"Prepared images are saved in {img_dir}; "
            "install COLMAP ('brew install colmap', and optionally 'brew install glomap') or use a neural pose backend (VGGT / DA3)."
        )

    use_glomap = (sfm_backend == "glomap") or (sfm_backend == "auto" and glomap is not None)
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    cam_model = camera_model if camera_model in SFM_CAMERA_MODELS else "OPENCV"
    subprocess.check_call([
        colmap, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(img_dir),
        "--ImageReader.camera_model", cam_model,
        "--ImageReader.single_camera", "1" if shared_intrinsics else "0",
    ])

    if matcher == "sequential" or (matcher == "auto" and ordered_sequence and n_frames > 120):
        matcher_cmd = "sequential_matcher"
    else:
        matcher_cmd = "exhaustive_matcher"
    subprocess.check_call([colmap, matcher_cmd, "--database_path", str(db_path)])

    if use_glomap and glomap:
        print(f"[capture_to_splat] Running GLOMAP global mapper ({n_frames} images, {cam_model}, {matcher_cmd})...")
        subprocess.check_call([
            glomap, "mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
        ])
        backend_used = "GLOMAP"
    else:
        print(f"[capture_to_splat] Running COLMAP incremental mapper ({n_frames} images, {cam_model}, {matcher_cmd})...")
        subprocess.check_call([
            colmap, "mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
        ])
        backend_used = "COLMAP"

    registered = _select_largest_sparse_component(sparse_dir)
    if registered < 2:
        raise RuntimeError(f"{backend_used} registered fewer than 2 views ({registered}).")
    return work_dir, registered, backend_used


def run_colmap_sfm(work_dir: Path, n_frames: int) -> Path:
    """Backward-compatible wrapper around run_sfm()."""
    wdir, _, _ = run_sfm(work_dir, n_frames, sfm_backend="colmap", ordered_sequence=True)
    return wdir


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
) -> tuple[Path, str, Optional[Path], int]:
    """Returns (dataset_dir, capture_kind, depths_dir, image_count)."""
    if src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS:
        work_dir = extract_sharp_video_frames(src, out_dir, fps=video_fps, max_frames=max_frames)
        n_imgs = sum(1 for p in (work_dir / "images").glob("*.jpg"))
        if pose_backend in ("vggt", "da3"):
            from neural_pose import run_neural_pose_pipeline
            dep_dir, reg = run_neural_pose_pipeline(
                work_dir, out_dir, backend=pose_backend, model_id=neural_model,
                max_points=neural_max_points, conf_percentile=neural_conf_percentile,
            )
            return work_dir, f"Video+{pose_backend.upper()}", dep_dir, reg
        if pose_backend == "auto" and not _find_tool("colmap"):
            from neural_pose import try_auto_neural_pose_pipeline
            auto_res = try_auto_neural_pose_pipeline(
                work_dir, out_dir, model_id=neural_model,
                max_points=neural_max_points, conf_percentile=neural_conf_percentile,
            )
            if auto_res is not None:
                dep_dir, reg, used = auto_res
                return work_dir, f"Video+{used}", dep_dir, reg
        _, reg, used = run_sfm(
            work_dir, n_imgs,
            sfm_backend=pose_backend if pose_backend in ("auto", "glomap", "colmap") else "auto",
            camera_model=camera_model,
            shared_intrinsics=shared_intrinsics,
            matcher=matcher,
            ordered_sequence=True,
        )
        return work_dir, f"Video+{used}", None, reg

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
        if pose_backend in ("vggt", "da3"):
            from neural_pose import run_neural_pose_pipeline
            dep_dir, reg = run_neural_pose_pipeline(
                work_dir, out_dir, backend=pose_backend, model_id=neural_model,
                max_points=neural_max_points, conf_percentile=neural_conf_percentile,
            )
            return work_dir, f"UnposedImages+{pose_backend.upper()}", dep_dir, reg
        if pose_backend == "auto" and not _find_tool("colmap"):
            from neural_pose import try_auto_neural_pose_pipeline
            auto_res = try_auto_neural_pose_pipeline(
                work_dir, out_dir, model_id=neural_model,
                max_points=neural_max_points, conf_percentile=neural_conf_percentile,
            )
            if auto_res is not None:
                dep_dir, reg, used = auto_res
                return work_dir, f"UnposedImages+{used}", dep_dir, reg
        _, reg, used = run_sfm(
            work_dir, n_imgs,
            sfm_backend=pose_backend if pose_backend in ("auto", "glomap", "colmap") else "auto",
            camera_model=camera_model,
            shared_intrinsics=shared_intrinsics,
            matcher=matcher,
            ordered_sequence=False,
        )
        return work_dir, f"UnposedImages+{used}", None, reg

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
                    help="Run BiRefNet foreground auto-masking (off|on|auto)")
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
    ap.add_argument("--pose-backend", choices=("auto", "glomap", "colmap", "vggt", "da3"), default="auto",
                    help="Pose estimation backend for unposed photo folders and videos")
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
    ap.add_argument("--prepare-only", action="store_true",
                    help="Run capture prep / SfM / neural pose / mono depth, write _prepared_dataset.json, and skip CLI training")
    ap.add_argument("--no-sog", action="store_true", help="Skip PlayCanvas SOG v3 export")
    ap.add_argument("--no-usdz", action="store_true", help="Skip TSDF USDZ mesh export")
    ap.add_argument("--train-bin", default=None, help="Explicit path to instantgs-train binary")
    args = ap.parse_args()

    src = args.input.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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
    )
    print(f"[capture_to_splat] Detected {kind} ({n_imgs} views) at {dataset_dir}")

    is_neural_pose = ("VGGT" in kind) or ("DA3" in kind)
    resolved_depth_dir: Optional[Path] = dep_dir
    resolved_depth_mode: Optional[str] = "pearson_disp" if (is_neural_pose and dep_dir is not None) else ("metric" if dep_dir is not None else None)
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

    resolved_masks_dir: Optional[str] = args.masks
    if args.masks is None and args.auto_mask != "off":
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
        dm = args.depth_mode or (resolved_depth_mode if resolved_depth_mode == "pearson_disp" else None)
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
