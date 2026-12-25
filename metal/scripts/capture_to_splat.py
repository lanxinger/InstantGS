#!/usr/bin/env python3
"""One-command Apple capture (Video / Polycam / ARKit / Record3D / Object Capture / COLMAP) to 3DGS + USDZ pipeline."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".mkv", ".avi"}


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


def run_colmap_sfm(work_dir: Path, n_frames: int) -> Path:
    """Runs COLMAP feature extraction, matching, and sparse mapping on work_dir/images."""
    colmap = shutil.which("colmap")
    img_dir = work_dir / "images"
    if not colmap:
        raise RuntimeError(
            f"Extracted sharp frames are saved in {img_dir}; "
            "install COLMAP via 'brew install colmap' to run SfM automatically."
        )
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    subprocess.check_call([
        colmap, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(img_dir),
        "--ImageReader.single_camera", "1",
    ])
    matcher = "exhaustive_matcher" if n_frames <= 120 else "sequential_matcher"
    subprocess.check_call([colmap, matcher, "--database_path", str(db_path)])
    subprocess.check_call([
        colmap, "mapper",
        "--database_path", str(db_path),
        "--image_path", str(img_dir),
        "--output_path", str(sparse_dir),
    ])
    return work_dir


def detect_capture(src: Path, out_dir: Path, video_fps: float = 2.0, max_frames: int = 150) -> tuple[Path, str, Optional[Path], int]:
    """Returns (dataset_dir, capture_kind, depths_dir, image_count)."""
    if src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS:
        work_dir = extract_sharp_video_frames(src, out_dir, fps=video_fps, max_frames=max_frames)
        n_imgs = sum(1 for p in (work_dir / "images").glob("*.jpg"))
        run_colmap_sfm(work_dir, n_imgs)
        return work_dir, "Video+COLMAP", None, n_imgs

    if (src / "metadata").is_file() and (src / "rgbd").is_dir():
        conv = convert_record3d(src, out_dir)
        tf = json.loads((conv / "transforms.json").read_text())
        dep = conv / "depths" if any((conv / "depths").glob("*.png")) else None
        return conv, "Record3D", dep, len(tf.get("frames", []))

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

    raise RuntimeError(
        f"Unrecognized capture layout at {src} (expected transforms.json, sparse/, or Record3D metadata+rgbd/)"
    )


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
    ap.add_argument("--low-vram", action="store_true", help="Force bounded LRU image cache")
    ap.add_argument("--mcmc", action="store_true", help="Enable 3DGS-MCMC relocation densification")
    ap.add_argument("--decimate", type=int, default=0, help="Mass-preserving splat decimation target count for exports")
    ap.add_argument("--mesh-res", type=int, default=256, help="TSDF grid max resolution for USDZ export")
    ap.add_argument("--mesh-views", type=int, default=64, help="Views integrated into TSDF")
    ap.add_argument("--mesh-faces", type=int, default=0, help="QEM mesh decimation target face count")
    ap.add_argument("--mesh-texture", action="store_true", help="Bake UV atlas JPEG texture onto USDZ/GLB mesh")
    ap.add_argument("--mesh-atlas-res", type=int, default=2048, help="Mesh UV atlas resolution")
    ap.add_argument("--video-fps", type=float, default=2.0, help="Candidate frame rate when input is a video file")
    ap.add_argument("--max-frames", type=int, default=150, help="Max sharp frames kept when input is a video file")
    ap.add_argument("--no-sog", action="store_true", help="Skip PlayCanvas SOG v3 export")
    ap.add_argument("--no-usdz", action="store_true", help="Skip TSDF USDZ mesh export")
    ap.add_argument("--train-bin", default=None, help="Explicit path to instantgs-train binary")
    args = ap.parse_args()

    src = args.input.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_bin = find_train_binary(args.train_bin)
    dataset_dir, kind, dep_dir, n_imgs = detect_capture(
        src, out_dir, video_fps=args.video_fps, max_frames=args.max_frames
    )
    print(f"[capture_to_splat] Detected {kind} ({n_imgs} views) at {dataset_dir}")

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
    if args.eval:
        cmd.append("--eval")
    if not args.no_bilagrid:
        cmd.append("--bilagrid")
    if args.use_2dgs:
        cmd.append("--2dgs")
    if args.lambda_normal is not None:
        cmd.extend(["--lambda_normal", str(args.lambda_normal)])
    if not args.no_depths and (dep_dir is not None or "Depth" in kind):
        if dep_dir is not None:
            cmd.extend(["--depths", str(dep_dir)])
        else:
            cmd.extend(["--lambda_depth", "0.1"])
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
