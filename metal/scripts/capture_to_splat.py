#!/usr/bin/env python3
"""One-command Apple capture (Polycam / ARKit / Record3D / Object Capture / COLMAP) to 3DGS + USDZ pipeline."""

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


def detect_capture(src: Path, out_dir: Path) -> tuple[Path, str, Optional[Path], int]:
    """Returns (dataset_dir, capture_kind, depths_dir, image_count)."""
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
    ap.add_argument("input", type=Path, help="Capture folder (Polycam, ARKit, Record3D, Nerfstudio, or COLMAP)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output directory for model + exports")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("-r", "--resolution", type=int, default=-1)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--2dgs", dest="use_2dgs", action="store_true", help="Enable 2DGS planar disks + normal loss")
    ap.add_argument("--lambda-normal", type=float, default=None)
    ap.add_argument("--no-bilagrid", action="store_true", help="Disable per-view bilateral grid")
    ap.add_argument("--no-depths", action="store_true", help="Disable depth supervision even if present")
    ap.add_argument("--low-vram", action="store_true", help="Force bounded LRU image cache")
    ap.add_argument("--mesh-res", type=int, default=256, help="TSDF grid max resolution for USDZ export")
    ap.add_argument("--mesh-views", type=int, default=64, help="Views integrated into TSDF")
    ap.add_argument("--no-sog", action="store_true", help="Skip PlayCanvas SOG v3 export")
    ap.add_argument("--no-usdz", action="store_true", help="Skip TSDF USDZ mesh export")
    ap.add_argument("--train-bin", default=None, help="Explicit path to instantgs-train binary")
    args = ap.parse_args()

    src = args.input.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_bin = find_train_binary(args.train_bin)
    dataset_dir, kind, dep_dir, n_imgs = detect_capture(src, out_dir)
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
    if args.low_vram or n_imgs > 180:
        cmd.append("--low_vram")
    if not args.no_usdz:
        cmd.extend([
            "--export_usdz", str(usdz_out),
            "--mesh_res", str(args.mesh_res),
            "--mesh_views", str(args.mesh_views),
        ])

    print("[capture_to_splat] Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    print(f"[capture_to_splat] Done! Outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
