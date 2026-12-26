#!/usr/bin/env python3
"""Neural pose & dense point-cloud initialization on Apple Silicon (MPS) via Depth Anything 3 or VGGT.

Exports a standard COLMAP sparse reconstruction (cameras.txt, images.txt, binary points3D.ply)
plus pearson_disp disparity .npy maps with canonical .da3_cache_manifest.json so InstantGS
(CLI and InstantGSStudio.app) can launch live Metal 4.1 training directly from unposed photos.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np


DEFAULT_DA3_POSE_MODEL = "depth-anything/DA3-LARGE"
DEFAULT_VGGT_MODEL = "facebook/VGGT-1B"


@dataclass(frozen=True)
class PreprocessTransform:
    """Tracks exact resize + padding mapping between an original image and network prediction grid."""
    orig_w: int
    orig_h: int
    scaled_w: int
    scaled_h: int
    pad_left: int
    pad_top: int


def preprocess_images_for_vggt(
    image_paths: list[Path],
    target_size: int = 518,
    patch_size: int = 14,
) -> tuple[np.ndarray, list[PreprocessTransform]]:
    """Letterbox-resizes images without cropping and symmetrically pads to a common ViT grid.

    Returns (batch_nchw_f32 [1, N, 3, H_pad, W_pad] in [0, 1], per-view PreprocessTransform list).
    """
    from PIL import Image

    if not image_paths:
        raise ValueError("image_paths must be non-empty")

    resized_imgs: list[np.ndarray] = []
    meta: list[tuple[int, int, int, int]] = []
    max_w = 0
    max_h = 0

    for p in image_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            scale = float(target_size) / float(max(orig_w, orig_h))
            new_w = max(patch_size, int(round(orig_w * scale / patch_size)) * patch_size)
            new_h = max(patch_size, int(round(orig_h * scale / patch_size)) * patch_size)
            arr = np.asarray(rgb.resize((new_w, new_h), resample=Image.BICUBIC), dtype=np.float32) / 255.0
            resized_imgs.append(arr)
            meta.append((orig_w, orig_h, new_w, new_h))
            max_w = max(max_w, new_w)
            max_h = max(max_h, new_h)

    batch = np.ones((1, len(image_paths), 3, max_h, max_w), dtype=np.float32)
    transforms: list[PreprocessTransform] = []
    for i, (arr, (orig_w, orig_h, new_w, new_h)) in enumerate(zip(resized_imgs, meta)):
        pad_left = (max_w - new_w) // 2
        pad_top = (max_h - new_h) // 2
        batch[0, i, :, pad_top : pad_top + new_h, pad_left : pad_left + new_w] = arr.transpose(2, 0, 1)
        transforms.append(PreprocessTransform(
            orig_w=orig_w, orig_h=orig_h,
            scaled_w=new_w, scaled_h=new_h,
            pad_left=pad_left, pad_top=pad_top,
        ))
    return batch, transforms


def _project_so3(R: np.ndarray) -> np.ndarray:
    """Projects a 3x3 matrix onto SO(3) via SVD."""
    R64 = np.asarray(R, dtype=np.float64).reshape(3, 3)
    U, _, Vt = np.linalg.svd(R64)
    R_orth = U @ Vt
    if np.linalg.det(R_orth) < 0.0:
        U[:, -1] *= -1.0
        R_orth = U @ Vt
    return R_orth


def rotmat_to_colmap_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Converts a 3x3 world-to-camera rotation matrix to COLMAP (qw, qx, qy, qz) unit quaternion."""
    M = _project_so3(R)
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (M[2, 1] - M[1, 2]) / s
        qy = (M[0, 2] - M[2, 0]) / s
        qz = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        qw = (M[2, 1] - M[1, 2]) / s
        qx = 0.25 * s
        qy = (M[0, 1] + M[1, 0]) / s
        qz = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        qw = (M[0, 2] - M[2, 0]) / s
        qx = (M[0, 1] + M[1, 0]) / s
        qy = 0.25 * s
        qz = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        qw = (M[1, 0] - M[0, 1]) / s
        qx = (M[0, 2] + M[2, 0]) / s
        qy = (M[1, 2] + M[2, 1]) / s
        qz = 0.25 * s

    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-12:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return float(qw), float(qx), float(qy), float(qz)


def colmap_quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Inverse of rotmat_to_colmap_quat (matching COLMAP / colmap_loader.mm)."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-12:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
        [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
        [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def write_binary_ply(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    """Writes a binary little-endian PLY (x, y, z float32; red, green, blue uint8)."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"PLY xyz/rgb count mismatch: {pts.shape[0]} vs {cols.shape[0]}")
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    rec_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    recs = np.empty(n, dtype=rec_dtype)
    if n > 0:
        recs["x"] = pts[:, 0]
        recs["y"] = pts[:, 1]
        recs["z"] = pts[:, 2]
        recs["red"] = cols[:, 0]
        recs["green"] = cols[:, 1]
        recs["blue"] = cols[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        if n > 0:
            f.write(recs.tobytes())


def _depth_to_disparity(depth_f32: np.ndarray) -> np.ndarray:
    arr = np.asarray(depth_f32, dtype=np.float32)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    pos = arr[arr > 0.0]
    if pos.size == 0:
        return np.ones_like(arr, dtype=np.float32)
    floor = max(1.0e-4, float(np.percentile(pos, 1)) * 0.1)
    disp = np.where(arr > 0.0, 1.0 / np.maximum(arr, floor), 0.0).astype(np.float32)
    return np.ascontiguousarray(disp)


def _resize_depth_f32(depth: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    from PIL import Image

    arr = np.asarray(depth, dtype=np.float32)
    if arr.shape == (out_h, out_w):
        return np.ascontiguousarray(arr)
    im = Image.fromarray(arr, mode="F").resize((out_w, out_h), resample=Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(im, dtype=np.float32))


def _file_sig(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": h.hexdigest()}


def export_neural_colmap_dataset(
    work_dir: Path,
    out_dir: Path,
    image_paths: list[Path],
    extrinsics_w2c: np.ndarray,
    intrinsics: np.ndarray,
    depths: np.ndarray,
    conf: Optional[np.ndarray] = None,
    world_points: Optional[np.ndarray] = None,
    max_points: int = 120000,
    conf_percentile: float = 25.0,
    backend_tag: str = "neural",
    model_id: str = "",
    transforms: Optional[list[PreprocessTransform]] = None,
    mask_paths: Optional[list[Optional[Path]]] = None,
    invert_masks: bool = False,
) -> tuple[Path, int]:
    """Writes COLMAP sparse/0/{cameras.txt,images.txt,points3D.ply} and disparity maps.

    Args:
        work_dir: Dataset directory containing work_dir/images/<name>.
        out_dir: Output root where _neural_depths/ will be written.
        image_paths: Ordered list of image paths under work_dir/images.
        extrinsics_w2c: OpenCV world-to-camera matrices of shape (N, 3, 4) or (N, 4, 4).
        intrinsics: Camera intrinsic matrices of shape (N, 3, 3) at prediction resolution (H_p, W_p).
        depths: Depth maps of shape (N, H_p, W_p) or (N, H_p, W_p, 1), positive depth along +Z.
        conf: Optional per-pixel confidence maps (N, H_p, W_p).
        world_points: Optional directly predicted world points (N, H_p, W_p, 3).
        max_points: Cap on exported dense points in points3D.ply.
        conf_percentile: Drop points below this confidence percentile per view (0..95).

    Returns:
        (depths_dir, registered_view_count)
    """
    from PIL import Image

    n = len(image_paths)
    if n < 2:
        raise ValueError(f"Need at least 2 images for neural pose export, got {n}")

    ext = np.asarray(extrinsics_w2c, dtype=np.float64)
    if ext.ndim == 4 and ext.shape[0] == 1:
        ext = ext[0]
    if ext.shape[0] != n or ext.shape[1] not in (3, 4) or ext.shape[2] != 4:
        raise ValueError(f"Unexpected extrinsics shape {ext.shape} for {n} images")
    ext = ext[:, :3, :4]

    intr = np.asarray(intrinsics, dtype=np.float64)
    if intr.ndim == 4 and intr.shape[0] == 1:
        intr = intr[0]
    if intr.shape != (n, 3, 3):
        raise ValueError(f"Unexpected intrinsics shape {intr.shape} for {n} images")

    dep = np.asarray(depths, dtype=np.float32)
    if dep.ndim == 5 and dep.shape[0] == 1:
        dep = dep[0]
    if dep.ndim == 4 and dep.shape[-1] == 1:
        dep = dep[..., 0]
    if dep.ndim == 4 and dep.shape[0] == 1:
        dep = dep[0]
    if dep.ndim != 3 or dep.shape[0] != n:
        raise ValueError(f"Unexpected depth shape {dep.shape} for {n} images")
    _, h_p, w_p = dep.shape

    conf_arr: Optional[np.ndarray] = None
    if conf is not None:
        c = np.asarray(conf, dtype=np.float32)
        if c.ndim == 5 and c.shape[0] == 1:
            c = c[0]
        if c.ndim == 4 and c.shape[-1] == 1:
            c = c[..., 0]
        if c.ndim == 4 and c.shape[0] == 1:
            c = c[0]
        if c.shape == (n, h_p, w_p):
            conf_arr = c

    wp_arr: Optional[np.ndarray] = None
    if world_points is not None:
        wpts = np.asarray(world_points, dtype=np.float32)
        if wpts.ndim == 5 and wpts.shape[0] == 1:
            wpts = wpts[0]
        if wpts.shape == (n, h_p, w_p, 3):
            wp_arr = wpts

    sparse_dir = work_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale COLMAP binary/text model files so colmap_loader.mm never prefers old .bin over neural .txt.
    for stale_name in ("cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "points3D.txt", "points3D.ply"):
        (sparse_dir / stale_name).unlink(missing_ok=True)
    dep_dir = out_dir / "_neural_depths"
    dep_dir.mkdir(parents=True, exist_ok=True)

    cam_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {n}",
    ]
    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {n}",
    ]

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    frames_manifest: dict[str, object] = {}
    depth_map_manifest: dict[str, str] = {}

    if transforms is not None and len(transforms) != n:
        raise ValueError(f"Expected {n} preprocess transforms, got {len(transforms)}")

    pct = float(np.clip(conf_percentile, 0.0, 95.0))
    per_view_budget = max(512, int(max_points * 2 // max(1, n)))

    rng = np.random.default_rng(0)
    img_root = work_dir / "images"

    for i, img_path in enumerate(image_paths):
        tf = transforms[i] if transforms is not None else None
        pad_left = tf.pad_left if tf is not None else 0
        pad_top = tf.pad_top if tf is not None else 0
        active_w = tf.scaled_w if tf is not None else w_p
        active_h = tf.scaled_h if tf is not None else h_p
        if pad_left < 0 or pad_top < 0 or pad_left + active_w > w_p or pad_top + active_h > h_p:
            raise ValueError(
                f"Transform bounds ({pad_left}, {pad_top}, {active_w}, {active_h}) exceed prediction grid ({w_p}, {h_p})"
            )

        with Image.open(img_path) as im:
            rgb_orig = im.convert("RGB")
            orig_w, orig_h = rgb_orig.size
            rgb_active = np.asarray(
                rgb_orig.resize((active_w, active_h), resample=Image.BILINEAR),
                dtype=np.uint8,
            )

        K = intr[i]
        fx_p = max(1.0e-6, float(K[0, 0]))
        fy_p = max(1.0e-6, float(K[1, 1]))
        cx_active = float(K[0, 2]) - float(pad_left)
        cy_active = float(K[1, 2]) - float(pad_top)

        sx = float(orig_w) / float(active_w)
        sy = float(orig_h) / float(active_h)
        fx_orig = max(1.0, fx_p * sx)
        fy_orig = max(1.0, fy_p * sy)
        cx_orig = cx_active * sx
        cy_orig = cy_active * sy

        R_w2c = _project_so3(ext[i, :3, :3])
        t_w2c = ext[i, :3, 3].astype(np.float64)
        qw, qx, qy, qz = rotmat_to_colmap_quat(R_w2c)

        cam_id = i + 1
        img_id = i + 1
        try:
            rel_name = img_path.relative_to(img_root).as_posix()
        except ValueError:
            rel_name = img_path.name

        cam_lines.append(
            f"{cam_id} PINHOLE {orig_w} {orig_h} {fx_orig:.8f} {fy_orig:.8f} {cx_orig:.8f} {cy_orig:.8f}"
        )
        img_lines.append(
            f"{img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} "
            f"{t_w2c[0]:.10f} {t_w2c[1]:.10f} {t_w2c[2]:.10f} {cam_id} {rel_name}"
        )
        img_lines.append("")

        # Slice unpadded active region so padded borders never stretch into original-res depth/points.
        d_active = dep[i, pad_top : pad_top + active_h, pad_left : pad_left + active_w]
        d_full = _resize_depth_f32(d_active, orig_w, orig_h)
        rel_stem = Path(rel_name).with_suffix("").as_posix()
        dep_dst = dep_dir / f"{rel_stem}.npy"
        dep_dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dep_dst, _depth_to_disparity(d_full))
        frames_manifest[rel_stem] = _file_sig(img_path)
        depth_map_manifest[str(img_path.resolve())] = f"{rel_stem}.npy"

        # Unproject / collect valid 3D points from active (unpadded) pixels
        valid = np.isfinite(d_active) & (d_active > 1.0e-4)
        if mask_paths is not None and i < len(mask_paths) and mask_paths[i] is not None:
            mp = mask_paths[i]
            if mp is not None and mp.is_file():
                with Image.open(mp) as mim:
                    m_gray = mim.convert("L").resize((active_w, active_h), resample=Image.NEAREST)
                    m_arr = np.asarray(m_gray, dtype=np.uint8)
                if invert_masks:
                    m_arr = (255 - m_arr).astype(np.uint8)
                valid = valid & (m_arr > 127)
        if conf_arr is not None:
            cv = conf_arr[i, pad_top : pad_top + active_h, pad_left : pad_left + active_w]
            valid = valid & np.isfinite(cv)
            if pct > 0.0 and np.any(valid):
                thr = float(np.percentile(cv[valid], pct))
                valid = valid & (cv >= thr)

        if wp_arr is not None:
            pts_grid = wp_arr[i, pad_top : pad_top + active_h, pad_left : pad_left + active_w].astype(np.float64)
            valid = valid & np.all(np.isfinite(pts_grid), axis=-1)
            pts_view = pts_grid[valid]
            cols_view = rgb_active[valid]
        else:
            u_grid, v_grid = np.meshgrid(
                np.arange(active_w, dtype=np.float64) + 0.5,
                np.arange(active_h, dtype=np.float64) + 0.5,
            )
            z = d_active[valid].astype(np.float64)
            x_c = (u_grid[valid] - cx_active) / fx_p * z
            y_c = (v_grid[valid] - cy_active) / fy_p * z
            p_cam = np.stack([x_c, y_c, z], axis=-1)
            # p_cam = R_w2c @ p_world + t_w2c  =>  p_world = (p_cam - t_w2c) @ R_w2c
            pts_view = (p_cam - t_w2c[None, :]) @ R_w2c
            cols_view = rgb_active[valid]

        if pts_view.shape[0] > per_view_budget:
            idx = rng.choice(pts_view.shape[0], size=per_view_budget, replace=False)
            pts_view = pts_view[idx]
            cols_view = cols_view[idx]

        if pts_view.shape[0] > 0:
            all_xyz.append(pts_view.astype(np.float32))
            all_rgb.append(cols_view)

    (sparse_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n")

    if all_xyz:
        xyz_cat = np.concatenate(all_xyz, axis=0)
        rgb_cat = np.concatenate(all_rgb, axis=0)
        if max_points > 0 and xyz_cat.shape[0] > max_points:
            idx = rng.choice(xyz_cat.shape[0], size=int(max_points), replace=False)
            xyz_cat = xyz_cat[idx]
            rgb_cat = rgb_cat[idx]
    else:
        # Fallback: place 1024 points around camera centers so COLMAP loader always succeeds.
        centers = np.array([-(ext[i, :3, :3].T @ ext[i, :3, 3]) for i in range(n)], dtype=np.float32)
        c_mean = centers.mean(axis=0)
        radius = max(0.5, float(np.linalg.norm(centers - c_mean, axis=-1).mean()))
        xyz_cat = (c_mean + rng.normal(0.0, radius * 0.25, size=(1024, 3))).astype(np.float32)
        rgb_cat = np.full((1024, 3), 128, dtype=np.uint8)

    write_binary_ply(sparse_dir / "points3D.ply", xyz_cat, rgb_cat)

    manifest = {
        "version": 1,
        "config": {"backend": backend_tag, "model_id": model_id, "coreml": None},
        "frames": frames_manifest,
        "depth_map": depth_map_manifest,
    }
    tmp_m = dep_dir / ".da3_cache_manifest.tmp"
    tmp_m.write_text(json.dumps(manifest, sort_keys=True))
    os.replace(tmp_m, dep_dir / ".da3_cache_manifest.json")

    print(
        f"[neural_pose] Exported COLMAP ({n} views, {xyz_cat.shape[0]} dense pts) -> {sparse_dir} "
        f"+ disparity maps -> {dep_dir}"
    )
    return dep_dir, n


def run_da3_pose_mps(
    image_paths: list[Path],
    model_id: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Runs Depth Anything 3 multi-view pose + depth estimation on Apple Silicon MPS."""
    import torch
    try:
        from depth_anything_3.api import DepthAnything3  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Depth Anything 3 is not installed. Install it via:\n"
            "  pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3"
        ) from exc

    resolved_model = model_id or DEFAULT_DA3_POSE_MODEL
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[neural_pose] Loading DA3-Pose ({resolved_model}) on {device}...")
    model = DepthAnything3.from_pretrained(resolved_model).to(device=device)
    model.eval()

    paths_str = [str(p) for p in image_paths]
    with torch.no_grad():
        pred = model.inference(image=paths_str)

    if getattr(pred, "extrinsics", None) is None or getattr(pred, "intrinsics", None) is None:
        raise RuntimeError(
            f"Model '{resolved_model}' did not output camera extrinsics/intrinsics. "
            f"Use a pose-capable DA3 checkpoint such as '{DEFAULT_DA3_POSE_MODEL}' or 'depth-anything/DA3NESTED-GIANT-LARGE'."
        )

    extr = np.asarray(pred.extrinsics, dtype=np.float64)
    intr = np.asarray(pred.intrinsics, dtype=np.float64)
    depth = np.asarray(pred.depth, dtype=np.float32)
    conf = np.asarray(pred.conf, dtype=np.float32) if getattr(pred, "conf", None) is not None else None
    return extr, intr, depth, conf, None


def run_vggt_mps(
    image_paths: list[Path],
    model_id: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], list[PreprocessTransform]]:
    """Runs Meta VGGT-1B feed-forward camera + depth + world-point prediction on Apple Silicon MPS.

    Uses letterbox-only preprocessing (zero cropping) and returns exact per-view transforms so
    original-resolution intrinsics, depths, and point colors are recovered without distortion.
    """
    import torch
    try:
        from vggt.models.vggt import VGGT  # type: ignore
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "VGGT is not installed. Install it via:\n"
            "  pip install git+https://github.com/facebookresearch/vggt.git"
        ) from exc

    resolved_model = model_id or DEFAULT_VGGT_MODEL
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[neural_pose] Loading VGGT ({resolved_model}) on {device}...")
    model = VGGT.from_pretrained(resolved_model).to(device=device)
    model.eval()

    batch_np, transforms = preprocess_images_for_vggt(image_paths, target_size=518, patch_size=14)
    images_batch = torch.from_numpy(batch_np).to(device)

    with torch.no_grad():
        try:
            if device.type == "mps":
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    preds = model(images_batch)
            else:
                preds = model(images_batch)
        except RuntimeError:
            # Some ops on older MPS builds prefer float32.
            preds = model(images_batch.float())

    pose_enc = preds["pose_enc"]
    extr_t, intr_t = pose_encoding_to_extri_intri(pose_enc, images_batch.shape[-2:])
    extr = extr_t.detach().float().cpu().numpy()
    intr = intr_t.detach().float().cpu().numpy()
    depth = preds["depth"].detach().float().cpu().numpy()
    conf = preds["depth_conf"].detach().float().cpu().numpy() if "depth_conf" in preds else None
    world_pts = preds["world_points"].detach().float().cpu().numpy() if "world_points" in preds else None
    return extr, intr, depth, conf, world_pts, transforms


def _list_work_images(work_dir: Path) -> list[Path]:
    img_dir = work_dir / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Expected images directory at {img_dir}")
    exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    imgs = [p for p in sorted(img_dir.iterdir(), key=lambda x: x.name) if p.is_file() and p.suffix.lower() in exts]
    if len(imgs) < 2:
        raise RuntimeError(f"Need at least 2 staged images in {img_dir}, found {len(imgs)}")
    return imgs


def run_neural_pose_pipeline(
    work_dir: Path,
    out_dir: Path,
    backend: str = "da3",
    model_id: Optional[str] = None,
    max_points: int = 120000,
    conf_percentile: float = 25.0,
    predictor_fn: Optional[Callable[[list[Path]], tuple]] = None,
    inference_images_dir: Optional[Path] = None,
    mask_paths: Optional[list[Optional[Path]]] = None,
    invert_masks: bool = False,
) -> tuple[Path, int]:
    """Runs neural pose + dense point initialization on work_dir/images and writes COLMAP sparse/0."""
    imgs = _list_work_images(work_dir)
    infer_imgs = imgs
    if inference_images_dir is not None and inference_images_dir.is_dir():
        mapped_imgs: list[Path] = []
        for p in imgs:
            cand = inference_images_dir / p.name
            if not cand.is_file():
                raise FileNotFoundError(f"Missing masked inference image for {p.name} in {inference_images_dir}")
            mapped_imgs.append(cand)
        infer_imgs = mapped_imgs
    transforms: Optional[list[PreprocessTransform]] = None
    if predictor_fn is not None:
        pred_out = predictor_fn(infer_imgs)
        if len(pred_out) == 6:
            extr, intr, depth, conf, world_pts, transforms = pred_out
        else:
            extr, intr, depth, conf, world_pts = pred_out
        used_model = model_id or "custom"
    elif backend == "da3":
        extr, intr, depth, conf, world_pts = run_da3_pose_mps(infer_imgs, model_id=model_id)
        used_model = model_id or DEFAULT_DA3_POSE_MODEL
    elif backend == "vggt":
        extr, intr, depth, conf, world_pts, transforms = run_vggt_mps(infer_imgs, model_id=model_id)
        used_model = model_id or DEFAULT_VGGT_MODEL
    else:
        raise ValueError(f"Unknown neural pose backend: {backend}")

    return export_neural_colmap_dataset(
        work_dir=work_dir,
        out_dir=out_dir,
        image_paths=imgs,
        extrinsics_w2c=extr,
        intrinsics=intr,
        depths=depth,
        conf=conf,
        world_points=world_pts,
        max_points=max_points,
        conf_percentile=conf_percentile,
        backend_tag=f"neural_{backend}",
        model_id=used_model,
        transforms=transforms,
        mask_paths=mask_paths,
        invert_masks=invert_masks,
    )


def try_auto_neural_pose_pipeline(
    work_dir: Path,
    out_dir: Path,
    model_id: Optional[str] = None,
    max_points: int = 120000,
    conf_percentile: float = 25.0,
    inference_images_dir: Optional[Path] = None,
    mask_paths: Optional[list[Optional[Path]]] = None,
    invert_masks: bool = False,
) -> Optional[tuple[Path, int, str]]:
    """Attempts DA3-Pose then VGGT automatically when COLMAP is unavailable or fails."""
    for backend, mod_name in (("da3", "depth_anything_3"), ("vggt", "vggt")):
        try:
            __import__(mod_name)
        except ImportError:
            continue
        dep_dir, reg = run_neural_pose_pipeline(
            work_dir, out_dir,
            backend=backend,
            model_id=model_id,
            max_points=max_points,
            conf_percentile=conf_percentile,
            inference_images_dir=inference_images_dir,
            mask_paths=mask_paths,
            invert_masks=invert_masks,
        )
        return dep_dir, reg, backend.upper()
    return None


def compute_camera_proximity_pairs(
    extrinsics_w2c: np.ndarray,
    top_k: int = 20,
    min_pair_count: int = 1,
) -> list[tuple[int, int]]:
    """Select closest-camera pairs from rough camera extrinsics (N, 3, 4) w2c.

    Ranks neighbors by normalized camera-center distance + viewing-direction angle
    (matching VGGT-mu's reconstruction pairing rather than raw confidence logits).
    """
    n = extrinsics_w2c.shape[0]
    if n < 2:
        return []
    R = extrinsics_w2c[:, :, :3].astype(np.float64)
    t = extrinsics_w2c[:, :, 3].astype(np.float64)
    # Camera centers: C = -R^T t, forward axes: z = R^T [0, 0, 1] (3rd row of R)
    centers = -np.einsum("nji,nj->ni", R, t)
    forwards = R[:, 2, :]
    forwards = forwards / np.maximum(np.linalg.norm(forwards, axis=1, keepdims=True), 1e-8)

    dmat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    d_scale = max(float(np.median(dmat[dmat > 1e-6])) if np.any(dmat > 1e-6) else 1.0, 1e-6)
    ang = np.arccos(np.clip(forwards @ forwards.T, -1.0, 1.0))  # [0, pi]
    # Combined proximity cost: smaller is closer & better overlapping
    cost = (dmat / d_scale) + 1.5 * ang
    np.fill_diagonal(cost, np.inf)

    k = max(1, min(n - 1, int(top_k)))
    pair_set: set[tuple[int, int]] = set()
    for i in range(n):
        nn_idx = np.argsort(cost[i])[:k]
        for j in nn_idx:
            a, b = (int(i), int(j)) if i < j else (int(j), int(i))
            pair_set.add((a, b))
    pairs = sorted(pair_set)
    if len(pairs) < min_pair_count and n >= 2:
        return [(0, 1)]
    return pairs


def export_vggtmu_rough_cameras(
    image_paths: list[Path],
    out_json: Path,
    pairs_out: Optional[Path] = None,
    weights: Optional[str] = None,
    top_k: int = 20,
    resolution: int = 256,
) -> dict:
    """Run VGGT-mu on Apple Silicon MPS/CPU and emit rough poses JSON + proximity pairs."""
    import json
    import torch
    try:
        from vggtmu import VGGTMu, load_images  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "vggtmu is not installed. Install it via:\n"
            "  pip install git+https://github.com/davnords/VGGT-Mu.git"
        ) from exc

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[neural_pose] Loading VGGT-mu on {device}...")
    model = VGGTMu.from_pretrained(weights).to(device)
    model.eval()

    imgs = load_images(image_paths, resolution).to(device)
    with torch.no_grad():
        out = model.predict(imgs)
    extr = out["extrinsics"][0].detach().float().cpu().numpy()  # (N, 3, 4) w2c
    intr = out["intrinsics"][0].detach().float().cpu().numpy()  # (N, 3, 3) at res
    th, tw = int(imgs.shape[-2]), int(imgs.shape[-1])
    pairs = compute_camera_proximity_pairs(extr, top_k=top_k)

    cameras = []
    from PIL import Image
    for i, p in enumerate(image_paths):
        with Image.open(p) as im:
            ow, oh = im.size
        fx = float(intr[i, 0, 0]) * (ow / float(tw))
        fy = float(intr[i, 1, 1]) * (oh / float(th))
        cx = float(ow) * 0.5
        cy = float(oh) * 0.5
        R = extr[i, :, :3]
        t = extr[i, :, 3]
        # Convert to OpenCV column-major 4x4 c2w
        c = -(R.T @ t)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = c
        c2w_colmajor = [float(x) for x in c2w.T.reshape(-1)]
        cameras.append({
            "name": p.name,
            "index": i,
            "c2w_colmajor": c2w_colmajor,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        })

    payload = {
        "backend": "vggtmu",
        "scale": float(out["scale"][0].detach().cpu().item()),
        "top_k": int(top_k),
        "cameras": cameras,
        "pairs": [[a, b] for a, b in pairs],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    if pairs_out is not None:
        pairs_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{image_paths[a].name} {image_paths[b].name}" for a, b in pairs]
        pairs_out.write_text("\n".join(lines) + "\n")
    print(f"[neural_pose] Wrote VGGT-mu rough poses ({len(cameras)} cams, {len(pairs)} pairs) -> {out_json}")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work_dir", type=Path, help="Dataset directory containing images/")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output directory for depth maps (or rough poses JSON path when --backend vggtmu)")
    ap.add_argument("--backend", choices=("da3", "vggt", "vggtmu"), default="da3")
    ap.add_argument("--model", default=None, help="Optional Hugging Face model ID or local weights path override")
    ap.add_argument("--max-points", type=int, default=120000)
    ap.add_argument("--conf-percentile", type=float, default=25.0)
    ap.add_argument("--top-k", type=int, default=20, help="Nearest-camera pairs per view for vggtmu")
    ap.add_argument("--pairs-out", type=Path, default=None, help="Optional text pairs output path for vggtmu")
    ap.add_argument("--images-dir", type=Path, default=None, help="Optional images directory override (e.g. masked turntable frames) for vggtmu")
    args = ap.parse_args()

    if args.backend == "vggtmu":
        img_root = args.images_dir.resolve() if args.images_dir else (args.work_dir.resolve() / "images")
        exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
        imgs = [p for p in sorted(img_root.iterdir(), key=lambda x: x.name) if p.is_file() and p.suffix.lower() in exts]
        if len(imgs) < 2:
            raise RuntimeError(f"Need at least 2 images in {img_root}, found {len(imgs)}")
        export_vggtmu_rough_cameras(
            imgs,
            args.out.resolve(),
            pairs_out=args.pairs_out.resolve() if args.pairs_out else None,
            weights=args.model,
            top_k=args.top_k,
        )
        return 0

    run_neural_pose_pipeline(
        args.work_dir.resolve(),
        args.out.resolve(),
        backend=args.backend,
        model_id=args.model,
        max_points=args.max_points,
        conf_percentile=args.conf_percentile,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
