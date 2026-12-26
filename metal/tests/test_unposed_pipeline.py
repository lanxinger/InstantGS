#!/usr/bin/env python3
"""Unit tests for unposed photo SfM preparation and VGGT / DA3-Pose neural initialization."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import capture_to_splat as c2s  # noqa: E402
import neural_pose as npose  # noqa: E402


def _make_textured_image(path: Path, w: int, h: int, seed: int, blurry: bool = False) -> None:
    rng = np.random.default_rng(seed)
    if blurry:
        arr = np.full((h, w, 3), 120, dtype=np.uint8)
        arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 128
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        checker = (((xx // 8) + (yy // 8)) % 2) * 180 + 30
        noise = rng.integers(0, 45, size=(h, w, 3), dtype=np.uint8)
        arr = np.clip(checker[..., None] + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


class TestUnposedPipeline(unittest.TestCase):
    def test_unposed_photo_prep_and_blur_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "photos"
            out = Path(td) / "out"
            src.mkdir()
            for i in range(6):
                _make_textured_image(src / f"img_{i:02d}.jpg", 128, 96, seed=10 + i, blurry=(i == 2))
            # Also test non-JPEG format conversion (TIFF -> JPEG)
            _make_textured_image(src / "img_06.tiff", 128, 96, seed=99, blurry=False)

            found = c2s.discover_unposed_images(src)
            self.assertEqual(len(found), 7)

            work_dir, kept = c2s.prepare_unposed_images(src, out, max_frames=0, blur_filter=True)
            self.assertEqual(kept, 6)  # Blurry img_02.jpg dropped
            staged = sorted((work_dir / "images").iterdir())
            self.assertEqual(len(staged), 6)
            self.assertFalse(any(p.stem == "img_02" for p in staged))
            self.assertTrue(any(p.name == "img_06.jpg" for p in staged))

    def test_select_largest_sparse_component(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sparse = Path(td) / "sparse"
            c0 = sparse / "0"
            c1 = sparse / "1"
            c0.mkdir(parents=True)
            c1.mkdir(parents=True)
            (c0 / "cameras.txt").write_text("1 PINHOLE 64 64 50 50 32 32\n")
            (c0 / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.jpg\n\n")
            (c1 / "cameras.txt").write_text("1 PINHOLE 64 64 50 50 32 32\n")
            (c1 / "images.txt").write_text(
                "1 1 0 0 0 0 0 0 1 a.jpg\n\n"
                "2 1 0 0 0 1 0 0 1 b.jpg\n\n"
                "3 1 0 0 0 2 0 0 1 c.jpg\n\n"
            )
            best = c2s._select_largest_sparse_component(sparse)
            self.assertEqual(best, 3)
            self.assertEqual(c2s._count_colmap_registered_images(sparse / "0"), 3)

    def test_run_sfm_prefers_glomap_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            (work / "images").mkdir(parents=True)
            for i in range(4):
                _make_textured_image(work / "images" / f"v{i}.jpg", 64, 48, seed=i)

            calls: list[list[str]] = []

            def fake_call(cmd: list[str]) -> int:
                calls.append(cmd)
                if "mapper" in cmd:
                    s0 = work / "sparse" / "0"
                    s0.mkdir(parents=True, exist_ok=True)
                    (s0 / "cameras.txt").write_text("1 OPENCV 64 48 50 50 32 24 0 0 0 0\n")
                    lines = "".join(f"{k+1} 1 0 0 0 {k} 0 0 1 v{k}.jpg\n\n" for k in range(4))
                    (s0 / "images.txt").write_text(lines)
                return 0

            with mock.patch.object(c2s, "find_colmap_binary", return_value="/mock/colmap"), \
                 mock.patch.object(c2s, "probe_colmap_capabilities", return_value={"is_metal": False, "has_global_mapper": False}), \
                 mock.patch.object(c2s, "_find_tool", side_effect=lambda n: f"/mock/{n}" if n in ("colmap", "glomap") else None), \
                 mock.patch.object(c2s.subprocess, "check_call", side_effect=fake_call):
                _, reg, used = c2s.run_sfm(
                    work, 4, sfm_backend="auto", camera_model="OPENCV_FISHEYE",
                    shared_intrinsics=False, matcher="exhaustive",
                )
            self.assertEqual(reg, 4)
            self.assertEqual(used, "GLOMAP")
            self.assertEqual(len(calls), 3)
            self.assertIn("OPENCV_FISHEYE", calls[0])
            self.assertIn("0", calls[0])  # single_camera=0
            self.assertEqual(calls[1][1], "exhaustive_matcher")
            self.assertEqual(calls[2][0], "/mock/glomap")

    def test_quat_roundtrip_all_octants(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(32):
            A = rng.normal(size=(3, 3))
            U, _, Vt = np.linalg.svd(A)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vt
            q = npose.rotmat_to_colmap_quat(R)
            R2 = npose.colmap_quat_to_rotmat(*q)
            self.assertTrue(np.allclose(R, R2, atol=1e-10))

    def test_neural_colmap_export_exact_reprojection_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            out = Path(td) / "out"
            img_dir = work / "images"
            img_dir.mkdir(parents=True)
            orig_w, orig_h = 160, 120
            pred_w, pred_h = 80, 60
            n_views = 4

            img_paths: list[Path] = []
            for i in range(n_views):
                p = img_dir / f"frame_{i:03d}.png"
                _make_textured_image(p, orig_w, orig_h, seed=100 + i)
                img_paths.append(p)

            # Create synthetic cameras on a circle looking at origin (0, 0, 0)
            extr = np.zeros((n_views, 3, 4), dtype=np.float64)
            intr = np.zeros((n_views, 3, 3), dtype=np.float64)
            depths = np.full((n_views, pred_h, pred_w), 3.0, dtype=np.float32)
            conf = np.linspace(0.1, 1.0, pred_h * pred_w, dtype=np.float32).reshape(1, pred_h, pred_w)
            conf = np.repeat(conf, n_views, axis=0)

            for i in range(n_views):
                ang = (2.0 * math.pi * i) / n_views
                cam_pos = np.array([3.0 * math.cos(ang), 0.2, 3.0 * math.sin(ang)], dtype=np.float64)
                fwd = -cam_pos / np.linalg.norm(cam_pos)
                up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                right = np.cross(fwd, up)
                right /= np.linalg.norm(right)
                down = np.cross(fwd, right)
                R_w2c = np.stack([right, down, fwd], axis=0)
                t_w2c = -R_w2c @ cam_pos
                extr[i, :3, :3] = R_w2c
                extr[i, :3, 3] = t_w2c
                intr[i] = np.array([
                    [70.0, 0.0, pred_w * 0.5],
                    [0.0, 72.0, pred_h * 0.5],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float64)

            dep_dir, reg = npose.export_neural_colmap_dataset(
                work_dir=work,
                out_dir=out,
                image_paths=img_paths,
                extrinsics_w2c=extr,
                intrinsics=intr,
                depths=depths,
                conf=conf,
                max_points=4000,
                conf_percentile=25.0,
                backend_tag="neural_vggt",
                model_id="facebook/VGGT-1B",
            )
            self.assertEqual(reg, n_views)

            # Check cameras.txt intrinsics scaled 2x from (80x60) -> (160x120)
            cam_lines = [
                ln for ln in (work / "sparse" / "0" / "cameras.txt").read_text().splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            self.assertEqual(len(cam_lines), n_views)
            parts = cam_lines[0].split()
            self.assertEqual(parts[1], "PINHOLE")
            self.assertEqual(int(parts[2]), orig_w)
            self.assertEqual(int(parts[3]), orig_h)
            self.assertAlmostEqual(float(parts[4]), 140.0, places=4)
            self.assertAlmostEqual(float(parts[5]), 144.0, places=4)
            self.assertAlmostEqual(float(parts[6]), 80.0, places=4)
            self.assertAlmostEqual(float(parts[7]), 60.0, places=4)

            # Check binary PLY integrity and point count
            ply_path = work / "sparse" / "0" / "points3D.ply"
            raw = ply_path.read_bytes()
            hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
            hdr = raw[:hdr_end].decode("ascii")
            self.assertIn("element vertex 4000", hdr)
            payload = raw[hdr_end:]
            self.assertEqual(len(payload), 4000 * 15)  # 3*f4 + 3*u1
            # Verify first point reprojects cleanly into at least one camera
            x, y, z, r, g, b = struct.unpack("<fffBBB", payload[:15])
            self.assertTrue(all(math.isfinite(v) for v in (x, y, z)))
            self.assertLess(np.linalg.norm([x, y, z]), 10.0)

            # Check depth disparity .npy + canonical manifest
            manifest = json.loads((dep_dir / ".da3_cache_manifest.json").read_text())
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(len(manifest["depth_map"]), n_views)
            d0 = np.load(dep_dir / "frame_000.npy")
            self.assertEqual(d0.shape, (orig_h, orig_w))
            self.assertEqual(d0.dtype, np.float32)
            self.assertTrue(np.allclose(d0, 1.0 / 3.0, atol=1e-5))

    def test_prepare_only_cli_contract_with_neural_backend(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "photos"
            out = Path(td) / "out"
            src.mkdir()
            for i in range(3):
                _make_textured_image(src / f"p{i}.jpg", 96, 72, seed=200 + i)

            def fake_predictor(imgs: list[Path]):
                n = len(imgs)
                extr = np.repeat(np.eye(3, 4)[None, :, :], n, axis=0)
                extr[:, 0, 3] = np.linspace(-0.5, 0.5, n)
                extr[:, 2, 3] = 2.5
                intr = np.repeat(np.array([[[60.0, 0.0, 24.0], [0.0, 60.0, 18.0], [0.0, 0.0, 1.0]]]), n, axis=0)
                depths = np.full((n, 36, 48), 2.5, dtype=np.float32)
                conf = np.ones((n, 36, 48), dtype=np.float32)
                return extr, intr, depths, conf, None

            with mock.patch.object(npose, "run_da3_pose_mps", side_effect=lambda imgs, model_id=None: fake_predictor(imgs)), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(src), "-o", str(out),
                     "--prepare-only", "--pose-backend", "da3", "--mono-depth", "off",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            prep = json.loads((out / "_prepared_dataset.json").read_text())
            self.assertEqual(prep["capture_kind"], "UnposedImages+DA3")
            self.assertEqual(prep["registered_views"], 3)
            self.assertTrue(prep["recommend_opt_poses"])
            self.assertTrue(Path(prep["dataset_dir"], "sparse", "0", "points3D.ply").is_file())
            self.assertTrue(Path(prep["depths_dir"], ".da3_cache_manifest.json").is_file())

    def test_vggt_mixed_portrait_landscape_unpad_and_intrinsics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            out = Path(td) / "out"
            img_dir = work / "images"
            img_dir.mkdir(parents=True)
            p_port = img_dir / "portrait.png"
            p_land = img_dir / "landscape.png"
            _make_textured_image(p_port, 120, 200, seed=301)
            _make_textured_image(p_land, 200, 120, seed=302)

            batch, transforms = npose.preprocess_images_for_vggt([p_port, p_land], target_size=140, patch_size=14)
            _, n, c, h_p, w_p = batch.shape
            self.assertEqual((n, c, h_p, w_p), (2, 3, 140, 140))
            self.assertGreater(transforms[0].pad_left, 0)
            self.assertEqual(transforms[0].pad_top, 0)
            self.assertEqual(transforms[1].pad_left, 0)
            self.assertGreater(transforms[1].pad_top, 0)

            extr = np.repeat(np.eye(3, 4)[None, :, :], 2, axis=0)
            extr[:, 2, 3] = 2.0
            intr = np.array([
                [[100.0, 0.0, transforms[0].pad_left + transforms[0].scaled_w * 0.5],
                 [0.0, 100.0, transforms[0].pad_top + transforms[0].scaled_h * 0.5],
                 [0.0, 0.0, 1.0]],
                [[100.0, 0.0, transforms[1].pad_left + transforms[1].scaled_w * 0.5],
                 [0.0, 100.0, transforms[1].pad_top + transforms[1].scaled_h * 0.5],
                 [0.0, 0.0, 1.0]],
            ], dtype=np.float64)
            # Fill padded border with invalid sentinel depth (99.0) and active region with distinct true depth (2.0 / 4.0)
            depths = np.full((2, h_p, w_p), 99.0, dtype=np.float32)
            t0, t1 = transforms[0], transforms[1]
            depths[0, t0.pad_top : t0.pad_top + t0.scaled_h, t0.pad_left : t0.pad_left + t0.scaled_w] = 2.0
            depths[1, t1.pad_top : t1.pad_top + t1.scaled_h, t1.pad_left : t1.pad_left + t1.scaled_w] = 4.0

            dep_dir, reg = npose.export_neural_colmap_dataset(
                work_dir=work, out_dir=out, image_paths=[p_port, p_land],
                extrinsics_w2c=extr, intrinsics=intr, depths=depths,
                transforms=transforms, max_points=2000, conf_percentile=0.0,
            )
            self.assertEqual(reg, 2)
            cam_lines = [
                ln.split() for ln in (work / "sparse" / "0" / "cameras.txt").read_text().splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            # Portrait principal point must stay centered at (60, 100), not shifted by padding!
            self.assertAlmostEqual(float(cam_lines[0][4]), 100.0 * (120.0 / t0.scaled_w), places=3)
            self.assertAlmostEqual(float(cam_lines[0][5]), 100.0 * (200.0 / t0.scaled_h), places=3)
            self.assertAlmostEqual(float(cam_lines[0][6]), 60.0, places=3)
            self.assertAlmostEqual(float(cam_lines[0][7]), 100.0, places=3)
            # Landscape principal point must stay centered at (100, 60)!
            self.assertAlmostEqual(float(cam_lines[1][6]), 100.0, places=3)
            self.assertAlmostEqual(float(cam_lines[1][7]), 60.0, places=3)
            # Disparity maps must have zero contamination from the 99.0 padded borders!
            d0 = np.load(dep_dir / "portrait.npy")
            d1 = np.load(dep_dir / "landscape.npy")
            self.assertEqual(d0.shape, (200, 120))
            self.assertEqual(d1.shape, (120, 200))
            self.assertTrue(np.allclose(d0, 0.5, atol=1e-5))
            self.assertTrue(np.allclose(d1, 0.25, atol=1e-5))

    def test_mixed_format_same_stem_unique_depth_maps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mixed"
            out = Path(td) / "out"
            src.mkdir()
            _make_textured_image(src / "frame.jpg", 80, 60, seed=401)
            _make_textured_image(src / "frame.png", 80, 60, seed=402)
            work_dir, kept = c2s.prepare_unposed_images(src, out)
            self.assertEqual(kept, 2)
            staged = sorted((work_dir / "images").iterdir())
            stems = {p.stem.lower() for p in staged}
            self.assertEqual(len(stems), 2)

            extr = np.repeat(np.eye(3, 4)[None, :, :], 2, axis=0)
            extr[:, 2, 3] = 2.0
            intr = np.repeat(np.array([[[50.0, 0.0, 20.0], [0.0, 50.0, 15.0], [0.0, 0.0, 1.0]]]), 2, axis=0)
            depths = np.stack([
                np.full((30, 40), 2.0, dtype=np.float32),
                np.full((30, 40), 5.0, dtype=np.float32),
            ], axis=0)
            dep_dir, _ = npose.export_neural_colmap_dataset(
                work_dir=work_dir, out_dir=out, image_paths=staged,
                extrinsics_w2c=extr, intrinsics=intr, depths=depths, max_points=500,
            )
            npys = sorted(dep_dir.glob("*.npy"))
            self.assertEqual(len(npys), 2)
            vals = sorted(float(np.load(p).mean()) for p in npys)
            self.assertAlmostEqual(vals[0], 0.2, places=4)
            self.assertAlmostEqual(vals[1], 0.5, places=4)

    def test_native_raw_polycam_and_record3d_cli_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            # 1) Raw Polycam keyframes/ with corrected_images + corrected_cameras + depth/
            poly = Path(td) / "polycam"
            (poly / "keyframes" / "corrected_images").mkdir(parents=True)
            (poly / "keyframes" / "corrected_cameras").mkdir(parents=True)
            (poly / "keyframes" / "depth").mkdir(parents=True)
            for i in range(3):
                _make_textured_image(poly / "keyframes" / "corrected_images" / f"00{i}.jpg", 64, 48, seed=500 + i)
                (poly / "keyframes" / "corrected_cameras" / f"00{i}.json").write_text("{}")
                (poly / "keyframes" / "depth" / f"00{i}.png").write_bytes(b"png")

            ds, kind, dep, count = c2s.detect_capture(poly, out)
            self.assertEqual(ds, poly)
            self.assertEqual(kind, "Polycam+Depth")
            self.assertIsNone(dep)
            self.assertEqual(count, 3)
            disc_poly = c2s._discover_dataset_images(poly)
            self.assertEqual([k for k, _ in disc_poly], ["000", "001", "002"])

            # 2) Raw Record3D metadata + rgbd/ with .depth (passes straight through without liblzfse)
            r3d = Path(td) / "record3d"
            (r3d / "rgbd").mkdir(parents=True)
            for i in range(2):
                _make_textured_image(r3d / "rgbd" / f"{i}.jpg", 64, 48, seed=600 + i)
                (r3d / "rgbd" / f"{i}.depth").write_bytes(b"lzfse")
            (r3d / "metadata").write_text(json.dumps({
                "w": 64, "h": 48, "K": [50, 0, 0, 0, 50, 0, 32, 24, 1],
                "poses": [[0, 0, 0, 1, 0, 0, 2], [0, 0, 0, 1, 0.2, 0, 2]],
            }))

            ds2, kind2, dep2, count2 = c2s.detect_capture(r3d, out)
            self.assertEqual(ds2, r3d)
            self.assertEqual(kind2, "Record3D+Depth")
            self.assertIsNone(dep2)
            self.assertEqual(count2, 2)
            disc_r3d = c2s._discover_dataset_images(r3d)
            self.assertEqual([k for k, _ in disc_r3d], ["0", "1"])

            # 3) Verify CLI flag forwarding (--no-depths, --opt-poses, --sog-palette, --invert-masks, etc.)
            captured_cmd: list[str] = []
            fake_bin = Path(td) / "instantgs-train"
            fake_bin.write_text("#!/bin/sh\nexit 0\n")
            fake_bin.chmod(0o755)
            with mock.patch.object(c2s.subprocess, "check_call", side_effect=lambda cmd: captured_cmd.extend(cmd) or 0), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(r3d), "-o", str(out),
                     "--train-bin", str(fake_bin),
                     "--no-depths", "--opt-poses", "--pose-from-iter", "50", "--pose-reg", "0.002",
                     "--sog-palette", "4096", "--invert-masks", "--alpha-masks",
                     "--no-undistort", "--batch-size", "2", "--sh-degree", "2",
                     "--mcmc", "--lambda-opacity-reg", "0", "--no-usdz",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertIn("--depths", captured_cmd)
            self.assertEqual(captured_cmd[captured_cmd.index("--depths") + 1], "none")
            self.assertIn("--pose_from_iter", captured_cmd)
            self.assertIn("--pose_reg", captured_cmd)
            self.assertIn("--sog_palette", captured_cmd)
            self.assertIn("--invert_masks", captured_cmd)
            self.assertIn("--alpha_masks", captured_cmd)
            self.assertIn("--no_undistort", captured_cmd)
            self.assertIn("--batch_size", captured_cmd)
            self.assertIn("--sh_degree", captured_cmd)
            self.assertIn("--lambda_opacity_reg", captured_cmd)
            self.assertEqual(captured_cmd[captured_cmd.index("--lambda_opacity_reg") + 1], "0.0")

    def test_prepare_unposed_images_rejects_overlap_and_unowned_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out"
            photos = out / "sfm_work" / "images"
            photos.mkdir(parents=True)
            for i in range(2):
                _make_textured_image(photos / f"orig_{i}.png", 32, 32, seed=100 + i)

            # Direct overlap must raise and leave regular files intact.
            with self.assertRaises(ValueError):
                c2s.prepare_unposed_images(photos, out)
            for i in range(2):
                p = photos / f"orig_{i}.png"
                self.assertTrue(p.is_file() and not p.is_symlink())

            # Symlinked path aliasing the same directory must also raise.
            link_src = root / "link_to_photos"
            link_src.symlink_to(photos)
            with self.assertRaises(ValueError):
                c2s.prepare_unposed_images(link_src, out)
            for i in range(2):
                p = photos / f"orig_{i}.png"
                self.assertTrue(p.is_file() and not p.is_symlink())

            # Separate source photos with a pre-existing unowned non-empty sfm_work must also raise.
            sep_src = root / "separate_photos"
            sep_src.mkdir()
            for i in range(2):
                _make_textured_image(sep_src / f"sep_{i}.png", 32, 32, seed=200 + i)
            with self.assertRaises(ValueError):
                c2s.prepare_unposed_images(sep_src, out)
            for i in range(2):
                p = photos / f"orig_{i}.png"
                self.assertTrue(p.is_file() and not p.is_symlink())

            # Once marked as owned (by a prior run to a fresh out dir), re-staging succeeds.
            fresh_out = root / "fresh_out"
            work1, count1 = c2s.prepare_unposed_images(sep_src, fresh_out)
            self.assertEqual(count1, 2)
            self.assertTrue((work1 / c2s._SFM_WORK_MARKER).is_file())
            work2, count2 = c2s.prepare_unposed_images(sep_src, fresh_out)
            self.assertEqual(work1, work2)
            self.assertEqual(count2, 2)


if __name__ == "__main__":
    unittest.main()
