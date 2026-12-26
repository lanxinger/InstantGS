#!/usr/bin/env python3
"""Wave 21 regression tests: Turntable pre-pose BiRefNet masking & smart SfM -> Neural fallback."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "metal" / "scripts"))

import capture_to_splat as cts  # noqa: E402
import neural_pose as npos  # noqa: E402


def _make_rgb_image(path: Path, w: int, h: int, color: tuple[int, int, int]) -> None:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    # Draw distinct square in center so foreground pixels differ sharply from background.
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    arr[y0:y1, x0:x1] = (255 - color[0], 255 - color[1], color[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, quality=95)


def _make_center_mask(path: Path, w: int, h: int) -> None:
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def test_sfm_failure_falls_back_to_neural() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "src"
        out = root / "out"
        prep = root / "prep"
        fake_dep = out / "_neural_depths"
        fake_dep.mkdir(parents=True)
        for i in range(4):
            _make_rgb_image(src / f"img_{i}.jpg", 64, 48, (30 + i * 20, 40, 200))
            _make_rgb_image(prep / "images" / f"img_{i}.jpg", 64, 48, (30 + i * 20, 40, 200))

        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 4)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=Path("/fake/sfm")),
            mock.patch.object(cts, "find_colmap_binary", return_value=None),
            mock.patch.object(cts, "run_colmap_sparse_metal", side_effect=RuntimeError("no matches")),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", return_value=(fake_dep, 4, "DA3")) as m_neural,
        ):
            ds_dir, kind, dep_dir, reg = cts.detect_capture(src, out, pose_backend="auto")
            assert ds_dir == prep
            assert dep_dir == fake_dep
            assert reg == 4
            assert kind == "UnposedImages+DA3-Fallback", kind
            assert m_neural.call_count == 1
    print("PASS test_sfm_failure_falls_back_to_neural")


def test_low_reg_falls_back_and_retains_partial_or_caps_views() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "src"
        out = root / "out"
        prep = root / "prep"
        fake_dep = out / "_neural_depths"
        fake_dep.mkdir(parents=True)
        for i in range(10):
            _make_rgb_image(src / f"img_{i}.jpg", 64, 48, (20, 50 + i * 15, 180))
            _make_rgb_image(prep / "images" / f"img_{i}.jpg", 64, 48, (20, 50 + i * 15, 180))

        # 1) 3/10 (<50%) triggers DA3-Fallback
        def _fake_desktop_partial(wd, n, **kw):
            (wd / "sparse" / "0").mkdir(parents=True, exist_ok=True)
            (wd / "sparse" / "0" / "cameras.txt").write_text("# dummy\n")
            return wd, 3, "COLMAP-Metal-Global"

        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 10)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=None),
            mock.patch.object(cts, "find_colmap_binary", return_value="/fake/colmap"),
            mock.patch.object(cts, "probe_colmap_capabilities", return_value={"is_metal": True, "has_global_mapper": True}),
            mock.patch.object(cts, "run_sfm", side_effect=_fake_desktop_partial),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", return_value=(fake_dep, 10, "DA3")) as m_neural,
        ):
            _, kind, dep_dir, reg = cts.detect_capture(src, out, pose_backend="auto", min_reg_frac=0.5)
            assert kind == "UnposedImages+DA3-Fallback", kind
            assert dep_dir == fake_dep and reg == 10
            assert m_neural.call_count == 1

        # 2) Same 3/10 with neural unavailable retains partial SfM (3 views) instead of crashing
        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 10)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=None),
            mock.patch.object(cts, "find_colmap_binary", return_value="/fake/colmap"),
            mock.patch.object(cts, "probe_colmap_capabilities", return_value={"is_metal": True, "has_global_mapper": True}),
            mock.patch.object(cts, "run_sfm", side_effect=_fake_desktop_partial),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", return_value=None),
        ):
            _, kind, dep_dir, reg = cts.detect_capture(src, out, pose_backend="auto", min_reg_frac=0.5)
            assert kind == "UnposedImages+COLMAP-Metal-Global", kind
            assert dep_dir is None and reg == 3

        # 3) View cap prevents neural fallback when n_imgs > neural_fallback_max_views
        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 10)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=None),
            mock.patch.object(cts, "find_colmap_binary", return_value="/fake/colmap"),
            mock.patch.object(cts, "probe_colmap_capabilities", return_value={"is_metal": True, "has_global_mapper": True}),
            mock.patch.object(cts, "run_sfm", side_effect=_fake_desktop_partial),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", return_value=(fake_dep, 10, "DA3")) as m_neural,
        ):
            _, kind, _, reg = cts.detect_capture(
                src, out, pose_backend="auto", min_reg_frac=0.5, neural_fallback_max_views=8
            )
            assert m_neural.call_count == 0
            assert kind == "UnposedImages+COLMAP-Metal-Global" and reg == 3
    print("PASS test_low_reg_falls_back_and_retains_partial_or_caps_views")


def test_turntable_desktop_colmap_mask_path_and_invert() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "src"
        out = root / "out"
        prep = root / "prep"
        masks = root / "explicit_masks"
        for i in range(4):
            _make_rgb_image(src / f"view_{i}.jpg", 64, 48, (10, 20, 200))
            _make_rgb_image(prep / "images" / f"view_{i}.jpg", 64, 48, (10, 20, 200))
            _make_center_mask(masks / f"view_{i}.png", 64, 48)

        seen: dict[str, object] = {}

        def _fake_run_sfm(wd, n, **kw):
            mp = kw.get("mask_path")
            assert mp is not None and Path(mp).is_dir(), f"Expected staged mask_path, got {mp}"
            m0 = Path(mp) / "view_0.jpg.png"
            assert m0.is_file(), f"Missing COLMAP mask {m0}"
            arr = np.asarray(Image.open(m0))
            assert arr.shape == (48, 64), arr.shape
            # Center pixel should be 0 when invert_masks=True
            seen["center"] = int(arr[24, 32])
            seen["corner"] = int(arr[0, 0])
            seen["mask_path"] = str(mp)
            (wd / "sparse" / "0").mkdir(parents=True, exist_ok=True)
            return wd, 4, "COLMAP-Metal-Global"

        state: dict = {}
        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 4)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=Path("/fake/sfm")),
            mock.patch.object(cts, "find_colmap_binary", return_value="/fake/colmap"),
            mock.patch.object(cts, "probe_colmap_capabilities", return_value={"is_metal": True, "has_global_mapper": True}),
            mock.patch.object(cts, "run_sfm", side_effect=_fake_run_sfm),
        ):
            _, kind, _, reg = cts.detect_capture(
                src, out, pose_backend="auto", turntable=True,
                masks_dir=str(masks), invert_masks=True, out_state=state,
            )
        assert kind == "UnposedImages+COLMAP-Metal-Global+Turntable", kind
        assert reg == 4
        assert seen["center"] == 0 and seen["corner"] == 255, seen
        assert state["masks_dir"] == str(masks)
        assert not (prep / "_colmap_masks").exists(), "Temp _colmap_masks should be cleaned up"
    print("PASS test_turntable_desktop_colmap_mask_path_and_invert")


def test_turntable_colmap_sparse_masked_input_and_unmasked_restore() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        prep = root / "prep"
        masks = root / "masks"
        orig_colors = [(10, 20, 240), (240, 20, 10)]
        for i, col in enumerate(orig_colors):
            _make_rgb_image(prep / "images" / f"obj_{i}.jpg", 64, 48, col)
            _make_center_mask(masks / f"obj_{i}.png", 64, 48)

        masked_dir, _ = cts._create_masked_sfm_images(
            prep / "images", masks, prep / "_images_masked_sfm", invert_masks=False
        )
        m_arr = np.asarray(Image.open(masked_dir / "obj_0.jpg"))
        # Background corner must be neutral mid-gray (~128), NOT original blue (10, 20, 240).
        assert np.all(np.abs(m_arr[0, 0].astype(int) - 128) <= 4), m_arr[0, 0]
        # Interior center pixel should stay close to foreground color (245, 235, 240).
        assert m_arr[24, 32, 0] > 220 and m_arr[24, 32, 1] > 210, m_arr[24, 32]

        # Simulate instantgs-sfm-metal publishing masked 000001.jpg / 000002.jpg + sparse/0 + _cs_name_map.json
        def _fake_check_call(cmd):
            assert "--images" in cmd
            fed_dir = Path(cmd[cmd.index("--images") + 1])
            assert fed_dir == masked_dir
            cs_out = Path(cmd[cmd.index("--out") + 1])
            nm = Path(cmd[cmd.index("--name-map") + 1])
            (cs_out / "images").mkdir(parents=True, exist_ok=True)
            (cs_out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
            shutil.copy2(fed_dir / "obj_0.jpg", cs_out / "images" / "000001.jpg")
            shutil.copy2(fed_dir / "obj_1.jpg", cs_out / "images" / "000002.jpg")
            (cs_out / "sparse" / "0" / "images.txt").write_text(
                "# hdr\n1 1 0 0 0 0 0 0 1 000001.jpg\n\n2 1 0 0 0 1 0 0 1 000002.jpg\n\n"
            )
            nm.write_text(json.dumps({
                "000001.jpg": {"orig_name": "obj_0.jpg", "orig_stem": "obj_0"},
                "000002.jpg": {"orig_name": "obj_1.jpg", "orig_stem": "obj_1"},
            }))

        with (
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=Path("/fake/sfm")),
            mock.patch.object(cts.subprocess, "check_call", side_effect=_fake_check_call),
        ):
            _, reg, used = cts.run_colmap_sparse_metal(
                prep, 2, camera_model="OPENCV", sfm_images_dir=masked_dir
            )
        assert reg == 2 and used == "ColmapSparse-Metal"
        # Published 000001.jpg must be restored to original unmasked RGB (blue corner, not gray!)
        restored = np.asarray(Image.open(prep / "images" / "000001.jpg"))
        assert restored[0, 0, 2] > 200 and restored[0, 0, 0] < 50, restored[0, 0]
        # Masks remap cleanly to 000001.png / 000002.png
        remapped = Path(cts._remap_masks_after_colmap_sparse(prep, str(masks)))
        assert (remapped / "000001.png").is_file() and (remapped / "000002.png").is_file()
    print("PASS test_turntable_colmap_sparse_masked_input_and_unmasked_restore")


def test_turntable_neural_pose_foreground_only_points() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        work = root / "work"
        out = root / "out"
        masks = root / "masks"
        for i in range(2):
            _make_rgb_image(work / "images" / f"f_{i}.jpg", 32, 32, (0, 0, 255))
            _make_center_mask(masks / f"f_{i}.png", 32, 32)
        masked_dir, m_paths = cts._create_masked_sfm_images(
            work / "images", masks, work / "_images_masked_sfm", invert_masks=False
        )

        seen_paths: list[str] = []

        def _fake_predictor(img_list: list[Path]):
            seen_paths.extend(str(p) for p in img_list)
            # Corner pixel (0,0) gets depth 10.0, center foreground gets depth 2.0
            extr = np.stack([np.eye(3, 4), np.eye(3, 4)], axis=0)
            intr = np.stack([
                np.array([[20.0, 0.0, 16.0], [0.0, 20.0, 16.0], [0.0, 0.0, 1.0]]),
                np.array([[20.0, 0.0, 16.0], [0.0, 20.0, 16.0], [0.0, 0.0, 1.0]]),
            ], axis=0)
            depth = np.full((2, 32, 32), 10.0, dtype=np.float32)
            depth[:, 8:24, 8:24] = 2.0
            return extr, intr, depth, None, None

        dep_dir, reg = npos.run_neural_pose_pipeline(
            work, out, backend="da3", max_points=5000, conf_percentile=0.0,
            predictor_fn=_fake_predictor,
            inference_images_dir=masked_dir,
            mask_paths=m_paths,
        )
        assert reg == 2 and dep_dir.is_dir()
        assert all("_images_masked_sfm" in p for p in seen_paths), seen_paths
        # Verify exported manifest points at ORIGINAL unmasked work/images files
        manifest = json.loads((dep_dir / ".da3_cache_manifest.json").read_text())
        assert all("_images_masked_sfm" not in k for k in manifest["depth_map"].keys()), manifest["depth_map"]
        # Verify points3D.ply contains ONLY foreground depth z ~ 2.0 (no background z ~ 10.0!)
        ply_bytes = (work / "sparse" / "0" / "points3D.ply").read_bytes()
        marker = b"end_header\n"
        hdr_end = ply_bytes.index(marker) + len(marker)
        rec_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        pts = np.frombuffer(ply_bytes[hdr_end:], dtype=rec_dtype)
        assert len(pts) > 0
        assert np.allclose(pts["z"], 2.0, atol=1e-4), f"Background leaked into points3D.ply: z range {pts['z'].min()}..{pts['z'].max()}"
        # Verify colors came from original unmasked RGB (foreground center is yellow-ish (255, 255, 255))
        assert np.mean(pts["r"]) > 200 and np.mean(pts["g"]) > 200, (np.mean(pts["r"]), np.mean(pts["g"]))
    print("PASS test_turntable_neural_pose_foreground_only_points")


def _skip_test(msg: str) -> None:
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        pass
    print(f"SKIP {msg}")


def test_real_colmap_metal_mask_path_smoke() -> None:
    colmap = cts.find_colmap_binary()
    truck_imgs = REPO_ROOT / "build" / "datasets" / "truck" / "images"
    if not colmap or not truck_imgs.is_dir():
        _skip_test("test_real_colmap_metal_mask_path_smoke (colmap-metal or truck dataset missing)")
        return
    src_list = sorted(truck_imgs.glob("*.jpg"))[:6]
    if len(src_list) < 6:
        _skip_test("test_real_colmap_metal_mask_path_smoke (<6 truck images)")
        return

    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "work"
        img_dir = work / "images"
        raw_masks = Path(td) / "raw_masks"
        img_dir.mkdir(parents=True)
        raw_masks.mkdir(parents=True)
        for p in src_list:
            shutil.copy2(p, img_dir / p.name)
            with Image.open(p) as im:
                w, h = im.size
            # Full-frame minus 5% border mask exercises real COLMAP mask_path loading & filtering.
            m = np.full((h, w), 255, dtype=np.uint8)
            bx, by = max(1, w // 20), max(1, h // 20)
            m[:by, :] = 0
            m[-by:, :] = 0
            m[:, :bx] = 0
            m[:, -bx:] = 0
            Image.fromarray(m, mode="L").save(raw_masks / f"{p.stem}.png")

        staged = cts._stage_colmap_mask_dir(img_dir, raw_masks, work / "_colmap_masks")
        _, reg, used = cts.run_sfm(
            work, len(src_list), sfm_backend="colmap-metal",
            camera_model="OPENCV", shared_intrinsics=True, matcher="exhaustive",
            ordered_sequence=False, colmap_bin=colmap, mask_path=staged,
        )
        assert reg >= 4, f"Expected >=4/6 registered with mask_path, got {reg}/6 ({used})"
        print(f"PASS test_real_colmap_metal_mask_path_smoke ({used}: {reg}/6 views registered with mask_path)")


def test_codex_fixes_stale_bin_cs_partial_neural_exc_and_no_sfm_cap() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "src"
        out = root / "out"
        prep = root / "prep"
        masks = root / "masks"
        for i in range(6):
            _make_rgb_image(src / f"orig_{i}.jpg", 64, 48, (30 + i * 20, 40, 200))
            _make_rgb_image(prep / "images" / f"orig_{i}.jpg", 64, 48, (30 + i * 20, 40, 200))
            _make_center_mask(masks / f"orig_{i}.png", 64, 48)

        # 1) Stale .bin files cleared before neural fallback publishes .txt
        def _fake_bin_partial(wd, n, **kw):
            sp = wd / "sparse" / "0"
            sp.mkdir(parents=True, exist_ok=True)
            (sp / "cameras.bin").write_bytes(b"STALE_CAM")
            (sp / "images.bin").write_bytes(b"STALE_IMG")
            (sp / "points3D.bin").write_bytes(b"STALE_PTS")
            return wd, 2, "COLMAP-Metal-Global"

        def _fake_neural_assert_clean(wd, out_d, **kw):
            assert not (wd / "sparse" / "0" / "cameras.bin").exists(), "Stale cameras.bin leaked!"
            assert not (wd / "sparse" / "0" / "images.bin").exists(), "Stale images.bin leaked!"
            assert not (wd / "sparse" / "0" / "points3D.bin").exists(), "Stale points3D.bin leaked!"
            dep_d = out_d / "_neural_depths"
            dep_d.mkdir(parents=True, exist_ok=True)
            return dep_d, 6, "DA3"

        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 6)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=None),
            mock.patch.object(cts, "find_colmap_binary", return_value="/fake/colmap"),
            mock.patch.object(cts, "probe_colmap_capabilities", return_value={"is_metal": True, "has_global_mapper": True}),
            mock.patch.object(cts, "run_sfm", side_effect=_fake_bin_partial),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", side_effect=_fake_neural_assert_clean),
        ):
            _, kind, _, reg = cts.detect_capture(src, out, pose_backend="auto", min_reg_frac=0.5)
            assert kind == "UnposedImages+DA3-Fallback" and reg == 6

        # 2) ColmapSparse partial (2/6 < 50%) + neural exception recovers matching 000001.jpg images, masks, and sparse/0
        prep2 = root / "prep2"
        for i in range(6):
            _make_rgb_image(prep2 / "images" / f"orig_{i}.jpg", 64, 48, (30 + i * 20, 40, 200))

        def _fake_cs_partial(wd, n, **kw):
            sp = wd / "sparse" / "0"
            sp.mkdir(parents=True, exist_ok=True)
            (sp / "images.txt").write_text("# hdr\n1 1 0 0 0 0 0 0 1 000001.jpg\n\n2 1 0 0 0 1 0 0 1 000002.jpg\n\n")
            shutil.rmtree(wd / "images")
            (wd / "images").mkdir(parents=True)
            _make_rgb_image(wd / "images" / "000001.jpg", 64, 48, (30, 40, 200))
            _make_rgb_image(wd / "images" / "000002.jpg", 64, 48, (50, 40, 200))
            (wd / "_cs_name_map.json").write_text(json.dumps({
                "000001.jpg": {"orig_name": "orig_0.jpg", "orig_stem": "orig_0"},
                "000002.jpg": {"orig_name": "orig_1.jpg", "orig_stem": "orig_1"},
            }))
            return wd, 2, "ColmapSparse-Metal"

        state2: dict = {}
        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep2, 6)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=Path("/fake/sfm")),
            mock.patch.object(cts, "find_colmap_binary", return_value=None),
            mock.patch.object(cts, "run_colmap_sparse_metal", side_effect=_fake_cs_partial),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline", side_effect=RuntimeError("HF download failed")),
        ):
            _, kind2, dep2, reg2 = cts.detect_capture(
                src, root / "out2", pose_backend="auto", turntable=True,
                masks_dir=str(masks), min_reg_frac=0.5, out_state=state2,
            )
        assert kind2 == "UnposedImages+ColmapSparse-Metal+Turntable", kind2
        assert dep2 is None and reg2 == 2
        assert (prep2 / "images" / "000001.jpg").is_file(), "ColmapSparse partial images missing!"
        assert (prep2 / "images" / "000002.jpg").is_file(), "ColmapSparse partial images missing!"
        assert (prep2 / "masks" / "000001.png").is_file(), "ColmapSparse partial remapped masks missing!"
        assert state2.get("masks_dir") == str(prep2 / "masks"), state2

        # 3) No-SfM shortcut enforces neural_fallback_max_views cap
        with (
            mock.patch.object(cts, "prepare_unposed_images", return_value=(prep, 6)),
            mock.patch.object(cts, "find_sfm_metal_binary", return_value=None),
            mock.patch.object(cts, "find_colmap_binary", return_value=None),
            mock.patch.object(npos, "try_auto_neural_pose_pipeline") as m_neural,
        ):
            try:
                cts.detect_capture(src, root / "out3", pose_backend="auto", neural_fallback_max_views=4)
                raise AssertionError("Expected RuntimeError when n_imgs > neural_fallback_max_views with no SfM")
            except RuntimeError as e:
                assert "No pose backend" in str(e), str(e)
            assert m_neural.call_count == 0, "No-SfM shortcut bypassed neural_fallback_max_views!"

        # 4) export_neural_colmap_dataset itself removes stale .bin files
        sp4 = root / "work4" / "sparse" / "0"
        sp4.mkdir(parents=True)
        (sp4 / "cameras.bin").write_bytes(b"OLD")
        _make_rgb_image(root / "work4" / "images" / "a.jpg", 32, 32, (0, 255, 0))
        _make_rgb_image(root / "work4" / "images" / "b.jpg", 32, 32, (0, 255, 0))
        npos.export_neural_colmap_dataset(
            root / "work4", root / "out4",
            [root / "work4" / "images" / "a.jpg", root / "work4" / "images" / "b.jpg"],
            np.stack([np.eye(3, 4), np.eye(3, 4)]),
            np.stack([np.array([[20.0, 0, 16], [0, 20.0, 16], [0, 0, 1]])] * 2),
            np.full((2, 32, 32), 2.0, dtype=np.float32),
        )
        assert not (sp4 / "cameras.bin").exists() and (sp4 / "cameras.txt").is_file()
    print("PASS test_codex_fixes_stale_bin_cs_partial_neural_exc_and_no_sfm_cap")


def main() -> int:
    test_sfm_failure_falls_back_to_neural()
    test_low_reg_falls_back_and_retains_partial_or_caps_views()
    test_turntable_desktop_colmap_mask_path_and_invert()
    test_turntable_colmap_sparse_masked_input_and_unmasked_restore()
    test_turntable_neural_pose_foreground_only_points()
    test_codex_fixes_stale_bin_cs_partial_neural_exc_and_no_sfm_cap()
    test_real_colmap_metal_mask_path_smoke()
    print("ALL WAVE 21 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
