#!/usr/bin/env python3
"""Unit tests for BiRefNet foreground auto-masking (auto_mask.py & capture_to_splat.py)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import auto_mask as am  # noqa: E402
import capture_to_splat as c2s  # noqa: E402


def _write_solid_rgb(path: Path, w: int, h: int, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    Image.fromarray(arr, mode="RGB").save(path)


class TestBiRefNetMasking(unittest.TestCase):
    def test_preprocess_shape_and_imagenet_normalization(self) -> None:
        self.assertEqual(am.snap_resolution(1000), 992)
        self.assertEqual(am.snap_resolution(1024), 1024)
        self.assertEqual(am.snap_resolution(10), 64)

        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "sample.png"
            _write_solid_rgb(img_p, 160, 120, (128, 64, 255))
            chw, orig_sz = am.preprocess_image_for_birefnet(img_p, resolution=100)
            self.assertEqual(orig_sz, (160, 120))
            self.assertEqual(chw.dtype, np.float32)
            self.assertEqual(chw.shape, (3, 96, 96))

            exp_r = (128.0 / 255.0 - 0.485) / 0.229
            exp_g = (64.0 / 255.0 - 0.456) / 0.224
            exp_b = (255.0 / 255.0 - 0.406) / 0.225
            self.assertTrue(np.allclose(chw[0], exp_r, atol=1e-5))
            self.assertTrue(np.allclose(chw[1], exp_g, atol=1e-5))
            self.assertTrue(np.allclose(chw[2], exp_b, atol=1e-5))

    def test_postprocess_threshold_morphology_invert_and_soft(self) -> None:
        matte = np.zeros((16, 16), dtype=np.float32)
        matte[6:10, 6:10] = 0.8

        # Binary threshold resize back to original 32x32
        bin_mask = am.postprocess_matte(matte, 32, 32, threshold=0.5)
        self.assertEqual(bin_mask.shape, (32, 32))
        self.assertEqual(bin_mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(bin_mask).tolist()), {0, 255})
        base_fg = int(np.count_nonzero(bin_mask == 255))

        # High threshold yields empty mask
        empty = am.postprocess_matte(matte, 32, 32, threshold=0.9)
        self.assertEqual(int(np.count_nonzero(empty)), 0)

        # Dilation grows foreground; erosion shrinks foreground
        dilated = am.postprocess_matte(matte, 32, 32, threshold=0.5, dilate_px=2)
        eroded = am.postprocess_matte(matte, 32, 32, threshold=0.5, erode_px=2)
        self.assertGreater(int(np.count_nonzero(dilated == 255)), base_fg)
        self.assertLess(int(np.count_nonzero(eroded == 255)), base_fg)

        # Morphological closing (dilate + erode) fills a 1-px interior hole
        holed = np.full((24, 24), 1.0, dtype=np.float32)
        holed[12, 12] = 0.0
        closed = am.postprocess_matte(holed, 24, 24, threshold=0.5, dilate_px=1, erode_px=1)
        self.assertEqual(int(closed[12, 12]), 255)

        # Invert flips 0 <-> 255 exactly
        inv = am.postprocess_matte(matte, 32, 32, threshold=0.5, invert=True)
        self.assertTrue(np.array_equal(inv, 255 - bin_mask))

        # Soft matte preserves intermediate grayscale values
        grad = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :].repeat(16, axis=0)
        soft = am.postprocess_matte(grad, 32, 16, soft=True)
        self.assertGreater(len(np.unique(soft)), 10)
        self.assertEqual(int(soft[0, 0]), 0)
        self.assertEqual(int(soft[0, -1]), 255)

    def test_cache_reuse_invalidation_and_orphan_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "dataset"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "images" / "a.png", 32, 24, (100, 100, 100))
            _write_solid_rgb(ds / "images" / "b.png", 32, 24, (120, 120, 120))

            calls: list[list[str]] = []

            def fake_predict(paths: list[Path]) -> list[np.ndarray]:
                calls.append([p.name for p in paths])
                return [np.full((16, 16), 0.9 if p.name == "a.png" else 0.1, dtype=np.float32) for p in paths]

            # 1) First run generates both masks and warns on empty b.png
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mask_dir = am.generate_birefnet_masks(ds, out, mode="on", predict_fn=fake_predict)
            assert mask_dir is not None
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], ["a.png", "b.png"])
            self.assertIn("WARNING: b produced 0 foreground pixels", buf.getvalue())
            manifest = json.loads((mask_dir / ".birefnet_cache_manifest.json").read_text())
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(len(manifest["mask_map"]), 2)

            # 2) Second identical run is a full cache hit
            am.generate_birefnet_masks(ds, out, mode="on", predict_fn=fake_predict)
            self.assertEqual(len(calls), 1)

            # 3) Modifying one source image regenerates only that image
            _write_solid_rgb(ds / "images" / "b.png", 32, 24, (200, 150, 90))
            am.generate_birefnet_masks(ds, out, mode="on", predict_fn=fake_predict)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1], ["b.png"])

            # 4) Orphan PNG is removed cleanly
            orphan = mask_dir / "orphan.png"
            _write_solid_rgb(orphan, 8, 8, (255, 255, 255))
            am.generate_birefnet_masks(ds, out, mode="on", predict_fn=fake_predict)
            self.assertFalse(orphan.exists())
            self.assertEqual(len(calls), 2)

            # 5) Config change (threshold) invalidates all cached masks
            am.generate_birefnet_masks(ds, out, mode="on", threshold=0.3, predict_fn=fake_predict)
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[2], ["a.png", "b.png"])

    def test_multicamera_colliding_stems_transforms_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "nerf"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "cam0" / "000.png", 40, 30, (255, 0, 0))
            _write_solid_rgb(ds / "cam1" / "000.png", 40, 30, (0, 255, 0))
            tf = {
                "w": 40, "h": 30, "fl_x": 35.0, "fl_y": 35.0,
                "frames": [
                    {"file_path": "cam0/000.png", "transform_matrix": np.eye(4).tolist()},
                    {"file_path": "cam1/000.png", "transform_matrix": np.eye(4).tolist()},
                ],
            }
            (ds / "transforms.json").write_text(json.dumps(tf))

            def fake_predict(paths: list[Path]) -> list[np.ndarray]:
                out_m = []
                for p in paths:
                    m = np.zeros((30, 40), dtype=np.float32)
                    if p.parent.name == "cam0":
                        m[:, :20] = 1.0
                    else:
                        m[:15, :] = 1.0
                    out_m.append(m)
                return out_m

            mask_dir = am.generate_birefnet_masks(ds, out, mode="on", predict_fn=fake_predict)
            assert mask_dir is not None
            self.assertTrue((mask_dir / "cam0" / "000.png").is_file())
            self.assertTrue((mask_dir / "cam1" / "000.png").is_file())
            manifest = json.loads((mask_dir / ".birefnet_cache_manifest.json").read_text())
            k0 = str((ds / "cam0" / "000.png").resolve())
            k1 = str((ds / "cam1" / "000.png").resolve())
            self.assertEqual(manifest["mask_map"][k0], "cam0/000.png")
            self.assertEqual(manifest["mask_map"][k1], "cam1/000.png")

    def test_capture_to_splat_prepare_only_and_cli_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "scene"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "images" / "v0.png", 32, 24, (100, 120, 140))
            _write_solid_rgb(ds / "images" / "v1.png", 32, 24, (140, 120, 100))
            tf = {
                "w": 32, "h": 24, "fl_x": 30.0, "fl_y": 30.0,
                "frames": [
                    {"file_path": "images/v0.png", "transform_matrix": np.eye(4).tolist()},
                    {"file_path": "images/v1.png", "transform_matrix": np.eye(4).tolist()},
                ],
            }
            (ds / "transforms.json").write_text(json.dumps(tf))
            fake_mask_dir = out / "_birefnet_masks"
            fake_mask_dir.mkdir(parents=True)

            # 1) --prepare-only writes masks_dir into _prepared_dataset.json
            with mock.patch.object(am, "generate_birefnet_masks", return_value=fake_mask_dir) as gm, \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--prepare-only", "--mono-depth", "off",
                     "--auto-mask", "on", "--mask-res", "512",
                     "--mask-threshold", "0.6", "--mask-dilate", "2", "--mask-erode", "1",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertEqual(gm.call_count, 1)
            self.assertFalse(gm.call_args.kwargs["invert"])
            self.assertEqual(gm.call_args.kwargs["resolution"], 512)
            self.assertAlmostEqual(gm.call_args.kwargs["threshold"], 0.6)
            self.assertEqual(gm.call_args.kwargs["dilate_px"], 2)
            self.assertEqual(gm.call_args.kwargs["erode_px"], 1)
            prep = json.loads((out / "_prepared_dataset.json").read_text())
            self.assertEqual(prep["masks_dir"], str(fake_mask_dir))

            # 2) --auto-mask on --invert-masks passes invert=False to BiRefNet and --invert_masks to CLI
            captured_cmds: list[list[str]] = []
            with mock.patch.object(am, "generate_birefnet_masks", return_value=fake_mask_dir) as gm, \
                 mock.patch.object(c2s, "find_train_binary", return_value=Path("/mock/instantgs-train")), \
                 mock.patch.object(c2s.subprocess, "check_call", side_effect=lambda cmd: captured_cmds.append(cmd) or 0), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--mono-depth", "off", "--no-sog", "--no-usdz",
                     "--auto-mask", "on", "--invert-masks",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertFalse(gm.call_args.kwargs["invert"])
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertIn("--masks", cmd)
            self.assertEqual(cmd[cmd.index("--masks") + 1], str(fake_mask_dir))
            self.assertIn("--invert_masks", cmd)

            # 3) Explicit --masks none overrides --auto-mask on
            captured_cmds.clear()
            with mock.patch.object(am, "generate_birefnet_masks") as gm, \
                 mock.patch.object(c2s, "find_train_binary", return_value=Path("/mock/instantgs-train")), \
                 mock.patch.object(c2s.subprocess, "check_call", side_effect=lambda cmd: captured_cmds.append(cmd) or 0), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--mono-depth", "off", "--no-sog", "--no-usdz",
                     "--auto-mask", "on", "--masks", "none",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertEqual(gm.call_count, 0)
            cmd = captured_cmds[0]
            self.assertEqual(cmd[cmd.index("--masks") + 1], "none")

    def test_auto_mode_preserves_json_mask_path_and_handles_missing_deps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "scene"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "images" / "v0.png", 24, 24, (100, 120, 140))
            _write_solid_rgb(ds / "custom_masks" / "v0.png", 24, 24, (255, 255, 255))
            tf = {
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [
                    {
                        "file_path": "images/v0.png",
                        "mask_path": "custom_masks/v0.png",
                        "transform_matrix": np.eye(4).tolist(),
                    }
                ],
            }
            (ds / "transforms.json").write_text(json.dumps(tf))

            # 1) --auto-mask auto preserves per-frame mask_path without invoking BiRefNet
            with mock.patch.object(am, "generate_birefnet_masks") as gm, \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "auto",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertEqual(gm.call_count, 0)
            prep = json.loads((out / "_prepared_dataset.json").read_text())
            self.assertIsNone(prep["masks_dir"])

            # 2) --auto-mask auto survives ImportError when auto_mask/numpy/PIL are unavailable
            ds2 = Path(td) / "scene_nomask"
            out2 = Path(td) / "out2"
            _write_solid_rgb(ds2 / "images" / "v0.png", 24, 24, (100, 120, 140))
            tf2 = {
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/v0.png", "transform_matrix": np.eye(4).tolist()}],
            }
            (ds2 / "transforms.json").write_text(json.dumps(tf2))

            import builtins
            real_import = builtins.__import__

            def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "auto_mask":
                    raise ImportError("No module named 'numpy'")
                return real_import(name, globals, locals, fromlist, level)

            with mock.patch.object(builtins, "__import__", side_effect=fake_import), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds2), "-o", str(out2),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "auto",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            prep2 = json.loads((out2 / "_prepared_dataset.json").read_text())
            self.assertIsNone(prep2["masks_dir"])

            with mock.patch.object(builtins, "__import__", side_effect=fake_import), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds2), "-o", str(out2),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "on",
                 ]):
                with self.assertRaises(ImportError):
                    c2s.main()

    def test_paired_eval_split_streaming_and_interrupted_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "paired"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "train" / "000.png", 24, 24, (255, 0, 0))
            _write_solid_rgb(ds / "test" / "000.png", 24, 24, (0, 255, 0))
            (ds / "transforms_train.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "train/000.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            (ds / "transforms_test.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "test/000.png", "transform_matrix": np.eye(4).tolist()}],
            }))

            mask_dir = out / "_birefnet_masks"
            stream_checked = False

            def streaming_predict(paths: list[Path]):
                nonlocal stream_checked
                yield np.full((24, 24), 0.9, dtype=np.float32)
                # First PNG must already be persisted before the generator produces the second matte.
                stream_checked = (mask_dir / "train" / "000.png").is_file()
                yield np.full((24, 24), 0.8, dtype=np.float32)

            res_dir = am.generate_birefnet_masks(ds, out, mode="on", threshold=0.5, predict_fn=streaming_predict)
            self.assertEqual(res_dir, mask_dir)
            self.assertTrue(stream_checked)
            self.assertTrue((mask_dir / "train" / "000.png").is_file())
            self.assertTrue((mask_dir / "test" / "000.png").is_file())
            manifest = json.loads((mask_dir / ".birefnet_cache_manifest.json").read_text())
            self.assertEqual(len(manifest["mask_map"]), 2)

            # Simulate interrupted regeneration under threshold=0.2 (fails after saving first mask)
            def crashing_predict(paths: list[Path]):
                yield np.full((24, 24), 0.3, dtype=np.float32)
                raise RuntimeError("interrupted mid-run")

            with self.assertRaises(RuntimeError):
                am.generate_birefnet_masks(ds, out, mode="on", threshold=0.2, predict_fn=crashing_predict)
            self.assertFalse((mask_dir / ".birefnet_cache_manifest.json").exists())

            # Returning to threshold=0.5 must regenerate ALL frames (no mixed cache hit!)
            seen_after: list[str] = []

            def recover_predict(paths: list[Path]):
                seen_after.extend(p.parent.name for p in paths)
                return [np.full((24, 24), 0.9, dtype=np.float32) for _ in paths]

            am.generate_birefnet_masks(ds, out, mode="on", threshold=0.5, predict_fn=recover_predict)
            self.assertEqual(seen_after, ["train", "test"])

    def test_nested_masks_preservation_and_downscaled_image_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Nested masks/cam0/a.png must prevent --auto-mask auto from overwriting masks
            ds_nested = Path(td) / "colmap_nested"
            out_nested = Path(td) / "out_nested"
            (ds_nested / "sparse" / "0").mkdir(parents=True)
            _write_solid_rgb(ds_nested / "images" / "cam0" / "a.png", 24, 24, (100, 120, 140))
            _write_solid_rgb(ds_nested / "masks" / "cam0" / "a.png", 24, 24, (255, 255, 255))
            with mock.patch.object(am, "generate_birefnet_masks") as gm, \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds_nested), "-o", str(out_nested),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "auto",
                 ]):
                rc = c2s.main()
            self.assertEqual(rc, 0)
            self.assertEqual(gm.call_count, 0)

            # 2) COLMAP dataset with only images_4/ or images_8/ must be discovered cleanly
            for sub in ("images_4", "images_8"):
                ds_sub = Path(td) / f"colmap_{sub}"
                out_sub = Path(td) / f"out_{sub}"
                (ds_sub / "sparse" / "0").mkdir(parents=True)
                _write_solid_rgb(ds_sub / sub / "cam0" / "v0.png", 24, 24, (180, 120, 90))
                mask_dir = am.generate_birefnet_masks(
                    ds_sub, out_sub, mode="on",
                    predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
                )
                assert mask_dir is not None
                self.assertTrue((mask_dir / "cam0" / "v0.png").is_file())

            # 3) Explicit mode='on' raises when no images are discovered
            empty_ds = Path(td) / "empty"
            empty_ds.mkdir()
            with self.assertRaises(RuntimeError):
                am.generate_birefnet_masks(empty_ds, Path(td) / "out_empty", mode="on")
            self.assertIsNone(am.generate_birefnet_masks(empty_ds, Path(td) / "out_empty", mode="auto"))

            # 4) Extensionless transforms.json frames resolve .tiff and uppercase .JPG case-insensitively
            ds_ext = Path(td) / "tf_ext"
            out_ext = Path(td) / "out_ext"
            _write_solid_rgb(ds_ext / "images" / "frame_a.tiff", 24, 24, (100, 120, 140))
            _write_solid_rgb(ds_ext / "images" / "FRAME_B.JPG", 24, 24, (140, 120, 100))
            (ds_ext / "transforms.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [
                    {"file_path": "images/frame_a", "transform_matrix": np.eye(4).tolist()},
                    {"file_path": "images/frame_b", "transform_matrix": np.eye(4).tolist()},
                ],
            }))
            mask_dir_ext = am.generate_birefnet_masks(
                ds_ext, out_ext, mode="on",
                predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
            )
            assert mask_dir_ext is not None
            self.assertTrue((mask_dir_ext / "images" / "frame_a.png").is_file())
            self.assertTrue((mask_dir_ext / "images" / "frame_b.png").is_file())

    def test_explicit_json_selection_colmap_webp_and_coreml_output_kind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Explicit transforms.json overrides sibling transforms_train.json
            ds = Path(td) / "multi_tf"
            out = Path(td) / "out_tf"
            _write_solid_rgb(ds / "images" / "selected.png", 24, 24, (100, 100, 100))
            _write_solid_rgb(ds / "images" / "other_train.png", 24, 24, (120, 120, 120))
            (ds / "transforms.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/selected.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            (ds / "transforms_train.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/other_train.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            mask_dir = am.generate_birefnet_masks(
                ds / "transforms.json", out, mode="on",
                predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
            )
            assert mask_dir is not None
            self.assertTrue((mask_dir / "images" / "selected.png").is_file())
            self.assertFalse((mask_dir / "images" / "other_train.png").exists())

            # 2) COLMAP images/ mixing .png and .webp discovers both
            col = Path(td) / "colmap_webp"
            out_w = Path(td) / "out_w"
            (col / "sparse" / "0").mkdir(parents=True)
            _write_solid_rgb(col / "images" / "a.png", 24, 24, (100, 120, 140))
            _write_solid_rgb(col / "images" / "b.webp", 24, 24, (140, 120, 100))
            md_w = am.generate_birefnet_masks(
                col, out_w, mode="on",
                predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
            )
            assert md_w is not None
            self.assertTrue((md_w / "a.png").is_file())
            self.assertTrue((md_w / "b.png").is_file())

            # 3) CoreML output_kind='logits' applies sigmoid even when values lie inside [0, 1]
            class _FakeSpec:
                class _InDesc:
                    name = "image"
                    class _Type:
                        def HasField(self, k: str) -> bool:
                            return k == "imageType"
                        class _ImgType:
                            width = 16
                            height = 16
                        imageType = _ImgType()
                    type = _Type()
                class _OutDesc:
                    name = "mask"
                class description:
                    input = None
                    output = None
                def __init__(self) -> None:
                    self.description.input = [self._InDesc()]
                    self.description.output = [self._OutDesc()]

            class _FakeMLModel:
                def __init__(self, path: str, compute_units=None) -> None:
                    pass
                def get_spec(self):
                    return _FakeSpec()
                def predict(self, feed):
                    return {"mask": np.full((1, 1, 16, 16), 0.2, dtype=np.float32)}

            class _FakeCT:
                class ComputeUnit:
                    ALL = 0
                class models:
                    MLModel = _FakeMLModel

            with mock.patch.dict(sys.modules, {"coremltools": _FakeCT}):
                logits_out = am.run_birefnet_coreml([col / "images" / "a.png"], Path("/fake.mlpackage"), output_kind="logits")
                probs_out = am.run_birefnet_coreml([col / "images" / "a.png"], Path("/fake.mlpackage"), output_kind="probs")
            self.assertGreater(float(logits_out[0].mean()), 0.54)  # sigmoid(0.2) ≈ 0.5498 -> foreground!
            self.assertAlmostEqual(float(probs_out[0].mean()), 0.2, places=5)  # raw prob 0.2 -> background!

            # 4) Directory with valid COLMAP sparse/0 + subset transforms.json prefers COLMAP
            dual = Path(td) / "colmap_and_tf"
            out_dual = Path(td) / "out_dual"
            (dual / "sparse" / "0").mkdir(parents=True)
            (dual / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 24 24 20 20 12 12\n")
            (dual / "sparse" / "0" / "images.txt").write_text(
                "1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 1 0 0 1 b.png\n\n"
            )
            _write_solid_rgb(dual / "images" / "a.png", 24, 24, (100, 120, 140))
            _write_solid_rgb(dual / "images" / "b.png", 24, 24, (140, 120, 100))
            (dual / "transforms.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/a.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            md_dual = am.generate_birefnet_masks(
                dual, out_dual, mode="on",
                predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
            )
            assert md_dual is not None
            self.assertTrue((md_dual / "a.png").is_file())
            self.assertTrue((md_dual / "b.png").is_file())

            # 5) COLMAP images/ with colliding stems (a.jpg + a.png) produces 2 distinct masks
            col_dup = Path(td) / "colmap_dup"
            out_dup = Path(td) / "out_dup"
            (col_dup / "sparse" / "0").mkdir(parents=True)
            (col_dup / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 24 24 20 20 12 12\n")
            (col_dup / "sparse" / "0" / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.jpg\n\n")
            _write_solid_rgb(col_dup / "images" / "a.jpg", 24, 24, (200, 100, 100))
            _write_solid_rgb(col_dup / "images" / "a.png", 24, 24, (100, 200, 100))
            md_dup = am.generate_birefnet_masks(
                col_dup, out_dup, mode="on",
                predict_fn=lambda ps: [
                    np.full((24, 24), 0.9 if p.suffix == ".jpg" else 0.1, dtype=np.float32) for p in ps
                ],
            )
            assert md_dup is not None
            manifest_dup = json.loads((md_dup / ".birefnet_cache_manifest.json").read_text())
            k_jpg = str((col_dup / "images" / "a.jpg").resolve())
            k_png = str((col_dup / "images" / "a.png").resolve())
            self.assertNotEqual(manifest_dup["mask_map"][k_jpg], manifest_dup["mask_map"][k_png])
            self.assertEqual(int(np.asarray(Image.open(md_dup / manifest_dup["mask_map"][k_jpg])).mean()), 255)
            self.assertEqual(int(np.asarray(Image.open(md_dup / manifest_dup["mask_map"][k_png])).mean()), 0)

            # 6) transforms.json + transforms_test.json (without transforms_train.json) uses transforms.json
            ds_notrain = Path(td) / "tf_no_train"
            out_notrain = Path(td) / "out_no_train"
            _write_solid_rgb(ds_notrain / "images" / "main_view.png", 24, 24, (100, 120, 140))
            _write_solid_rgb(ds_notrain / "images" / "orphan_test.png", 24, 24, (140, 120, 100))
            (ds_notrain / "transforms.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/main_view.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            (ds_notrain / "transforms_test.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/orphan_test.png", "transform_matrix": np.eye(4).tolist()}],
            }))
            md_notrain = am.generate_birefnet_masks(
                ds_notrain, out_notrain, mode="on",
                predict_fn=lambda ps: [np.full((24, 24), 0.9, dtype=np.float32) for _ in ps],
            )
            assert md_notrain is not None
            self.assertTrue((md_notrain / "images" / "main_view.png").is_file())
            self.assertFalse((md_notrain / "images" / "orphan_test.png").exists())

    def test_vision_backend_cache_invalidation_and_cli_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "scene"
            out = Path(td) / "out"
            _write_solid_rgb(ds / "images" / "v0.png", 24, 24, (120, 140, 160))
            (ds / "transforms.json").write_text(json.dumps({
                "w": 24, "h": 24, "fl_x": 20.0, "fl_y": 20.0,
                "frames": [{"file_path": "images/v0.png", "transform_matrix": np.eye(4).tolist()}],
            }))

            # 1) Invalid backend rejected
            with self.assertRaises(ValueError):
                am.generate_birefnet_masks(ds, out, mode="on", backend="unknown")

            # 2) backend="vision" stores vision config with zeroed BiRefNet-only fields
            with mock.patch.object(am, "iter_apple_vision", return_value=iter([np.full((24, 24), 0.9, dtype=np.float32)])) as iv:
                md = am.generate_birefnet_masks(ds, out, mode="on", backend="vision", resolution=1024)
            self.assertEqual(iv.call_count, 1)
            assert md is not None
            manifest_v = json.loads((md / ".birefnet_cache_manifest.json").read_text())
            self.assertEqual(manifest_v["config"]["backend"], "vision")
            self.assertEqual(manifest_v["config"]["resolution"], 0)
            self.assertEqual(manifest_v["config"]["model_id"], "")

            # Changing BiRefNet resolution does NOT invalidate Vision cache
            with mock.patch.object(am, "iter_apple_vision") as iv2:
                am.generate_birefnet_masks(ds, out, mode="on", backend="vision", resolution=2048)
            self.assertEqual(iv2.call_count, 0)

            # Switching back to backend="birefnet" DOES invalidate Vision cache
            with mock.patch.object(am, "iter_birefnet_mps", return_value=iter([np.full((24, 24), 0.1, dtype=np.float32)])) as imps:
                am.generate_birefnet_masks(ds, out, mode="on", backend="birefnet", resolution=1024)
            self.assertEqual(imps.call_count, 1)
            manifest_b = json.loads((md / ".birefnet_cache_manifest.json").read_text())
            self.assertEqual(manifest_b["config"]["backend"], "mps")
            self.assertEqual(manifest_b["config"]["resolution"], 1024)

            # 3) capture_to_splat.py forwards default 'birefnet' and explicit 'vision'
            seen_backends: list[str] = []

            def fake_gen(*args, **kwargs):
                seen_backends.append(kwargs.get("backend", ""))
                return out / "_birefnet_masks"

            with mock.patch.object(am, "generate_birefnet_masks", side_effect=fake_gen), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "on",
                 ]):
                self.assertEqual(c2s.main(), 0)
            with mock.patch.object(am, "generate_birefnet_masks", side_effect=fake_gen), \
                 mock.patch.object(sys, "argv", [
                     "capture_to_splat.py", str(ds), "-o", str(out),
                     "--prepare-only", "--mono-depth", "off", "--auto-mask", "on",
                     "--mask-backend", "vision",
                 ]):
                self.assertEqual(c2s.main(), 0)
            self.assertEqual(seen_backends, ["birefnet", "vision"])

    def test_apple_vision_binary_end_to_end(self) -> None:
        vision_bin = am._find_vision_mask_binary()
        if vision_bin is None:
            self.skipTest("instantgs-vision-mask not built")
        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "obj.png"
            arr = np.full((128, 128, 3), 240, dtype=np.uint8)
            arr[36:92, 42:86] = (40, 80, 180)
            Image.fromarray(arr, mode="RGB").save(img_p)
            mattes = list(am.iter_apple_vision([img_p], vision_bin=vision_bin))
            self.assertEqual(len(mattes), 1)
            m = mattes[0]
            self.assertEqual(m.dtype, np.float32)
            self.assertEqual(m.ndim, 2)
            self.assertGreater(m.shape[0], 0)
            self.assertGreater(m.shape[1], 0)
            self.assertGreaterEqual(float(m.min()), 0.0)
            self.assertLessEqual(float(m.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
