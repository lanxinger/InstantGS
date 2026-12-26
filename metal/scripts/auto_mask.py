#!/usr/bin/env python3
"""BiRefNet foreground auto-masking for Apple Silicon (MPS & CoreML).

Generates binary 0/255 (or optional soft 8-bit grayscale) PNG masks under
`<out_dir>/_birefnet_masks/` with a content-hashed `.birefnet_cache_manifest.json`
mapping canonical source image paths to collision-safe relative mask filenames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


DEFAULT_BIREFNET_MODEL = "ZhengPeng7/BiRefNet"
VALID_MASK_BACKENDS = ("birefnet", "vision")
BIREFNET_PRESETS: dict[str, str] = {
    "general": "ZhengPeng7/BiRefNet",
    "lite": "ZhengPeng7/BiRefNet_lite",
    "hr": "ZhengPeng7/BiRefNet_HR",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def snap_resolution(res: int) -> int:
    """Rounds resolution to a positive multiple of 32 for BiRefNet backbones."""
    return max(64, int(round(int(res) / 32.0)) * 32)


def preprocess_image_for_birefnet(
    img_path: Path,
    resolution: int = 1024,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Resizes RGB image to (res, res) and applies ImageNet normalization.

    Returns (chw_float32 [3, res, res], (orig_w, orig_h)).
    """
    res = snap_resolution(resolution)
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize((res, res), resample=Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)
    return chw, (orig_w, orig_h)


def morph_filter_u8(mask: np.ndarray, radius: int, op: str) -> np.ndarray:
    """Applies separable 1D box dilation or erosion to a 2D uint8 array."""
    r = int(radius)
    arr = np.ascontiguousarray(mask, dtype=np.uint8)
    if r <= 0:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask array, got shape {arr.shape}")
    k = 2 * r + 1
    if op == "dilate":
        reduce_fn = np.max
    elif op == "erode":
        reduce_fn = np.min
    else:
        raise ValueError(f"Unknown morphological op: {op!r}")

    # Horizontal pass
    pad_h = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    win_h = sliding_window_view(pad_h, k, axis=1)
    tmp = reduce_fn(win_h, axis=-1)

    # Vertical pass
    pad_v = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    win_v = sliding_window_view(pad_v, k, axis=0)
    out = reduce_fn(win_v, axis=-1)
    return np.ascontiguousarray(out, dtype=np.uint8)


def postprocess_matte(
    matte: np.ndarray,
    orig_w: int,
    orig_h: int,
    threshold: float = 0.5,
    dilate_px: int = 0,
    erode_px: int = 0,
    invert: bool = False,
    soft: bool = False,
) -> np.ndarray:
    """Resizes a [0, 1] probability matte to (orig_w, orig_h) and produces a uint8 mask."""
    arr = np.asarray(matte, dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.squeeze()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability matte, got shape {arr.shape}")
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, 1.0)

    if arr.shape != (orig_h, orig_w):
        pil_m = Image.fromarray(arr, mode="F").resize((orig_w, orig_h), resample=Image.BILINEAR)
        resized = np.asarray(pil_m, dtype=np.float32)
        resized = np.clip(resized, 0.0, 1.0)
    else:
        resized = arr

    if soft:
        mask = np.clip(np.rint(resized * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        mask = np.where(resized >= float(threshold), 255, 0).astype(np.uint8)

    if int(dilate_px) > 0:
        mask = morph_filter_u8(mask, int(dilate_px), "dilate")
    if int(erode_px) > 0:
        mask = morph_filter_u8(mask, int(erode_px), "erode")
    if invert:
        mask = (255 - mask).astype(np.uint8)
    return np.ascontiguousarray(mask, dtype=np.uint8)


def _extract_birefnet_logits(output):
    """Defensively extracts the final prediction tensor from BiRefNet HF outputs."""
    if isinstance(output, (list, tuple)):
        return output[-1]
    if isinstance(output, dict):
        if "logits" in output:
            return output["logits"]
        return next(iter(output.values()))
    return output


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def iter_birefnet_mps(
    image_paths: list[Path],
    model_id: str = DEFAULT_BIREFNET_MODEL,
    resolution: int = 1024,
    batch_size: int = 2,
) -> Iterator[np.ndarray]:
    """Yields BiRefNet probability mattes one image at a time (bounded memory)."""
    try:
        import torch
        from transformers import AutoModelForImageSegmentation  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "BiRefNet dependencies not installed. Install via:\n"
            "  pip install transformers timm einops kornia"
        ) from exc

    res = snap_resolution(resolution)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[auto_mask] Loading BiRefNet ({model_id}, {res}x{res}) on {device}...")
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True).to(device)
    model.eval()

    bs = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(image_paths), bs):
            chunk = image_paths[start : start + bs]
            batch_list = [preprocess_image_for_birefnet(p, resolution=res)[0] for p in chunk]
            inp = torch.from_numpy(np.stack(batch_list, axis=0)).to(device)
            try:
                if device.type == "mps":
                    with torch.autocast(device_type="mps", dtype=torch.float16):
                        logits = _extract_birefnet_logits(model(inp))
                else:
                    logits = _extract_birefnet_logits(model(inp))
            except RuntimeError:
                logits = _extract_birefnet_logits(model(inp.float()))
            probs = logits.float().sigmoid().detach().cpu().numpy()
            del inp, logits
            if probs.ndim == 4 and probs.shape[1] == 1:
                probs = probs[:, 0]
            elif probs.ndim == 2:
                probs = probs[None, ...]
            if probs.shape[0] != len(chunk):
                raise RuntimeError(f"Unexpected BiRefNet batch output shape {probs.shape} for {len(chunk)} images")
            for j in range(len(chunk)):
                yield np.ascontiguousarray(probs[j], dtype=np.float32)
            del probs


def run_birefnet_mps(
    image_paths: list[Path],
    model_id: str = DEFAULT_BIREFNET_MODEL,
    resolution: int = 1024,
    batch_size: int = 2,
) -> list[np.ndarray]:
    """Runs BiRefNet Hugging Face PyTorch inference on Apple Silicon MPS (with CPU fallback)."""
    return list(iter_birefnet_mps(image_paths, model_id=model_id, resolution=resolution, batch_size=batch_size))


def iter_birefnet_coreml(
    image_paths: list[Path],
    coreml_path: Path,
    resolution: int = 1024,
    output_kind: str = "logits",
) -> Iterator[np.ndarray]:
    """Yields BiRefNet CoreML probability mattes one image at a time (bounded memory).

    Args:
        output_kind: Explicit model output contract: "logits" (default, applies sigmoid)
            or "probs" (already in [0, 1]).
    """
    if output_kind not in ("logits", "probs"):
        raise ValueError(f"coreml output_kind must be 'logits' or 'probs', got {output_kind!r}")
    try:
        import coremltools as ct  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "coremltools is required for --mask-coreml. Install via:\n"
            "  pip install coremltools"
        ) from exc

    model = ct.models.MLModel(str(coreml_path), compute_units=ct.ComputeUnit.ALL)
    spec = model.get_spec()
    in_desc = spec.description.input[0]
    in_name = in_desc.name
    out_name = spec.description.output[0].name
    is_image_input = in_desc.type.HasField("imageType")

    in_w = snap_resolution(resolution)
    in_h = in_w
    if is_image_input:
        in_w = int(in_desc.type.imageType.width)
        in_h = int(in_desc.type.imageType.height)
    elif in_desc.type.HasField("multiArrayType"):
        shape = list(in_desc.type.multiArrayType.shape)
        if len(shape) == 4 and shape[2] > 0 and shape[3] > 0:
            in_h, in_w = int(shape[2]), int(shape[3])

    for p in image_paths:
        if is_image_input:
            with Image.open(p) as im:
                feed = im.convert("RGB").resize((in_w, in_h), resample=Image.BILINEAR)
        else:
            chw, _ = preprocess_image_for_birefnet(p, resolution=in_w)
            if chw.shape[1] != in_h or chw.shape[2] != in_w:
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB").resize((in_w, in_h), resample=Image.BILINEAR), dtype=np.float32) / 255.0
                chw = np.ascontiguousarray(((arr - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1), dtype=np.float32)
            feed = chw[None, ...]
        pred = model.predict({in_name: feed})
        raw = np.asarray(pred[out_name], dtype=np.float32).squeeze()
        if raw.ndim != 2:
            raise RuntimeError(f"Unexpected CoreML BiRefNet output shape: {raw.shape}")
        if output_kind == "logits":
            raw = _sigmoid_np(raw)
        raw = np.clip(np.where(np.isfinite(raw), raw, 0.0), 0.0, 1.0).astype(np.float32)
        yield np.ascontiguousarray(raw)


def run_birefnet_coreml(
    image_paths: list[Path],
    coreml_path: Path,
    resolution: int = 1024,
    output_kind: str = "logits",
) -> list[np.ndarray]:
    """Runs BiRefNet inference through a CoreML .mlpackage / .mlmodelc."""
    return list(iter_birefnet_coreml(image_paths, coreml_path=coreml_path, resolution=resolution, output_kind=output_kind))


def _import_c2s_helpers():
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import capture_to_splat as c2s

    return (
        c2s._discover_dataset_images,
        c2s._file_signature,
        c2s._coreml_signature,
        c2s._write_cache_manifest,
    )


def _resolve_case_insensitive_image(base_dir: Path, raw_fp: str) -> Optional[Path]:
    """Mirrors colmap_loader.mm resolve_file_case_insensitive(..., allow_stem_fallback=true)."""
    raw_p = Path(raw_fp)
    direct = raw_p if raw_p.is_absolute() else (base_dir / raw_p)
    if direct.is_file():
        return direct
    if raw_p.is_absolute():
        search_dir = raw_p.parent
        want_name = raw_p.name.lower()
        want_stem = raw_p.stem.lower()
    else:
        rel_dir = raw_p.parent
        search_dir = base_dir if str(rel_dir) in ("", ".") else (base_dir / rel_dir)
        want_name = raw_p.name.lower()
        want_stem = raw_p.stem.lower()
    if not search_dir.is_dir():
        return None
    supported_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
    entries = sorted((e for e in search_dir.iterdir() if e.is_file()), key=lambda x: x.name)
    for e in entries:
        if e.name.lower() == want_name:
            return e
    for e in entries:
        if e.stem.lower() == want_stem and e.suffix.lower() in supported_exts:
            return e
    return None


def _has_sparse_colmap(root: Path) -> bool:
    """Mirrors colmap_loader.mm has_sparse_colmap() precedence."""
    for d in (root / "sparse" / "0", root / "sparse"):
        if (d / "images.bin").is_file() and (d / "cameras.bin").is_file():
            return True
        if (d / "images.txt").is_file() and (d / "cameras.txt").is_file():
            return True
    return False


def _discover_colmap_images(base_dir: Path) -> list[tuple[str, Path]]:
    supported_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
    for cand_name in ("images", "images_2", "images_4", "images_8"):
        img_dir = base_dir / cand_name
        if img_dir.is_dir():
            results: list[tuple[str, Path]] = []
            seen_keys: set[str] = set()
            for p in sorted(img_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in supported_exts:
                    rel = p.relative_to(img_dir).with_suffix("").as_posix()
                    if rel in seen_keys:
                        digest = hashlib.sha256(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
                        rel = f"{rel}_{digest}"
                    seen_keys.add(rel)
                    results.append((rel, p))
            if results:
                return results
    return []


def _discover_mask_dataset_images(dataset_path: Path, fallback_discover) -> list[tuple[str, Path]]:
    """Discovers the union of all images loaded by colmap_loader.mm (matching load_scene precedence)."""
    explicit_json = dataset_path.is_file() and dataset_path.suffix.lower() == ".json"
    if explicit_json:
        base_dir = dataset_path.parent
        tf_files = [dataset_path]
    else:
        base_dir = dataset_path
        # Match load_scene() precedence: directory inputs prefer valid sparse COLMAP over transforms*.json.
        if _has_sparse_colmap(base_dir):
            colmap_imgs = _discover_colmap_images(base_dir)
            if colmap_imgs:
                return colmap_imgs
        if (base_dir / "transforms_train.json").is_file():
            tf_files = [base_dir / "transforms_train.json"]
            if (base_dir / "transforms_test.json").is_file():
                tf_files.append(base_dir / "transforms_test.json")
        elif (base_dir / "transforms.json").is_file():
            tf_files = [base_dir / "transforms.json"]
        else:
            tf_files = []

    if tf_files:
        ds_abs = os.path.normpath(os.path.abspath(str(base_dir)))
        results: list[tuple[str, Path]] = []
        seen_paths: set[Path] = set()
        seen_keys: set[str] = set()
        for tf_path in tf_files:
            tf = json.loads(tf_path.read_text())
            for f in tf.get("frames", []):
                fp = f.get("file_path", "")
                if not fp:
                    continue
                raw_p = Path(fp)
                if raw_p.is_absolute():
                    logical_p = Path(os.path.normpath(os.path.abspath(str(raw_p))))
                else:
                    logical_p = Path(os.path.normpath(os.path.join(ds_abs, fp)))
                p = _resolve_case_insensitive_image(base_dir, fp)
                if p is None:
                    continue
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

    colmap_imgs = _discover_colmap_images(base_dir)
    if colmap_imgs:
        return colmap_imgs
    return fallback_discover(base_dir)


def _find_vision_mask_binary(explicit: Optional[Path] = None) -> Optional[Path]:
    """Locates the native macOS `instantgs-vision-mask` CLI helper."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("PLINTH_VISION_MASK_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    script_dir = Path(__file__).resolve().parent
    candidates.extend([
        script_dir.parent.parent / "build" / "instantgs-vision-mask",
        script_dir.parent / "MacOS" / "instantgs-vision-mask",
    ])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    which_bin = shutil.which("instantgs-vision-mask")
    return Path(which_bin) if which_bin else None


def iter_apple_vision(
    image_paths: list[Path],
    vision_bin: Optional[Path] = None,
) -> Iterator[np.ndarray]:
    """Runs Apple Vision foreground masking via `instantgs-vision-mask` in one batch."""
    if not image_paths:
        return
    exe = _find_vision_mask_binary(vision_bin)
    if exe is None:
        raise RuntimeError(
            "Apple Vision masking requires macOS with built `instantgs-vision-mask` "
            "(set PLINTH_VISION_MASK_BIN or build target `instantgs-vision-mask`)."
        )
    with tempfile.TemporaryDirectory(prefix="plinth_vision_mask_") as td:
        td_p = Path(td)
        list_path = td_p / "inputs.txt"
        out_dir = td_p / "mattes"
        list_path.write_text("\n".join(str(p.resolve()) for p in image_paths) + "\n", encoding="utf-8")
        print(f"[auto_mask] Running Apple Vision foreground masking on {len(image_paths)} image(s)...")
        proc = subprocess.run(
            [str(exe), "--input-list", str(list_path), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
        )
        if proc.stderr:
            for line in proc.stderr.splitlines():
                if line.strip():
                    print(line, file=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(
                f"instantgs-vision-mask failed with exit code {proc.returncode}"
                + (f": {proc.stderr.strip()}" if proc.stderr.strip() else "")
            )
        for idx in range(len(image_paths)):
            f32_path = out_dir / f"{idx:06d}.f32"
            if not f32_path.is_file():
                raise RuntimeError(f"instantgs-vision-mask did not produce output matte {f32_path.name}")
            raw = f32_path.read_bytes()
            if len(raw) < 8:
                raise RuntimeError(f"Corrupt Apple Vision matte file: {f32_path.name}")
            w, h = struct.unpack_from("<II", raw, 0)
            expected = 8 + int(w) * int(h) * 4
            if w == 0 or h == 0 or len(raw) != expected:
                raise RuntimeError(
                    f"Corrupt Apple Vision matte dimensions ({w}x{h}, {len(raw)} bytes) in {f32_path.name}"
                )
            arr = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((int(h), int(w))).copy()
            yield arr


def generate_birefnet_masks(
    dataset_dir: Path,
    out_dir: Path,
    mode: str = "on",
    backend: str = "birefnet",
    model_id: str = DEFAULT_BIREFNET_MODEL,
    coreml_path: Optional[Path] = None,
    coreml_output: str = "logits",
    vision_bin: Optional[Path] = None,
    resolution: int = 1024,
    batch_size: int = 2,
    threshold: float = 0.5,
    dilate_px: int = 0,
    erode_px: int = 0,
    invert: bool = False,
    soft: bool = False,
    predict_fn: Optional[Callable[[list[Path]], Iterable[np.ndarray]]] = None,
) -> Optional[Path]:
    """Generates foreground PNG masks (BiRefNet default or Apple Vision) with content-hashed caching.

    Returns the `_birefnet_masks` directory path on success, or None when skipped/auto-unavailable.
    """
    if mode == "off":
        return None
    if backend not in VALID_MASK_BACKENDS:
        raise ValueError(f"Unsupported mask backend {backend!r}; expected one of {VALID_MASK_BACKENDS}")

    backend_label = "Apple Vision" if backend == "vision" else "BiRefNet"
    discover_images, file_sig, coreml_sig, write_manifest = _import_c2s_helpers()
    image_paths: list[tuple[str, Path]] = _discover_mask_dataset_images(dataset_dir, discover_images)
    if not image_paths:
        msg = f"No images discovered for {backend_label} masking in {dataset_dir}"
        if mode == "on":
            raise RuntimeError(msg)
        print(f"[auto_mask] {msg}; continuing without auto-masks.")
        return None

    mask_dir = out_dir / "_birefnet_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = mask_dir / ".birefnet_cache_manifest.json"

    res_snapped = snap_resolution(resolution)
    if predict_fn is not None:
        backend_kind = "custom"
    elif backend == "vision":
        backend_kind = "vision"
    elif coreml_path is not None:
        backend_kind = "coreml"
    else:
        backend_kind = "mps"
    cfg_key: dict[str, object] = {
        "backend": backend_kind,
        "model_id": model_id if backend_kind not in ("coreml", "vision") else "",
        "coreml": coreml_sig(coreml_path) if (backend_kind == "coreml" and coreml_path is not None and coreml_path.exists()) else None,
        "coreml_output": coreml_output if backend_kind == "coreml" else "",
        "resolution": 0 if backend_kind == "vision" else res_snapped,
        "threshold": round(float(threshold), 6),
        "dilate_px": int(dilate_px),
        "erode_px": int(erode_px),
        "invert": bool(invert),
        "soft": bool(soft),
    }

    prev_frames: dict[str, object] = {}
    prev_mask_map: dict[str, object] = {}
    config_matches = False
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text())
            if loaded.get("version") == 1 and loaded.get("config") == cfg_key and isinstance(loaded.get("frames"), dict):
                prev_frames = loaded["frames"]
                if isinstance(loaded.get("mask_map"), dict):
                    prev_mask_map = loaded["mask_map"]
                config_matches = True
        except Exception:
            prev_frames = {}
            prev_mask_map = {}
            config_matches = False

    if not config_matches:
        # Invalidate manifest before removing or replacing any cached PNG so an interrupted run
        # can never leave old config metadata pointing at newly written masks.
        manifest_path.unlink(missing_ok=True)
        for stale in list(mask_dir.rglob("*.png")):
            stale.unlink(missing_ok=True)

    current_sigs: dict[str, dict[str, object]] = {}
    current_canon: dict[str, str] = {}
    missing: list[tuple[str, Path]] = []
    valid_keys: set[str] = set()
    for rel_stem, img_p in image_paths:
        valid_keys.add(rel_stem)
        sig = file_sig(img_p)
        current_sigs[rel_stem] = sig
        current_canon[rel_stem] = str(img_p.resolve())
        dst = mask_dir / f"{rel_stem}.png"
        if config_matches and prev_frames.get(rel_stem) == sig and dst.is_file():
            continue
        dst.unlink(missing_ok=True)
        missing.append((rel_stem, img_p))

    removed_orphan = False
    for existing in list(mask_dir.rglob("*.png")):
        rel_key = existing.relative_to(mask_dir).with_suffix("").as_posix()
        if rel_key not in valid_keys:
            existing.unlink(missing_ok=True)
            removed_orphan = True

    def _build_mask_map() -> dict[str, str]:
        return {
            current_canon[rel_stem]: f"{rel_stem}.png"
            for rel_stem, _ in image_paths
            if (mask_dir / f"{rel_stem}.png").is_file()
        }

    def _commit_manifest() -> None:
        recorded = {
            rel_stem: current_sigs[rel_stem]
            for rel_stem, _ in image_paths
            if (mask_dir / f"{rel_stem}.png").is_file()
        }
        write_manifest(
            manifest_path,
            {"version": 1, "config": cfg_key, "frames": recorded, "mask_map": _build_mask_map()},
        )

    if not missing:
        if removed_orphan or prev_mask_map != _build_mask_map():
            _commit_manifest()
        print(f"[auto_mask] Reusing {len(image_paths)} cached {backend_label} masks in {mask_dir}")
        return mask_dir

    # Invalidate any existing manifest prior to writing replacement masks so partial/cancelled
    # runs cannot poison subsequent cache hits.
    manifest_path.unlink(missing_ok=True)

    missing_paths = [p for _, p in missing]
    zero_count = 0
    written_count = 0
    try:
        if predict_fn is not None:
            matte_iter: Iterable[np.ndarray] = predict_fn(missing_paths)
        elif backend == "vision":
            matte_iter = iter_apple_vision(missing_paths, vision_bin=vision_bin)
        elif coreml_path is not None:
            if not coreml_path.exists():
                raise FileNotFoundError(f"BiRefNet CoreML package not found: {coreml_path}")
            matte_iter = iter_birefnet_coreml(
                missing_paths,
                coreml_path,
                resolution=res_snapped,
                output_kind=coreml_output,
            )
        else:
            matte_iter = iter_birefnet_mps(
                missing_paths,
                model_id=model_id,
                resolution=res_snapped,
                batch_size=batch_size,
            )

        # Stream mattes directly to disk so memory stays bounded to a single batch.
        it = iter(matte_iter)
        for rel_stem, img_p in missing:
            try:
                raw_matte = next(it)
            except StopIteration:
                raise RuntimeError(
                    f"{backend_label} backend returned {written_count} mattes for {len(missing)} images"
                )
            with Image.open(img_p) as im:
                orig_w, orig_h = im.size
            mask_u8 = postprocess_matte(
                raw_matte,
                orig_w=orig_w,
                orig_h=orig_h,
                threshold=threshold,
                dilate_px=dilate_px,
                erode_px=erode_px,
                invert=invert,
                soft=soft,
            )
            valid_px = int(np.count_nonzero(mask_u8 > 127))
            if valid_px == 0:
                zero_count += 1
                print(f"[auto_mask] WARNING: {rel_stem} produced 0 foreground pixels (threshold={threshold})")
            dst = mask_dir / f"{rel_stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask_u8, mode="L").save(dst)
            written_count += 1
            del raw_matte, mask_u8

        # Detect excess mattes from custom backends
        try:
            next(it)
            raise RuntimeError(f"{backend_label} backend returned more than {len(missing)} mattes for {len(missing)} images")
        except StopIteration:
            pass
    except Exception as exc:
        if mode == "auto":
            print(f"[auto_mask] {backend_label} unavailable ({exc}); continuing without auto-masks.")
            return None
        raise

    _commit_manifest()
    msg = f"[auto_mask] Generated {written_count} {backend_label} masks -> {mask_dir}"
    if zero_count > 0:
        msg += f" ({zero_count} empty warning{'s' if zero_count != 1 else ''})"
    print(msg)
    return mask_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dir", type=Path, help="Dataset directory (or transforms.json file)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output root directory for _birefnet_masks/")
    ap.add_argument("--backend", choices=VALID_MASK_BACKENDS, default="birefnet",
                    help="Foreground masking backend: 'birefnet' (default) or 'vision' (fast Apple Vision)")
    ap.add_argument("--model", default=DEFAULT_BIREFNET_MODEL, help="Hugging Face model ID for BiRefNet")
    ap.add_argument("--coreml", type=Path, default=None, help="Optional path to a BiRefNet CoreML .mlpackage")
    ap.add_argument("--coreml-output", choices=("logits", "probs"), default="logits",
                    help="CoreML model output semantics: 'logits' (apply sigmoid) or 'probs' (already in [0,1])")
    ap.add_argument("--vision-bin", type=Path, default=None, help="Optional path to instantgs-vision-mask executable")
    ap.add_argument("--res", type=int, default=1024, help="Inference resolution (rounded to multiple of 32)")
    ap.add_argument("--batch-size", type=int, default=2, help="Batch size for MPS inference")
    ap.add_argument("--threshold", type=float, default=0.5, help="Binary foreground threshold in [0, 1]")
    ap.add_argument("--dilate", type=int, default=0, help="Mask dilation radius in pixels")
    ap.add_argument("--erode", type=int, default=0, help="Mask erosion radius in pixels")
    ap.add_argument("--invert", action="store_true", help="Invert generated masks")
    ap.add_argument("--soft", action="store_true", help="Save 8-bit soft alpha matte instead of binary 0/255 PNG")
    ap.add_argument("--mode", choices=("on", "auto"), default="on", help="'on' fails if unavailable; 'auto' skips cleanly")
    args = ap.parse_args()

    ds = args.dataset_dir.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    mask_dir = generate_birefnet_masks(
        dataset_dir=ds,
        out_dir=out,
        mode=args.mode,
        backend=args.backend,
        model_id=args.model,
        coreml_path=args.coreml,
        coreml_output=args.coreml_output,
        vision_bin=args.vision_bin,
        resolution=args.res,
        batch_size=args.batch_size,
        threshold=args.threshold,
        dilate_px=args.dilate,
        erode_px=args.erode,
        invert=args.invert,
        soft=args.soft,
    )
    print(f"BIREFNET_OUT_DIR={mask_dir if mask_dir is not None else ''}")
    if mask_dir is None and args.mode == "on":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
