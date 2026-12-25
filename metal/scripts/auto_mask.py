#!/usr/bin/env python3
"""BiRefNet foreground auto-masking for Apple Silicon (MPS & CoreML).

Generates binary 0/255 (or optional soft 8-bit grayscale) PNG masks under
`<out_dir>/_birefnet_masks/` with a content-hashed `.birefnet_cache_manifest.json`
mapping canonical source image paths to collision-safe relative mask filenames.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


DEFAULT_BIREFNET_MODEL = "ZhengPeng7/BiRefNet"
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
    arr = np.asarray(matte, dtype=np.float32).squeeze()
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


def run_birefnet_mps(
    image_paths: list[Path],
    model_id: str = DEFAULT_BIREFNET_MODEL,
    resolution: int = 1024,
    batch_size: int = 2,
) -> list[np.ndarray]:
    """Runs BiRefNet Hugging Face PyTorch inference on Apple Silicon MPS (with CPU fallback)."""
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
    mattes: list[np.ndarray] = []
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
            if probs.ndim == 4 and probs.shape[1] == 1:
                probs = probs[:, 0]
            elif probs.ndim == 2:
                probs = probs[None, ...]
            if probs.shape[0] != len(chunk):
                raise RuntimeError(f"Unexpected BiRefNet batch output shape {probs.shape} for {len(chunk)} images")
            for j in range(len(chunk)):
                mattes.append(np.ascontiguousarray(probs[j], dtype=np.float32))
    return mattes


def run_birefnet_coreml(
    image_paths: list[Path],
    coreml_path: Path,
    resolution: int = 1024,
) -> list[np.ndarray]:
    """Runs BiRefNet inference through a CoreML .mlpackage / .mlmodelc."""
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

    mattes: list[np.ndarray] = []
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
        if float(np.nanmin(raw)) < -0.01 or float(np.nanmax(raw)) > 1.01:
            raw = _sigmoid_np(raw)
        raw = np.clip(np.where(np.isfinite(raw), raw, 0.0), 0.0, 1.0).astype(np.float32)
        mattes.append(np.ascontiguousarray(raw))
    return mattes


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


def generate_birefnet_masks(
    dataset_dir: Path,
    out_dir: Path,
    mode: str = "on",
    model_id: str = DEFAULT_BIREFNET_MODEL,
    coreml_path: Optional[Path] = None,
    resolution: int = 1024,
    batch_size: int = 2,
    threshold: float = 0.5,
    dilate_px: int = 0,
    erode_px: int = 0,
    invert: bool = False,
    soft: bool = False,
    predict_fn: Optional[Callable[[list[Path]], list[np.ndarray]]] = None,
) -> Optional[Path]:
    """Generates BiRefNet foreground PNG masks with content-hashed caching.

    Returns the `_birefnet_masks` directory path on success, or None when skipped/auto-unavailable.
    """
    if mode == "off":
        return None
    if dataset_dir.is_file() and dataset_dir.suffix.lower() == ".json":
        dataset_dir = dataset_dir.parent

    discover_images, file_sig, coreml_sig, write_manifest = _import_c2s_helpers()
    image_paths: list[tuple[str, Path]] = discover_images(dataset_dir)
    if not image_paths:
        return None

    mask_dir = out_dir / "_birefnet_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = mask_dir / ".birefnet_cache_manifest.json"

    res_snapped = snap_resolution(resolution)
    backend_kind = "custom" if predict_fn is not None else ("coreml" if coreml_path is not None else "mps")
    cfg_key: dict[str, object] = {
        "backend": backend_kind,
        "model_id": model_id if backend_kind != "coreml" else "",
        "coreml": coreml_sig(coreml_path) if (coreml_path is not None and coreml_path.exists()) else None,
        "resolution": res_snapped,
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
            import json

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
        print(f"[auto_mask] Reusing {len(image_paths)} cached BiRefNet masks in {mask_dir}")
        return mask_dir

    missing_paths = [p for _, p in missing]
    try:
        if predict_fn is not None:
            mattes = predict_fn(missing_paths)
        elif coreml_path is not None:
            if not coreml_path.exists():
                raise FileNotFoundError(f"BiRefNet CoreML package not found: {coreml_path}")
            mattes = run_birefnet_coreml(missing_paths, coreml_path, resolution=res_snapped)
        else:
            mattes = run_birefnet_mps(
                missing_paths,
                model_id=model_id,
                resolution=res_snapped,
                batch_size=batch_size,
            )
    except Exception as exc:
        if mode == "auto":
            print(f"[auto_mask] BiRefNet unavailable ({exc}); continuing without auto-masks.")
            return None
        raise

    if len(mattes) != len(missing):
        raise RuntimeError(f"BiRefNet backend returned {len(mattes)} mattes for {len(missing)} images")

    zero_count = 0
    for (rel_stem, img_p), raw_matte in zip(missing, mattes):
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

    _commit_manifest()
    msg = f"[auto_mask] Generated {len(missing)} BiRefNet masks -> {mask_dir}"
    if zero_count > 0:
        msg += f" ({zero_count} empty warning{'s' if zero_count != 1 else ''})"
    print(msg)
    return mask_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dir", type=Path, help="Dataset directory (or transforms.json file)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output root directory for _birefnet_masks/")
    ap.add_argument("--model", default=DEFAULT_BIREFNET_MODEL, help="Hugging Face model ID for BiRefNet")
    ap.add_argument("--coreml", type=Path, default=None, help="Optional path to a BiRefNet CoreML .mlpackage")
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
    if ds.is_file() and ds.suffix.lower() == ".json":
        ds = ds.parent
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    mask_dir = generate_birefnet_masks(
        dataset_dir=ds,
        out_dir=out,
        mode=args.mode,
        model_id=args.model,
        coreml_path=args.coreml,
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
