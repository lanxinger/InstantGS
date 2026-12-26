#!/usr/bin/env python3
"""Multi-scene real benchmark runner for InstantGS Apple Silicon (Metal 3.1)."""
import argparse
import json
import os
import re
import subprocess
import sys


def parse_output(text: str) -> dict:
    out = {}
    m = re.search(
        r"Loaded COLMAP scene: (\d+) train(?: views)?, (\d+) test(?: views)?, (\d+) (?:pts|SfM points)",
        text,
    )
    if m:
        out["train_views"] = int(m.group(1))
        out["test_views"] = int(m.group(2))
        out["init_points"] = int(m.group(3))
    m = re.search(r"Base resolution \(view 0\): (\d+x\d+)", text)
    if m:
        out["resolution"] = m.group(1)
    m = re.search(r"final gaussians=(\d+), peak_rss=([\d.]+) MB", text)
    if m:
        out["final_gaussians"] = int(m.group(1))
        out["peak_rss_mb"] = float(m.group(2))
    m = re.search(r"load=([\d.]+)s\s+init=([\d.]+)s\s+train=([\d.]+)s \(([\d.]+) it/s\)\s+total=([\d.]+)s", text)
    if m:
        out["load_s"] = float(m.group(1))
        out["init_s"] = float(m.group(2))
        out["train_s"] = float(m.group(3))
        out["iters_per_s"] = float(m.group(4))
        out["total_s"] = float(m.group(5))
    m = re.search(r"Train\s*:\s*PSNR=([\d.]+) dB\s+SSIM=([\d.]+)", text)
    if m:
        out["train_psnr"] = float(m.group(1))
        out["train_ssim"] = float(m.group(2))
    m = re.search(r"Test\s*:\s*PSNR=([\d.]+) dB\s+SSIM=([\d.]+)", text)
    if m:
        out["test_psnr"] = float(m.group(1))
        out["test_ssim"] = float(m.group(2))
    m = re.search(r"Quant SH\s*:\s*PSNR=([\d.]+) dB\s+SSIM=([\d.]+)\s+\(([\d.]+) MB -> ([\d.]+) MB, ([\d.]+)x\)", text)
    if m:
        out["qsh_test_psnr"] = float(m.group(1))
        out["qsh_test_ssim"] = float(m.group(2))
        out["sh_fp32_mb"] = float(m.group(3))
        out["sh_quant_mb"] = float(m.group(4))
        out["sh_ratio"] = float(m.group(5))
    return out


def format_markdown_table(rows: list[dict]) -> str:
    has_lpips = any("test_lpips" in r for r in rows)
    hdr = (
        "| Scene | Res | Iters | Final P | Train (s) | it/s | Peak RSS | "
        "Train PSNR / SSIM | Test PSNR / SSIM | "
        + ("Test LPIPS | " if has_lpips else "")
        + "Quant SH PSNR / SSIM (ratio) |"
    )
    sep = (
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        + ("---: | " if has_lpips else "")
        + "---: |"
    )
    lines = [hdr, sep]
    for r in rows:
        q = (
            f"{r.get('qsh_test_psnr', 0):.2f} / {r.get('qsh_test_ssim', 0):.4f} ({r.get('sh_ratio', 0):.2f}x)"
            if "qsh_test_psnr" in r else "n/a"
        )
        lp = f"{r['test_lpips']:.4f} | " if has_lpips and "test_lpips" in r else ("n/a | " if has_lpips else "")
        lines.append(
            f"| `{r['scene']}` | {r.get('resolution', '?')} | {r['iterations']} | "
            f"{r.get('final_gaussians', 0):,} | {r.get('train_s', 0):.2f} | "
            f"{r.get('iters_per_s', 0):.1f} | {r.get('peak_rss_mb', 0):.0f} MB | "
            f"{r.get('train_psnr', 0):.2f} / {r.get('train_ssim', 0):.4f} | "
            f"{r.get('test_psnr', 0):.2f} / {r.get('test_ssim', 0):.4f} | {lp}{q} |"
        )
    return "\n".join(lines)


def _load_ply_gaussians(ply_path: str):
    """Read a binary little-endian 3DGS PLY into float32 numpy arrays."""
    import numpy as np

    props: list[tuple[str, str]] = []
    vertex_count = 0
    is_binary_le = False
    with open(ply_path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {ply_path}")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            parts = line.split()
            if parts[:2] == ["format", "binary_little_endian"]:
                is_binary_le = True
            elif len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
                vertex_count = int(parts[2])
            elif len(parts) == 3 and parts[0] == "property":
                props.append((parts[1], parts[2]))
        if not is_binary_le:
            raise ValueError(f"Only binary_little_endian PLY is supported: {ply_path}")
        dtype_map = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4"}
        dt = np.dtype([(name, dtype_map[ptype]) for ptype, name in props])
        data = np.fromfile(f, dtype=dt, count=vertex_count)

    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    scales = np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=1).astype(np.float32)
    rots = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], axis=1).astype(np.float32)
    ops = data["opacity"].reshape(-1, 1).astype(np.float32)
    sh_dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=1).astype(np.float32)
    rest_names = [f"f_rest_{i}" for i in range(45)]
    if all(n in data.dtype.names for n in rest_names):
        sh_rest = np.stack([data[n] for n in rest_names], axis=1).reshape(vertex_count, 3, 15).astype(np.float32)
        sh_degree = 3
    else:
        sh_rest = None
        sh_degree = 0
    return xyz, scales, rots, ops, sh_dc, sh_rest, sh_degree


def _find_image_file(dataset_dir: str, stem: str, resolution: int) -> str | None:
    search_dirs = []
    if resolution in (2, 4, 8):
        cand = os.path.join(dataset_dir, f"images_{resolution}")
        if os.path.isdir(cand):
            search_dirs.append(cand)
    default_dir = os.path.join(dataset_dir, "images")
    if os.path.isdir(default_dir):
        search_dirs.append(default_dir)
    for d in search_dirs:
        for fn in os.listdir(d):
            if os.path.splitext(fn)[0] == stem:
                return os.path.join(d, fn)
    return None


def compute_lpips_on_model(model_dir: str, dataset_dir: str, resolution: int, iterations: int) -> float | None:
    """AlexNet LPIPS evaluation on held-out test views via InstantGS Metal + PyTorch MPS."""
    try:
        import lpips
        import numpy as np
        import torch
        import instantgs_metal as igs
        from PIL import Image
    except ImportError:
        return None

    ply_path = os.path.join(model_dir, f"point_cloud/iteration_{iterations}/point_cloud.ply")
    cams_path = os.path.join(model_dir, "cameras.json")
    cfg_path = os.path.join(model_dir, "config.json")
    if not (os.path.isfile(ply_path) and os.path.isfile(cams_path)):
        return None

    with open(cams_path) as f:
        cameras = json.load(f)
    if not cameras:
        return None
    compact_box_mult = 0.25
    white_bg = False
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        compact_box_mult = float(cfg.get("compact_box_mult", 0.25))
        white_bg = bool(cfg.get("white_background", False))
    bg = (1.0, 1.0, 1.0) if white_bg else (0.0, 0.0, 0.0)

    # Prefer explicit split metadata from cameras.json; fall back to every 8th sorted view.
    if all("split" in c for c in cameras):
        test_cams = [c for c in cameras if c["split"] == "test"]
    else:
        sorted_stems = sorted(c["img_name"] for c in cameras)
        test_stems = {stem for i, stem in enumerate(sorted_stems) if i % 8 == 0}
        test_cams = [c for c in cameras if c["img_name"] in test_stems]
    if not test_cams:
        return None

    xyz, scales, rots, ops, sh_dc, sh_rest, sh_degree = _load_ply_gaussians(ply_path)
    ctx = igs.MetalContext(igs.default_metallib_path())
    rast = igs.MetalRasterizer(ctx)
    rast.upload_gaussians(xyz, scales, rots, ops, sh_dc, sh_rest, sh_degree=sh_degree, compact_box_mult=compact_box_mult)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    try:
        loss_fn = lpips.LPIPS(net="alex")
    except Exception as exc:
        if "weights_only" not in str(exc):
            raise
        # PyTorch 2.6+ defaults torch.load(weights_only=True), rejecting lpips 0.1.4's bundled legacy alex.pth.
        wpath = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "alex.pth")
        loss_fn = lpips.LPIPS(net="alex", pretrained=False)
        loss_fn.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=False), strict=False)
    loss_fn = loss_fn.to(device).eval()

    scores = []
    with torch.no_grad():
        for entry in test_cams:
            img_path = _find_image_file(dataset_dir, entry["img_name"], resolution)
            if not img_path:
                continue
            W, H = int(entry["width"]), int(entry["height"])
            R = np.asarray(entry["rotation"], dtype=np.float64).reshape(3, 3)
            pos = np.asarray(entry["position"], dtype=np.float64).reshape(3)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R.T
            w2c[:3, 3] = -(R.T @ pos)
            tan_fovx = W / (2.0 * float(entry["fx"]))
            tan_fovy = H / (2.0 * float(entry["fy"]))
            cam = igs.make_camera_params(w2c.T.astype(np.float32).reshape(-1), pos.astype(np.float32), tan_fovx, tan_fovy)

            pred_np, _ = rast.render(cam, W, H, bg)
            gt_img = Image.open(img_path).convert("RGB")
            if gt_img.size != (W, H):
                gt_img = gt_img.resize((W, H), Image.Resampling.BILINEAR)
            gt_np = (np.asarray(gt_img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

            pred_t = torch.from_numpy(np.clip(pred_np, 0.0, 1.0)).unsqueeze(0).to(device) * 2.0 - 1.0
            gt_t = torch.from_numpy(gt_np).unsqueeze(0).to(device) * 2.0 - 1.0
            scores.append(float(loss_fn(pred_t, gt_t).item()))

    if not scores:
        return None
    return sum(scores) / len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/instantgs-train")
    ap.add_argument("--datasets", default="build/datasets")
    ap.add_argument("--out-dir", default="build/models/bench")
    ap.add_argument("--scenes", nargs="+", default=["truck", "train", "playroom", "drjohnson"])
    ap.add_argument("--iterations", nargs="+", type=int, default=[1000])
    ap.add_argument("--resolution", type=int, default=2)
    ap.add_argument("--lpips", action="store_true", help="Optionally compute LPIPS if lpips package is installed")
    args = ap.parse_args()

    lpips_available = False
    if args.lpips:
        try:
            import lpips  # noqa: F401
            lpips_available = True
        except ImportError:
            print("note: --lpips requested but 'lpips' is not installed (install via: uv pip install lpips torchvision); skipping LPIPS.")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for iters in args.iterations:
        for scene in args.scenes:
            src = os.path.join(args.datasets, scene)
            if not os.path.isdir(src):
                print(f"[{scene}] missing dataset at {src}; skipping.")
                continue
            model_dir = os.path.join(args.out_dir, f"{scene}_{iters}")
            cmd = [
                args.bin, "-s", src, "-m", model_dir,
                "-r", str(args.resolution),
                "--iterations", str(iters),
                "--eval",
            ]
            print(f"\n=== Running {scene} ({iters} iters, -r {args.resolution}) ===", flush=True)
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(proc.stdout, flush=True)
            if proc.returncode != 0:
                print(f"[{scene}] FAILED with exit code {proc.returncode}", file=sys.stderr)
                continue
            row = {"scene": scene, "iterations": iters, "resolution_arg": args.resolution}
            row.update(parse_output(proc.stdout))
            ply_path = os.path.join(model_dir, f"point_cloud/iteration_{iters}/point_cloud.ply")
            if os.path.isfile(ply_path):
                row["ply_mb"] = round(os.path.getsize(ply_path) / (1024 * 1024), 2)
            if lpips_available:
                val = compute_lpips_on_model(model_dir, src, args.resolution, iters)
                if val is not None:
                    row["test_lpips"] = round(val, 4)
            results.append(row)

    json_path = os.path.join(args.out_dir, "benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== Summary ===")
    print(format_markdown_table(results))
    print(f"\nSaved JSON to {json_path}")


if __name__ == "__main__":
    main()
