#!/usr/bin/env python3
"""Pure-PyTorch MPS training script powered by InstantGS zero-copy Metal 3.1 autograd."""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import instantgs_metal as igs


def ssim_3x3_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Lightweight 3x3 separable Gaussian D-SSIM loss running purely on MPS."""
    w1d = torch.tensor([0.30780133, 0.38439734, 0.30780133], device=pred.device, dtype=pred.dtype)
    win = (w1d[:, None] * w1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    p = pred.unsqueeze(0)
    t = target.unsqueeze(0)
    mu1 = F.conv2d(p, win, padding=1, groups=3)
    mu2 = F.conv2d(t, win, padding=1, groups=3)
    s11 = F.conv2d(p * p, win, padding=1, groups=3) - mu1 * mu1
    s22 = F.conv2d(t * t, win, padding=1, groups=3) - mu2 * mu2
    s12 = F.conv2d(p * t, win, padding=1, groups=3) - mu1 * mu2
    c1, c2 = 1e-4, 9e-4
    ssim = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s11 + s22 + c2))
    return 1.0 - ssim.mean()


def make_orbit_camera(angle_deg: float, radius: float = 4.2, height: float = -0.3, tan_fov: float = 0.55):
    th = math.radians(angle_deg)
    pos = np.array([radius * math.sin(th), height, -radius * math.cos(th)], dtype=np.float32)
    fwd = -pos / np.linalg.norm(pos)
    up_neg = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_neg, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=1)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -(R.T @ pos)
    return igs.make_camera_params(w2c.T.reshape(-1), pos, tan_fov, tan_fov)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    return -10.0 * math.log10(mse) if mse > 0 else 99.0


def run_synthetic(iterations: int, lambda_dssim: float):
    assert torch.backends.mps.is_available(), "PyTorch MPS is required"
    device = torch.device("mps")
    rast = igs.MetalGaussianRasterizer()

    torch.manual_seed(7)
    P, W, H, n_views = 48, 128, 96, 6
    cams = [make_orbit_camera(i * (360.0 / n_views)) for i in range(n_views)]

    xyz_gt = torch.empty((P, 3), device=device).uniform_(-1.0, 1.0)
    sc_gt = torch.full((P, 3), math.log(0.22), device=device)
    rot_gt = torch.zeros((P, 4), device=device)
    rot_gt[:, 0] = 1.0
    op_gt = torch.full((P, 1), 2.5, device=device)
    dc_gt = torch.empty((P, 3), device=device).uniform_(-1.1, 1.1)
    rest_gt = torch.empty((P, 3, 15), device=device).normal_(0.0, 0.08)

    with torch.no_grad():
        targets = [
            rast(xyz_gt, sc_gt, rot_gt, op_gt, dc_gt, rest_gt, cam, W, H, sh_degree=3, compact_box_mult=0.5).detach()
            for cam in cams
        ]
    assert rast.last_zero_copy, "Expected zero-copy MPS path"

    xyz = torch.nn.Parameter(xyz_gt + torch.empty_like(xyz_gt).uniform_(-0.08, 0.08))
    sc = torch.nn.Parameter(sc_gt.clone())
    rot = torch.nn.Parameter(rot_gt.clone())
    op = torch.nn.Parameter(torch.full_like(op_gt, 0.3))
    dc = torch.nn.Parameter(torch.zeros_like(dc_gt))
    rest = torch.nn.Parameter(torch.zeros_like(rest_gt))

    lr_xyz_init, lr_xyz_final = 0.015, 0.002
    opt = torch.optim.Adam([
        {"params": [xyz], "lr": lr_xyz_init},
        {"params": [sc], "lr": 0.03},
        {"params": [rot], "lr": 0.01},
        {"params": [op], "lr": 0.12},
        {"params": [dc], "lr": 0.18},
        {"params": [rest], "lr": 0.025},
    ])

    t0 = time.perf_counter()
    for it in range(1, iterations + 1):
        frac = it / max(iterations, 1)
        opt.param_groups[0]["lr"] = lr_xyz_init * (lr_xyz_final / lr_xyz_init) ** frac
        v = it % n_views
        opt.zero_grad()
        pred = rast(xyz, sc, rot, op, dc, rest, cams[v], W, H, sh_degree=3, compact_box_mult=0.5)
        loss = (1.0 - lambda_dssim) * F.l1_loss(pred, targets[v]) + lambda_dssim * ssim_3x3_loss(pred, targets[v])
        loss.backward()
        opt.step()
        if it == 1 or it % max(1, iterations // 4) == 0 or it == iterations:
            print(f"[{it:4d}/{iterations}] loss={loss.item():.5f}  psnr={psnr(pred.detach(), targets[v]):.2f} dB  zero_copy={rast.last_zero_copy}")

    torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        mean_psnr = sum(
            psnr(rast(xyz, sc, rot, op, dc, rest, c, W, H, sh_degree=3, compact_box_mult=0.5), t)
            for c, t in zip(cams, targets)
        ) / n_views
    print(f"Done in {elapsed:.2f}s ({iterations / elapsed:.1f} it/s)  mean_PSNR={mean_psnr:.2f} dB  zero_copy={rast.last_zero_copy}")
    if mean_psnr < 32.0:
        raise SystemExit(f"Expected mean PSNR >= 32 dB, got {mean_psnr:.2f} dB")


def run_colmap(source_path: str, model_path: str, resolution: int, iterations: int, eval_split: bool, export_spz: str | None):
    ctx = igs.MetalContext(igs.default_metallib_path())
    rast = igs.MetalRasterizer(ctx)
    session = igs.create_live_session(
        ctx, rast, source_path, resolution=resolution, iterations=iterations, eval_split=eval_split, progressive=True
    )
    t0 = time.perf_counter()
    while session.step(20):
        it = session.iteration()
        if it % 200 == 0 or it == iterations:
            print(f"[{it:4d}/{iterations}] loss={session.last_loss():.5f}  psnr={session.last_psnr():.2f} dB  P={session.gaussian_count()}")
    session.save_checkpoint(model_path)
    if export_spz:
        session.export_spz(export_spz)
        print(f"Exported .spz to {export_spz}")
    print(f"COLMAP session finished in {time.perf_counter() - t0:.2f}s  saved -> {model_path}")


def main():
    ap = argparse.ArgumentParser(description="InstantGS Apple Silicon PyTorch MPS training script")
    ap.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic multi-view MPS optimization")
    ap.add_argument("-s", "--source_path", default="", help="COLMAP dataset path")
    ap.add_argument("-m", "--model_path", default="build/models/train_mps_out", help="Output checkpoint directory")
    ap.add_argument("-r", "--resolution", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=120)
    ap.add_argument("--lambda_dssim", type=float, default=0.2)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--export_spz", default=None)
    args = ap.parse_args()

    if args.synthetic or not args.source_path:
        run_synthetic(args.iterations, args.lambda_dssim)
    else:
        run_colmap(args.source_path, args.model_path, args.resolution, args.iterations, args.eval, args.export_spz)


if __name__ == "__main__":
    main()
