#!/usr/bin/env python3
"""End-to-end tests for InstantGS Metal pybind11 & PyTorch MPS bindings."""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/Users/markus/.gemini/antigravity/scratch/InstantGS"
sys.path.insert(0, os.path.join(ROOT, "build/python"))

import instantgs_metal as igs


def make_orbit_camera(angle_deg: float, radius: float = 4.2, height: float = -0.3, tan_fov: float = 0.55):
    th = math.radians(angle_deg)
    pos = np.array([radius * math.sin(th), height, -radius * math.cos(th)], dtype=np.float32)
    fwd = -pos / np.linalg.norm(pos)
    up_neg = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_neg, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=1)  # c2w
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -(R.T @ pos)
    return igs.make_camera_params(w2c.T.reshape(-1), pos, tan_fov, tan_fov)


def test_numpy_and_sh_pack():
    ctx = igs.MetalContext(os.path.join(ROOT, "build/instantgs_metal.metallib"))
    rast = igs.MetalRasterizer(ctx)
    P, W, H = 64, 128, 96
    rng = np.random.default_rng(7)
    xyz = rng.uniform(-1.0, 1.0, (P, 3)).astype(np.float32)
    scales = np.full((P, 3), -1.8, dtype=np.float32)
    rots = np.zeros((P, 4), dtype=np.float32)
    rots[:, 0] = 1.0
    ops = np.full((P, 1), 1.5, dtype=np.float32)
    dc = rng.uniform(-0.8, 0.8, (P, 3)).astype(np.float32)
    rest = rng.normal(0.0, 0.1, (P, 3, 15)).astype(np.float32)

    rast.upload_gaussians(xyz, scales, rots, ops, dc, rest, sh_degree=3, compact_box_mult=0.5)
    cam = make_orbit_camera(0.0)
    img, info = rast.render(cam, W, H)
    assert img.shape == (3, H, W) and np.isfinite(img).all()
    q = rast.quantize_sh_rest()
    assert q.dtype == np.int8 and q.size == 64 * 47
    print(f"  [PASS] Test 1 (NumPy forward + GPU SH pack)  shape={img.shape}  pairs={info['total_pairs']}  q_bytes={q.size}")


def test_pytorch_mps_autograd_fd():
    assert torch.backends.mps.is_available(), "MPS must be available on Apple Silicon"
    device = torch.device("mps")
    rasterizer = igs.MetalGaussianRasterizer()

    torch.manual_seed(42)
    P, W, H = 12, 64, 48
    xyz = torch.nn.Parameter(torch.empty((P, 3), device=device).uniform_(-0.7, 0.7))
    scales = torch.nn.Parameter(torch.full((P, 3), -1.5, device=device))
    rots = torch.nn.Parameter(torch.zeros((P, 4), device=device))
    with torch.no_grad():
        rots[:, 0] = 1.0
    ops = torch.nn.Parameter(torch.full((P, 1), 0.2, device=device))
    dc = torch.nn.Parameter(torch.empty((P, 3), device=device).uniform_(-0.5, 0.5))
    rest = torch.nn.Parameter(torch.empty((P, 3, 15), device=device).normal_(0.0, 0.05))
    target = torch.empty((3, H, W), device=device).uniform_(0.1, 0.9)
    cam = make_orbit_camera(20.0)

    pred = rasterizer(xyz, scales, rots, ops, dc, rest, cam, W, H, sh_degree=3, compact_box_mult=0.5)
    assert pred.device.type == "mps" and pred.shape == (3, H, W)
    loss = F.l1_loss(pred, target)
    loss.backward()

    for name, p in [("means3D", xyz), ("scales", scales), ("rotations", rots),
                    ("opacities", ops), ("sh_dc", dc), ("sh_rest", rest)]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert p.grad.norm().item() > 0.0, f"Zero grad on {name}"

    # Finite-difference cosine check on opacities & sh_dc.
    eps = 2e-3
    for name, param in [("opacities", ops), ("sh_dc", dc)]:
        an = param.grad.detach().cpu().numpy().reshape(-1).astype(np.float64)
        fd = np.zeros_like(an)
        base_data = param.detach().clone()
        with torch.no_grad():
            for i in range(len(an)):
                p_plus = base_data.clone()
                p_plus.view(-1)[i] += eps
                p_minus = base_data.clone()
                p_minus.view(-1)[i] -= eps
                if name == "opacities":
                    lp = F.l1_loss(rasterizer(xyz, scales, rots, p_plus, dc, rest, cam, W, H, sh_degree=3, compact_box_mult=0.5), target).item()
                    lm = F.l1_loss(rasterizer(xyz, scales, rots, p_minus, dc, rest, cam, W, H, sh_degree=3, compact_box_mult=0.5), target).item()
                else:
                    lp = F.l1_loss(rasterizer(xyz, scales, rots, ops, p_plus, rest, cam, W, H, sh_degree=3, compact_box_mult=0.5), target).item()
                    lm = F.l1_loss(rasterizer(xyz, scales, rots, ops, p_minus, rest, cam, W, H, sh_degree=3, compact_box_mult=0.5), target).item()
                fd[i] = (lp - lm) / (2.0 * eps)
        cos = float(np.dot(an, fd) / (np.linalg.norm(an) * np.linalg.norm(fd)))
        assert cos > 0.999, f"FD mismatch for {name}: cos={cos}"
        print(f"  [PASS] Test 2 ({name:9s} MPS autograd FD)  cos={cos:.6f}")


def test_pytorch_mps_adam_opt():
    device = torch.device("mps")
    rasterizer = igs.MetalGaussianRasterizer()
    torch.manual_seed(9)
    P, W, H = 24, 64, 48
    cam = make_orbit_camera(0.0)

    xyz_gt = torch.empty((P, 3), device=device).uniform_(-0.9, 0.9)
    sc_gt = torch.full((P, 3), -1.5, device=device)
    rot_gt = torch.zeros((P, 4), device=device); rot_gt[:, 0] = 1.0
    op_gt = torch.full((P, 1), 2.5, device=device)
    dc_gt = torch.empty((P, 3), device=device).uniform_(-1.2, 1.2)
    rest_gt = torch.zeros((P, 3, 15), device=device)
    with torch.no_grad():
        target = rasterizer(xyz_gt, sc_gt, rot_gt, op_gt, dc_gt, rest_gt, cam, W, H, sh_degree=0, compact_box_mult=0.5).detach()

    xyz = torch.nn.Parameter(xyz_gt + torch.empty_like(xyz_gt).uniform_(-0.1, 0.1))
    sc = torch.nn.Parameter(sc_gt.clone())
    rot = torch.nn.Parameter(rot_gt.clone())
    op = torch.nn.Parameter(torch.full_like(op_gt, 0.0))
    dc = torch.nn.Parameter(torch.zeros_like(dc_gt))
    rest = torch.nn.Parameter(torch.zeros_like(rest_gt))
    opt = torch.optim.Adam([
        {"params": [xyz], "lr": 0.03},
        {"params": [sc], "lr": 0.05},
        {"params": [rot], "lr": 0.01},
        {"params": [op], "lr": 0.2},
        {"params": [dc], "lr": 0.3},
    ])

    def psnr(a, b):
        mse = F.mse_loss(a, b).item()
        return -10.0 * math.log10(mse) if mse > 0 else 99.0

    with torch.no_grad():
        init_psnr = psnr(rasterizer(xyz, sc, rot, op, dc, rest, cam, W, H, sh_degree=0, compact_box_mult=0.5), target)
    for _ in range(80):
        opt.zero_grad()
        pred = rasterizer(xyz, sc, rot, op, dc, rest, cam, W, H, sh_degree=0, compact_box_mult=0.5)
        loss = 0.8 * F.l1_loss(pred, target) + 0.2 * F.mse_loss(pred, target)
        loss.backward()
        opt.step()
    with torch.no_grad():
        final_psnr = psnr(rasterizer(xyz, sc, rot, op, dc, rest, cam, W, H, sh_degree=0, compact_box_mult=0.5), target)

    print(f"  [PASS] Test 3 (PyTorch MPS Adam, 80 steps)  init={init_psnr:.2f} dB -> final={final_psnr:.2f} dB")
    assert final_psnr > 26.0 and (final_psnr - init_psnr) > 12.0


def test_python_live_session():
    data_dir = os.path.join(ROOT, "build/colmap_test_data")
    out_dir = os.path.join(ROOT, "build/models/python_live_test")
    assert os.path.isdir(data_dir), "build/colmap_test_data missing"
    ctx = igs.MetalContext(os.path.join(ROOT, "build/instantgs_metal.metallib"))
    rast = igs.MetalRasterizer(ctx)
    session = igs.create_live_session(ctx, rast, data_dir, iterations=200, progressive=False)
    while session.step(20):
        pass
    session.save_checkpoint(out_dir)
    ply_path = os.path.join(out_dir, "point_cloud/iteration_200/point_cloud.ply")
    assert os.path.isfile(ply_path) and os.path.getsize(ply_path) > 1000
    assert session.last_loss() < 0.04 and session.gaussian_count() > 200
    print(f"  [PASS] Test 4 (Python LiveTrainSession)     iter={session.iteration()}  P={session.gaussian_count()}  loss={session.last_loss():.4f}  t={session.train_elapsed_s():.2f}s")


if __name__ == "__main__":
    print(f"InstantGS Metal Python/PyTorch MPS Test Suite (torch={torch.__version__}, mps={torch.backends.mps.is_available()})\n")
    test_numpy_and_sh_pack()
    test_pytorch_mps_autograd_fd()
    test_pytorch_mps_adam_opt()
    test_python_live_session()
    print("\nALL PYTHON/MPS TESTS PASSED.")
