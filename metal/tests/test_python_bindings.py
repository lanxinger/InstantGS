#!/usr/bin/env python3
"""End-to-end tests for InstantGS Metal pybind11 & PyTorch MPS bindings."""
import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD_DIR = os.environ.get("INSTANTGS_BUILD_DIR", os.path.join(ROOT, "build"))
PY_PKG_ROOT = os.path.join(BUILD_DIR, "python")
sys.path.insert(0, PY_PKG_ROOT)

import instantgs_metal as igs

assert os.path.realpath(igs.__file__).startswith(os.path.realpath(PY_PKG_ROOT)), (
    f"Loaded instantgs_metal from unexpected location: {igs.__file__} (expected under {PY_PKG_ROOT})"
)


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
    ctx = igs.MetalContext(os.path.join(BUILD_DIR, "instantgs_metal.metallib"))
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
    data_dir = os.path.join(BUILD_DIR, "colmap_test_data")
    if not os.path.isdir(data_dir):
        print(f"  [SKIP] Test 4 (Python LiveTrainSession)     {data_dir} missing")
        return
    with tempfile.TemporaryDirectory() as out_dir:
        ctx = igs.MetalContext(os.path.join(BUILD_DIR, "instantgs_metal.metallib"))
        rast = igs.MetalRasterizer(ctx)
        session = igs.create_live_session(ctx, rast, data_dir, iterations=200, progressive=False)
        while session.step(20):
            pass
        session.save_checkpoint(out_dir)
        ply_path = os.path.join(out_dir, "point_cloud/iteration_200/point_cloud.ply")
        assert os.path.isfile(ply_path) and os.path.getsize(ply_path) > 1000
        assert session.last_loss() < 0.04 and session.gaussian_count() > 200
        print(f"  [PASS] Test 4 (Python LiveTrainSession)     iter={session.iteration()}  P={session.gaussian_count()}  loss={session.last_loss():.4f}  t={session.train_elapsed_s():.2f}s")


def test_zero_copy_mps_parity():
    import time
    device = torch.device("mps")
    rast_zc = igs.MetalGaussianRasterizer(force_cpu_staging=False)
    rast_cpu = igs.MetalGaussianRasterizer(force_cpu_staging=True)
    cam = make_orbit_camera(25.0)
    P, W, H = 64, 160, 120
    torch.manual_seed(123)
    target = torch.empty((3, H, W), device=device).uniform_(0.0, 1.0)

    def make_params(sliced: bool = False):
        if not sliced:
            xyz = torch.nn.Parameter(torch.empty((P, 3), device=device).uniform_(-1.0, 1.0))
            sc = torch.nn.Parameter(torch.full((P, 3), -1.6, device=device))
            rot = torch.nn.Parameter(torch.zeros((P, 4), device=device))
            with torch.no_grad():
                rot[:, 0] = 1.0
            op = torch.nn.Parameter(torch.full((P, 1), 0.5, device=device))
            dc = torch.nn.Parameter(torch.empty((P, 3), device=device).uniform_(-0.7, 0.7))
            rest = torch.nn.Parameter(torch.empty((P, 3, 15), device=device).normal_(0.0, 0.08))
            return xyz, sc, rot, op, dc, rest
        # Build non-zero storage_offset slices to ensure MetalBuffer byte_offset is honored everywhere.
        pad = 7
        def sl(tensor):
            buf = torch.cat([torch.zeros((pad,) + tensor.shape[1:], device=device), tensor], dim=0)
            s = buf[pad:]
            assert s.storage_offset() > 0 and s.is_contiguous()
            return s.detach().clone()
        xyz0 = torch.empty((P, 3), device=device).uniform_(-1.0, 1.0)
        sc0 = torch.full((P, 3), -1.6, device=device)
        rot0 = torch.zeros((P, 4), device=device); rot0[:, 0] = 1.0
        op0 = torch.full((P, 1), 0.5, device=device)
        dc0 = torch.empty((P, 3), device=device).uniform_(-0.7, 0.7)
        rest0 = torch.empty((P, 3, 15), device=device).normal_(0.0, 0.08)
        def mk_param(t):
            buf = torch.cat([torch.zeros((pad,) + t.shape[1:], device=device), t], dim=0)
            return buf[pad:].requires_grad_(True)
        return mk_param(xyz0), mk_param(sc0), mk_param(rot0), mk_param(op0), mk_param(dc0), mk_param(rest0)

    for label, sliced in [("contiguous", False), ("sliced_offset", True)]:
        p_zc = make_params(sliced)
        p_cpu = tuple(torch.nn.Parameter(t.detach().clone()) for t in p_zc)

        # Wait: for sliced leaf tensors, retain grad via autograd.grad.
        out_zc = rast_zc(*p_zc, cam, W, H, sh_degree=3, compact_box_mult=0.5)
        assert rast_zc.last_zero_copy, "Expected zero-copy MPS path to activate"
        out_cpu = rast_cpu(*p_cpu, cam, W, H, sh_degree=3, compact_box_mult=0.5)
        assert not rast_cpu.last_zero_copy, "Expected CPU staging path"

        img_diff = (out_zc - out_cpu).abs().max().item()
        loss_zc = F.l1_loss(out_zc, target)
        loss_cpu = F.l1_loss(out_cpu, target)
        g_zc = torch.autograd.grad(loss_zc, p_zc)
        g_cpu = torch.autograd.grad(loss_cpu, p_cpu)
        max_g_diff = max((a - b).abs().max().item() for a, b in zip(g_zc, g_cpu))
        assert img_diff < 1e-5, f"{label} image diff too large: {img_diff}"
        assert max_g_diff < 1e-5, f"{label} grad diff too large: {max_g_diff}"
        print(f"  [PASS] Test 5 ({label:13s} zero-copy MPS)  img_diff={img_diff:.2e}  grad_diff={max_g_diff:.2e}")

    # Benchmark P=100k @ 800x600: zero-copy MPS vs CPU-staged round-trip.
    Pb, Wb, Hb = 100000, 800, 600
    xyz = torch.nn.Parameter(torch.empty((Pb, 3), device=device).uniform_(-3.0, 3.0))
    sc = torch.nn.Parameter(torch.full((Pb, 3), math.log(0.04), device=device))
    rot = torch.nn.Parameter(torch.zeros((Pb, 4), device=device))
    with torch.no_grad():
        rot[:, 0] = 1.0
    op = torch.nn.Parameter(torch.full((Pb, 1), 0.2, device=device))
    dc = torch.nn.Parameter(torch.empty((Pb, 3), device=device).uniform_(-1.0, 1.0))
    rest = torch.nn.Parameter(torch.zeros((Pb, 3, 15), device=device))
    targ_b = torch.full((3, Hb, Wb), 0.5, device=device)
    cam_b = make_orbit_camera(0.0, radius=6.0, height=0.0, tan_fov=0.6)

    def bench(mod, iters=6):
        # Warmup
        for _ in range(2):
            for p in (xyz, sc, rot, op, dc, rest):
                p.grad = None
            out = mod(xyz, sc, rot, op, dc, rest, cam_b, Wb, Hb, sh_degree=3, compact_box_mult=0.25)
            loss = (out - targ_b).abs().mean()
            loss.backward()
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in (xyz, sc, rot, op, dc, rest):
                p.grad = None
            out = mod(xyz, sc, rot, op, dc, rest, cam_b, Wb, Hb, sh_degree=3, compact_box_mult=0.25)
            loss = (out - targ_b).abs().mean()
            loss.backward()
            torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_zc = bench(rast_zc)
    ms_cpu = bench(rast_cpu)
    print(f"  [PASS] Test 6 (P=100k @ 800x600 fwd+bwd)    zero_copy={ms_zc:.2f} ms  cpu_staged={ms_cpu:.2f} ms  speedup={ms_cpu / ms_zc:.2f}x")


def test_external_buffer_detach_on_staged_upload():
    """Reusing a MetalGaussianRasterizer for CPU-staged upload after zero-copy MPS must detach and never mutate MPS tensors."""
    device = torch.device("mps")
    rast = igs.MetalGaussianRasterizer(force_cpu_staging=False)
    W, H = 64, 48
    cam = make_orbit_camera(0.0, radius=4.2, height=0.0, tan_fov=0.55)

    def mk(n: int, fill_dc: float):
        xyz = torch.nn.Parameter(torch.empty((n, 3), device=device).uniform_(-0.8, 0.8))
        sc = torch.nn.Parameter(torch.full((n, 3), -1.6, device=device))
        rot = torch.nn.Parameter(torch.zeros((n, 4), device=device))
        with torch.no_grad():
            rot[:, 0] = 1.0
        op = torch.nn.Parameter(torch.full((n, 1), 0.5, device=device))
        dc = torch.nn.Parameter(torch.full((n, 3), fill_dc, device=device))
        rest = torch.nn.Parameter(torch.zeros((n, 3, 15), device=device))
        return xyz, sc, rot, op, dc, rest

    # 1. Bind zero-copy MPS tensors with P=32.
    p_zc = mk(32, 0.3)
    snap_zc = tuple(t.detach().clone() for t in p_zc)
    out0 = rast(*p_zc, cam, W, H, sh_degree=3, compact_box_mult=0.5)
    assert rast.last_zero_copy and torch.isfinite(out0).all()

    # 2. Switch same rasterizer to CPU-staged uploads with smaller (P=12) then larger (P=64) scene.
    rast.force_cpu_staging = True
    for n_new, fill in [(12, -0.4), (64, 0.8)]:
        p_new = mk(n_new, fill)
        out_n = rast(*p_new, cam, W, H, sh_degree=3, compact_box_mult=0.5)
        assert not rast.last_zero_copy and torch.isfinite(out_n).all()
        loss_n = out_n.mean()
        loss_n.backward()

    # 3. Verify original zero-copy MPS tensors were completely untouched.
    torch.mps.synchronize()
    max_mut = max((a.detach() - b).abs().max().item() for a, b in zip(p_zc, snap_zc))
    assert max_mut == 0.0, f"Original MPS tensor was mutated by staged upload! max_mut={max_mut}"
    print(f"  [PASS] Test 7 (Detach ext -> staged upload) max_mps_mutation={max_mut:.2e}")


def test_masked_loss_and_ssim():
    ctx = igs.MetalContext(os.path.join(BUILD_DIR, "instantgs_metal.metallib"))
    rast = igs.MetalRasterizer(ctx)
    P, W, H = 8, 40, 30
    rast.upload_gaussians(
        np.zeros((P, 3), dtype=np.float32),
        np.full((P, 3), -1.5, dtype=np.float32),
        np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (P, 1)),
        np.zeros((P,), dtype=np.float32),
        np.zeros((P, 3), dtype=np.float32),
    )
    trainer = igs.MetalTrainer(ctx, rast)
    rng = np.random.default_rng(11)
    pred = rng.uniform(0.1, 0.9, (3, H, W)).astype(np.float32)
    targ = rng.uniform(0.1, 0.9, (3, H, W)).astype(np.float32)
    mask = np.ones((H, W), dtype=np.uint8)
    mask[8:20, 10:25] = 0
    pred_c, targ_c = pred.copy(), targ.copy()
    pred_c[:, mask == 0] = 50.0
    targ_c[:, mask == 0] = -50.0

    l0, mse0, g0 = trainer.compute_loss(pred, targ, mask=mask)
    l1, mse1, g1 = trainer.compute_loss(pred_c, targ_c, mask=mask)
    assert abs(l0 - l1) < 1e-6 and abs(mse0 - mse1) < 1e-6
    assert np.max(np.abs(g0[:, mask == 0])) == 0.0
    assert np.max(np.abs(g0 - g1)) < 1e-6

    p0, s0 = trainer.eval_psnr_ssim(pred, targ, mask=mask)
    p1, s1 = trainer.eval_psnr_ssim(pred_c, targ_c, mask=mask)
    assert abs(p0 - p1) < 1e-5 and abs(s0 - s1) < 1e-6
    print(f"  [PASS] Test 8 (Python masked loss & SSIM)   loss={l0:.4f}  psnr={p0:.2f} dB  ssim={s0:.4f}")


def test_mip_and_depth_loss():
    ctx = igs.MetalContext(os.path.join(BUILD_DIR, "instantgs_metal.metallib"))
    rast = igs.MetalRasterizer(ctx)
    P, W, H = 16, 40, 30
    rng = np.random.default_rng(23)
    rast.upload_gaussians(
        rng.uniform(-0.8, 0.8, (P, 3)).astype(np.float32),
        np.full((P, 3), -1.5, dtype=np.float32),
        np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (P, 1)),
        np.zeros((P,), dtype=np.float32),
        np.zeros((P, 3), dtype=np.float32),
    )
    cam = make_orbit_camera(15.0)
    rast.compute_3d_filter([cam], [W], [H], filter_size=0.2)
    assert rast.has_filter_3d()
    rast.set_filter_2d_var(0.3)
    assert abs(rast.filter_2d_var() - 0.3) < 1e-6

    trainer = igs.MetalTrainer(ctx, rast)
    pd = rng.uniform(1.0, 5.0, (H, W)).astype(np.float32)
    gd = (pd * 1.8 + 0.3).astype(np.float32)
    mask = np.ones((H, W), dtype=np.uint8)
    mask[5:15, 5:15] = 0
    gd_c = gd.copy()
    gd_c[mask == 0] = 999.0

    lp0, gp0 = trainer.compute_depth_loss(pd, gd, mode="pearson", mask=mask)
    lp1, gp1 = trainer.compute_depth_loss(pd, gd_c, mode="pearson", mask=mask)
    assert lp0 < 1e-4 and abs(lp0 - lp1) < 1e-6
    assert np.max(np.abs(gp0[mask == 0])) == 0.0
    assert np.max(np.abs(gp0 - gp1)) < 1e-6

    li0, gi0 = trainer.compute_depth_loss(pd, gd, mode="inv", mask=mask)
    assert li0 > 0.0 and np.max(np.abs(gi0[mask == 0])) == 0.0

    # Regression: rebinding the same MPS scene preserves computed 3D Mip filter variances.
    device = torch.device("mps")
    m_rast = igs.MetalGaussianRasterizer()
    Pm = 16
    xyz_t = torch.nn.Parameter(torch.empty((Pm, 3), device=device).uniform_(-0.5, 0.5))
    sc_t = torch.nn.Parameter(torch.full((Pm, 3), -2.0, device=device))
    rot_t = torch.nn.Parameter(torch.zeros((Pm, 4), device=device))
    with torch.no_grad():
        rot_t[:, 0] = 1.0
    op_t = torch.nn.Parameter(torch.full((Pm, 1), 0.5, device=device))
    dc_t = torch.nn.Parameter(torch.full((Pm, 3), 0.3, device=device))
    rest_t = torch.nn.Parameter(torch.zeros((Pm, 3, 15), device=device))
    img_no_f3d = m_rast(xyz_t, sc_t, rot_t, op_t, dc_t, rest_t, cam, W, H, sh_degree=0).detach().clone()
    m_rast.rasterizer.compute_3d_filter([cam], [W], [H], filter_size=1.0)
    img_f3d_1 = m_rast(xyz_t, sc_t, rot_t, op_t, dc_t, rest_t, cam, W, H, sh_degree=0).detach().clone()
    assert m_rast.rasterizer.has_filter_3d()
    assert (img_f3d_1 - img_no_f3d).abs().max().item() > 1e-3, "3D filter was wiped on same-scene rebind"
    img_f3d_2 = m_rast(xyz_t, sc_t, rot_t, op_t, dc_t, rest_t, cam, W, H, sh_degree=0).detach().clone()
    assert (img_f3d_2 - img_f3d_1).abs().max().item() < 1e-6
    print(f"  [PASS] Test 9 (Python Mip-3D + depth loss)  pearson={lp0:.2e}  inv={li0:.4f}  rebind_keep=ok")


def test_multiview_autograd_parity():
    """H2: sum of multi-view losses must match sum of per-view gradients in both modes."""
    for staging in (True, False):
        rast = igs.MetalGaussianRasterizer(force_cpu_staging=staging)
        torch.manual_seed(21)
        n = 48
        xyz = torch.empty((n, 3)).uniform_(-0.9, 0.9)
        rot = torch.zeros(n, 4)
        rot[:, 0] = 1.0
        inputs = (
            xyz,
            torch.full_like(xyz, -1.7),
            rot,
            torch.full((n, 1), 0.2),
            torch.empty_like(xyz).uniform_(-0.7, 0.7),
            torch.zeros(n, 3, 15),
        )
        params = [x.to("mps").requires_grad_() for x in inputs]
        cam0 = make_orbit_camera(0.0)
        cam90 = make_orbit_camera(90.0)

        def view_loss(cam):
            return rast(*params, cam, 96, 64, sh_degree=0, compact_box_mult=0.5).square().mean()

        ga = torch.autograd.grad(view_loss(cam0), params)
        gb = torch.autograd.grad(view_loss(cam90), params)
        combined = torch.autograd.grad(view_loss(cam0) + view_loss(cam90), params)
        max_rel = 0.0
        for name, a, b, c in zip(("position", "scale", "rotation", "opacity", "DC", "rest"), ga, gb, combined):
            expected = a.cpu() + b.cpu()
            if expected.norm() > 1e-8:
                rel = float((expected - c.cpu()).norm() / expected.norm())
                max_rel = max(max_rel, rel)
                assert rel < 1e-4, f"H2 mismatch (staging={staging}, {name}): rel={rel}"
        print(f"  [PASS] Test 10 (H2 multiview staging={str(staging):5s})  max_rel={max_rel:.2e}")

        # Retained-graph multi-backward regression (Codex review #5060633455).
        l0 = view_loss(cam0)
        _ = view_loss(cam90)  # overwrite rasterizer state before replaying l0 twice
        g0_a = torch.autograd.grad(l0, params, retain_graph=True)
        # Allocate churn on MPS to catch dangling replay_out keepalive under tile slicing.
        _ = torch.empty((3, 64, 96), device="mps").fill_(999.0)
        g0_b = torch.autograd.grad(l0, params, retain_graph=False)
        for name, a, b in zip(("position", "scale", "rotation", "opacity", "DC", "rest"), g0_a, g0_b):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), f"retain_graph mismatch ({staging}, {name})"


def test_numpy_sh_upload_dtype_and_stride_parity():
    """H5: float64 and non-contiguous sh_rest uploads must keep temporary storage alive."""
    ctx = igs.MetalContext(os.path.join(BUILD_DIR, "instantgs_metal.metallib"))
    for n in (8, 30, 128):
        rast = igs.MetalRasterizer(ctx)
        rng = np.random.default_rng(42)
        xyz = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
        rot = np.zeros((n, 4), dtype=np.float32)
        rot[:, 0] = 1.0
        params = (
            xyz,
            np.full_like(xyz, -1.7),
            rot,
            np.full((n, 1), 0.2, dtype=np.float32),
            rng.uniform(-0.7, 0.7, (n, 3)).astype(np.float32),
        )
        rest_f32 = rng.normal(0.0, 0.1, (n, 3, 15)).astype(np.float32)
        rest_f64 = rest_f32.astype(np.float64)
        rest_t_f32 = np.asfortranarray(rest_f32)
        rest_t_f64 = np.asfortranarray(rest_f64)
        assert not rest_t_f32.flags["C_CONTIGUOUS"]
        assert not rest_t_f64.flags["C_CONTIGUOUS"]

        def pack(sr):
            rast.upload_gaussians(*params, sr, 3, 0.5)
            return rast.quantize_sh_rest().copy()

        ref = pack(rest_f32)
        for label, cand in (("f64", rest_f64), ("transposed_f32", rest_t_f32), ("transposed_f64", rest_t_f64)):
            got = pack(cand)
            assert np.array_equal(ref, got), f"H5 SH mismatch for n={n} {label}"
    print("  [PASS] Test 11 (H5 NumPy SH dtype/stride) all byte-exact")


def test_cpu_staging_gradient_shapes():
    """M7: backward gradients must preserve input shapes ([P], [P,45], etc.) in both modes."""
    n = 8
    cam = make_orbit_camera(0.0)
    for staging in (True, False):
        rast = igs.MetalGaussianRasterizer(force_cpu_staging=staging)
        for op_shape, sr_shape in (((n,), (n, 3, 15)), ((n, 1), (n, 45))):
            xyz = torch.zeros(n, 3, device="mps", requires_grad=True)
            sc = torch.full_like(xyz, -1.7, requires_grad=True)
            rot = torch.zeros(n, 4, device="mps")
            rot[:, 0] = 1.0
            rot.requires_grad_(True)
            op = torch.full(op_shape, 0.2, device="mps", requires_grad=True)
            dc = torch.zeros_like(xyz, requires_grad=True)
            sr = torch.zeros(sr_shape, device="mps", requires_grad=True)
            out = rast(xyz, sc, rot, op, dc, sr, cam, 96, 64)
            out.mean().backward()
            assert op.grad.shape == op_shape
            assert sr.grad.shape == sr_shape
    print("  [PASS] Test 12 (M7 gradient shapes)         all shapes preserved")


if __name__ == "__main__":
    print(f"InstantGS Metal Python/PyTorch MPS Test Suite (torch={torch.__version__}, mps={torch.backends.mps.is_available()})\n")
    test_numpy_and_sh_pack()
    test_pytorch_mps_autograd_fd()
    test_pytorch_mps_adam_opt()
    test_python_live_session()
    test_zero_copy_mps_parity()
    test_external_buffer_detach_on_staged_upload()
    test_masked_loss_and_ssim()
    test_mip_and_depth_loss()
    test_multiview_autograd_parity()
    test_numpy_sh_upload_dtype_and_stride_parity()
    test_cpu_staging_gradient_shapes()
    print("\nALL PYTHON/MPS TESTS PASSED.")
