"""Python and PyTorch MPS bindings for InstantGS on Apple Silicon (Metal 4.1, macOS 27+)."""
from __future__ import annotations

import os
import numpy as np

from ._instantgs_metal import (
    CameraParams,
    LiveTrainSession,
    MetalContext,
    MetalRasterizer,
    MetalTrainer,
    create_live_session,
)

__all__ = [
    "CameraParams",
    "LiveTrainSession",
    "MetalContext",
    "MetalRasterizer",
    "MetalTrainer",
    "create_live_session",
    "default_metallib_path",
    "make_camera_params",
]


def _default_metallib_path() -> str:
    candidate = os.path.join(os.path.dirname(__file__), "instantgs_metal.metallib")
    return candidate if os.path.isfile(candidate) else ""


default_metallib_path = _default_metallib_path


def _to_numpy_f32(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return np.ascontiguousarray(x.detach().to("cpu", dtype=_torch.float32).numpy())
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def make_camera_params(viewmatrix, campos, tan_fovx: float, tan_fovy: float) -> CameraParams:
    """Construct CameraParams from numpy arrays, lists, or PyTorch CPU/MPS tensors."""
    vm = _to_numpy_f32(viewmatrix).reshape(-1)
    cp = _to_numpy_f32(campos).reshape(-1)
    return CameraParams(vm, cp, float(tan_fovx), float(tan_fovy))


try:
    import torch as _torch

    def _mps_contiguous_f32(t):
        t = t.detach()
        if t.dtype != _torch.float32:
            t = t.to(dtype=_torch.float32)
        if not t.is_contiguous():
            t = t.contiguous()
        return t

    def _mps_buf_tuple(t) -> tuple[int, int, int]:
        # In PyTorch MPS, untyped_storage().data_ptr() IS the raw id<MTLBuffer>;
        # NEVER use t.data_ptr() because slices add storage_offset*element_size to the Obj-C pointer.
        return (
            int(t.untyped_storage().data_ptr()),
            int(t.storage_offset()) * int(t.element_size()),
            int(t.numel()) * int(t.element_size()),
        )

    class _MetalRasterizeFn(_torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            rast: MetalRasterizer,
            means3D,
            scales,
            rotations,
            opacities,
            sh_dc,
            sh_rest,
            camera: CameraParams,
            width: int,
            height: int,
            bg,
            sh_degree: int,
            compact_box_mult: float,
            scale_modifier: float,
            owner,
            force_cpu_staging: bool,
        ):
            device = means3D.device
            dtype = means3D.dtype
            ctx.rast = rast
            ctx.camera = camera
            ctx.width = int(width)
            ctx.height = int(height)
            ctx.bg = tuple(float(c) for c in bg)
            ctx.scale_modifier = float(scale_modifier)
            ctx.orig_device = device
            ctx.orig_dtype = dtype
            ctx.has_sh_rest = sh_rest is not None
            ctx.num_gaussians = int(means3D.shape[0])
            ctx.sh_degree = int(sh_degree)
            ctx.compact_box_mult = float(compact_box_mult)
            ctx.means3D_shape = tuple(means3D.shape)
            ctx.scales_shape = tuple(scales.shape)
            ctx.rotations_shape = tuple(rotations.shape)
            ctx.opacities_shape = tuple(opacities.shape)
            ctx.sh_dc_shape = tuple(sh_dc.shape)
            ctx.sh_rest_shape = tuple(sh_rest.shape) if sh_rest is not None else None

            use_zero_copy = (
                not force_cpu_staging
                and device.type == "mps"
                and scales.device.type == "mps"
                and rotations.device.type == "mps"
                and opacities.device.type == "mps"
                and sh_dc.device.type == "mps"
                and (sh_rest is None or sh_rest.device.type == "mps")
            )
            ctx.zero_copy = use_zero_copy
            if owner is not None:
                owner.last_zero_copy = use_zero_copy

            if use_zero_copy:
                m_c = _mps_contiguous_f32(means3D)
                sc_c = _mps_contiguous_f32(scales)
                rot_c = _mps_contiguous_f32(rotations)
                op_c = _mps_contiguous_f32(opacities)
                dc_c = _mps_contiguous_f32(sh_dc)
                sr_c = _mps_contiguous_f32(sh_rest) if sh_rest is not None else None
                out = _torch.empty((3, int(height), int(width)), device=device, dtype=_torch.float32)

                # Wait for PyTorch's MPSStream to finish writing input tensors before Metal reads them.
                _torch.mps.synchronize()
                rast.bind_mps_gaussians(
                    ctx.num_gaussians,
                    int(sh_degree),
                    float(compact_box_mult),
                    _mps_buf_tuple(m_c),
                    _mps_buf_tuple(sc_c),
                    _mps_buf_tuple(rot_c),
                    _mps_buf_tuple(op_c),
                    _mps_buf_tuple(dc_c),
                    _mps_buf_tuple(sr_c) if sr_c is not None else None,
                )
                rast.forward_training_mps(
                    camera, int(width), int(height), ctx.bg, float(scale_modifier),
                    _mps_buf_tuple(out),
                )
                ctx.forward_gen = rast.forward_generation()
                ctx._out_keepalive = out.detach()
                if sr_c is not None:
                    ctx.save_for_backward(m_c, sc_c, rot_c, op_c, dc_c, sr_c)
                else:
                    ctx.save_for_backward(m_c, sc_c, rot_c, op_c, dc_c)
                return out if dtype == _torch.float32 else out.to(dtype=dtype)

            m_np = _to_numpy_f32(means3D)
            sc_np = _to_numpy_f32(scales)
            rot_np = _to_numpy_f32(rotations)
            op_np = _to_numpy_f32(opacities)
            dc_np = _to_numpy_f32(sh_dc)
            sr_np = _to_numpy_f32(sh_rest) if sh_rest is not None else None
            rast.upload_gaussians(
                m_np,
                sc_np,
                rot_np,
                op_np,
                dc_np,
                sr_np,
                int(sh_degree),
                float(compact_box_mult),
            )
            img_np, _ = rast.forward_training(
                camera, int(width), int(height), ctx.bg, float(scale_modifier)
            )
            ctx.forward_gen = rast.forward_generation()
            ctx._saved_np = (m_np, sc_np, rot_np, op_np, dc_np, sr_np)
            return _torch.from_numpy(img_np).to(device=device, dtype=dtype)

        @staticmethod
        def backward(ctx, grad_output):
            dev = ctx.orig_device
            dt = ctx.orig_dtype
            if ctx.zero_copy:
                replay_keepalive = None
                if ctx.rast.forward_generation() != ctx.forward_gen:
                    saved = ctx.saved_tensors
                    m_c, sc_c, rot_c, op_c, dc_c = saved[:5]
                    sr_c = saved[5] if ctx.has_sh_rest else None
                    replay_out = _torch.empty((3, ctx.height, ctx.width), device=dev, dtype=_torch.float32)
                    _torch.mps.synchronize()
                    ctx.rast.bind_mps_gaussians(
                        ctx.num_gaussians,
                        ctx.sh_degree,
                        ctx.compact_box_mult,
                        _mps_buf_tuple(m_c),
                        _mps_buf_tuple(sc_c),
                        _mps_buf_tuple(rot_c),
                        _mps_buf_tuple(op_c),
                        _mps_buf_tuple(dc_c),
                        _mps_buf_tuple(sr_c) if sr_c is not None else None,
                    )
                    ctx.rast.forward_training_mps(
                        ctx.camera, ctx.width, ctx.height, ctx.bg, ctx.scale_modifier,
                        _mps_buf_tuple(replay_out),
                    )
                    ctx._out_keepalive = replay_out
                    replay_keepalive = replay_out

                g_out_c = _mps_contiguous_f32(grad_output)
                g_xyz = _torch.empty(ctx.means3D_shape, device=dev, dtype=_torch.float32)
                g_sc = _torch.empty(ctx.scales_shape, device=dev, dtype=_torch.float32)
                g_rot = _torch.empty(ctx.rotations_shape, device=dev, dtype=_torch.float32)
                g_op = _torch.empty(ctx.opacities_shape, device=dev, dtype=_torch.float32)
                g_dc = _torch.empty(ctx.sh_dc_shape, device=dev, dtype=_torch.float32)
                g_rest = (
                    _torch.empty(ctx.sh_rest_shape, device=dev, dtype=_torch.float32)
                    if ctx.has_sh_rest
                    else None
                )
                _torch.mps.synchronize()
                ctx.rast.backward_mps(
                    ctx.camera, ctx.width, ctx.height, ctx.bg, ctx.scale_modifier,
                    _mps_buf_tuple(g_out_c),
                    _mps_buf_tuple(g_xyz),
                    _mps_buf_tuple(g_sc),
                    _mps_buf_tuple(g_rot),
                    _mps_buf_tuple(g_op),
                    _mps_buf_tuple(g_dc),
                    _mps_buf_tuple(g_rest) if g_rest is not None else None,
                )
                ctx.forward_gen = ctx.rast.forward_generation()
                replay_keepalive = None
                if dt != _torch.float32:
                    g_xyz = g_xyz.to(dtype=dt)
                    g_sc = g_sc.to(dtype=dt)
                    g_rot = g_rot.to(dtype=dt)
                    g_op = g_op.to(dtype=dt)
                    g_dc = g_dc.to(dtype=dt)
                    if g_rest is not None:
                        g_rest = g_rest.to(dtype=dt)
                return (
                    None, g_xyz, g_sc, g_rot, g_op, g_dc, g_rest,
                    None, None, None, None, None, None, None, None, None,
                )

            if ctx.rast.forward_generation() != ctx.forward_gen:
                m_np, sc_np, rot_np, op_np, dc_np, sr_np = ctx._saved_np
                ctx.rast.upload_gaussians(
                    m_np, sc_np, rot_np, op_np, dc_np, sr_np,
                    ctx.sh_degree, ctx.compact_box_mult,
                )
                ctx.rast.forward_training(
                    ctx.camera, ctx.width, ctx.height, ctx.bg, ctx.scale_modifier
                )
                ctx.forward_gen = ctx.rast.forward_generation()

            dL_np = _to_numpy_f32(grad_output)
            grads = ctx.rast.backward(
                ctx.camera, ctx.width, ctx.height, ctx.bg, dL_np, ctx.scale_modifier
            )
            g_xyz = _torch.from_numpy(grads["means3D"]).reshape(ctx.means3D_shape).to(device=dev, dtype=dt)
            g_sc = _torch.from_numpy(grads["scales"]).reshape(ctx.scales_shape).to(device=dev, dtype=dt)
            g_rot = _torch.from_numpy(grads["rotations"]).reshape(ctx.rotations_shape).to(device=dev, dtype=dt)
            g_op = _torch.from_numpy(grads["opacities"]).reshape(ctx.opacities_shape).to(device=dev, dtype=dt)
            g_dc = _torch.from_numpy(grads["sh_dc"]).reshape(ctx.sh_dc_shape).to(device=dev, dtype=dt)
            g_rest = (
                _torch.from_numpy(grads["sh_rest"]).reshape(ctx.sh_rest_shape).to(device=dev, dtype=dt)
                if ctx.has_sh_rest
                else None
            )
            return (
                None, g_xyz, g_sc, g_rot, g_op, g_dc, g_rest,
                None, None, None, None, None, None, None, None, None,
            )

    class MetalGaussianRasterizer(_torch.nn.Module):
        """Drop-in PyTorch autograd rasterizer backed by InstantGS Metal 3.1 (zero-copy MPS)."""

        def __init__(self, metallib_path: str | None = None, force_cpu_staging: bool = False):
            super().__init__()
            path = metallib_path if metallib_path is not None else _default_metallib_path()
            self.metal_ctx = MetalContext(path)
            self.rasterizer = MetalRasterizer(self.metal_ctx)
            self.force_cpu_staging = force_cpu_staging
            self.last_zero_copy = False

        def forward(
            self,
            means3D,
            scales,
            rotations,
            opacities,
            sh_dc,
            sh_rest,
            camera: CameraParams,
            width: int,
            height: int,
            bg=(0.0, 0.0, 0.0),
            sh_degree: int = 3,
            compact_box_mult: float = 0.25,
            scale_modifier: float = 1.0,
        ):
            return _MetalRasterizeFn.apply(
                self.rasterizer,
                means3D,
                scales,
                rotations,
                opacities,
                sh_dc,
                sh_rest,
                camera,
                width,
                height,
                bg,
                sh_degree,
                compact_box_mult,
                scale_modifier,
                self,
                self.force_cpu_staging,
            )

    __all__.append("MetalGaussianRasterizer")
except ImportError:
    _torch = None
