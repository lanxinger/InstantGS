"""Python and PyTorch MPS bindings for InstantGS on Apple Silicon (Metal 3.1)."""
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
    "make_camera_params",
]


def _default_metallib_path() -> str:
    candidate = os.path.join(os.path.dirname(__file__), "instantgs_metal.metallib")
    return candidate if os.path.isfile(candidate) else ""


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

            rast.upload_gaussians(
                _to_numpy_f32(means3D),
                _to_numpy_f32(scales),
                _to_numpy_f32(rotations),
                _to_numpy_f32(opacities),
                _to_numpy_f32(sh_dc),
                _to_numpy_f32(sh_rest) if sh_rest is not None else None,
                int(sh_degree),
                float(compact_box_mult),
            )
            img_np, _ = rast.forward_training(
                camera, int(width), int(height), ctx.bg, float(scale_modifier)
            )
            return _torch.from_numpy(img_np).to(device=device, dtype=dtype)

        @staticmethod
        def backward(ctx, grad_output):
            dL_np = _to_numpy_f32(grad_output)
            grads = ctx.rast.backward(
                ctx.camera, ctx.width, ctx.height, ctx.bg, dL_np, ctx.scale_modifier
            )
            dev = ctx.orig_device
            dt = ctx.orig_dtype
            g_xyz = _torch.from_numpy(grads["means3D"]).to(device=dev, dtype=dt)
            g_sc = _torch.from_numpy(grads["scales"]).to(device=dev, dtype=dt)
            g_rot = _torch.from_numpy(grads["rotations"]).to(device=dev, dtype=dt)
            g_op = _torch.from_numpy(grads["opacities"]).to(device=dev, dtype=dt)
            g_dc = _torch.from_numpy(grads["sh_dc"]).to(device=dev, dtype=dt)
            g_rest = (
                _torch.from_numpy(grads["sh_rest"]).to(device=dev, dtype=dt)
                if ctx.has_sh_rest
                else None
            )
            return (
                None, g_xyz, g_sc, g_rot, g_op, g_dc, g_rest,
                None, None, None, None, None, None, None,
            )

    class MetalGaussianRasterizer(_torch.nn.Module):
        """Drop-in PyTorch autograd rasterizer backed by InstantGS Metal 3.1."""

        def __init__(self, metallib_path: str | None = None):
            super().__init__()
            path = metallib_path if metallib_path is not None else _default_metallib_path()
            self.metal_ctx = MetalContext(path)
            self.rasterizer = MetalRasterizer(self.metal_ctx)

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
            )

    __all__.append("MetalGaussianRasterizer")
except ImportError:
    _torch = None
