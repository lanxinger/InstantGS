# instantgs-metal

Apple Silicon (**Metal 4.1**, macOS 27+) rasterizer, live trainer, and zero-copy **PyTorch MPS** autograd bindings for [Plinth Splat](https://github.com/lanxinger/plinth-splat).

> Requires macOS 27+ (Xcode 27+ Command Line Tools / `xcrun metal -std=metal4.1`), CMake, and Ninja when building from source. For the final Metal 3.1 release (macOS 14–26), see [v0.4.0-metal](https://github.com/lanxinger/plinth-splat/releases/tag/v0.4.0-metal).

## Install

```bash
pip install instantgs-metal
# Or build from source in an editable checkout:
pip install --no-build-isolation -e metal/python
```

## Quick Start

```python
import torch, torch.nn.functional as F
import instantgs_metal as igs

rast = igs.MetalGaussianRasterizer()
cam = igs.make_camera_params(w2c_T_flat16, campos3, tan_fovx, tan_fovy)
pred = rast(means3D, scales, rotations, opacities, sh_dc, sh_rest, cam, W, H)  # device="mps"
loss = F.l1_loss(pred, target)
loss.backward()
```

See the repository's [metal/README.md](https://github.com/lanxinger/plinth-splat/blob/main/metal/README.md) for full documentation and benchmarks.
