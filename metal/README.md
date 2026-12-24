# InstantGS — Apple Silicon (Metal 3.1) Port

Native macOS / Apple Silicon port of [InstantGS](https://github.com/jonggul2/InstantGS) built directly on **Metal 3.1**, **unified memory (`MTLResourceStorageModeShared`)**, **ImageIO**, and **ImGui Metal**. All existing Linux/CUDA files are left untouched.

## Architecture & Key Apple Silicon Adaptations

All Metal port code lives under `metal/` (plus `CMakeLists.txt` and ImGui's Metal backend under `viewer/third_party/imgui/backends/`):

| Directory | Contents |
| --- | --- |
| `metal/runtime/` | `MetalContext`, shared unified-memory `MetalBuffer`, pipeline cache, compute-encoder fusion helpers |
| `metal/shaders/` | Metal 3.1 kernels: prefix scan, 64-bit WLMS radix sort, preprocess, compact tile binning, forward/backward rasterizer, single-pass tiled L1+D-SSIM+L2 loss, fused Adam + FP16 `sh_rest` + GPU SH packer, GPU 3-NN KNN, multi-scale structure tensor, densification/pruning/Morton reorder, viewer overlays |
| `metal/rasterizer/` | `MetalRasterizer` (inference & training forward/backward, scan, radix sort, GPU quantized `sh_rest` packer) |
| `metal/training/` | `MetalTrainer`, `DensityManager`, `LiveTrainSession`, GPU KNN, multi-scale structure tensor, training schedules |
| `metal/cli/` | Hardened COLMAP loader (`.bin`/`.txt`/`points3D.ply`, mixed resolutions, progressive mips) and standalone `instantgs-train` CLI |
| `metal/viewer/` | Native `instantgs-viewer` (Splats / Initial Points / Ellipsoids, camera frustums, headless PNG export, zero-copy live training) |
| `metal/tests/` | Four verification & benchmark suites covering Phases 1–4 and COLMAP loading |
| `metal/common/` | Pure-C++ InstantGS block-quantized `sh_rest` encoder/decoder |

Key optimizations for Apple Silicon:
- **No decoupled lookback**: hierarchical threadgroup-safe exclusive prefix scan and double-buffered 64-bit stable WLMS radix sort (`uchar` counts + `simd_ballot` histogram pre-aggregation).
- **Sub-batch SIMD backward rasterizer**: `kSubBatch = 32` with `simd_any` early-skip, pipelined `simd_sum` butterfly reductions, bank-parallel SoA `[11, P]` gradient atomics, and 128-way parallel flush.
- **Single-pass tiled fused loss**: threadgroup-tiled L1 + 3×3 D-SSIM + L2 loss with cached `s_ssim[8][16]`, emitting scalar loss and MSE in one pass without intermediate global buffers.
- **Single-encoder command-buffer fusion**: encodes `forward_render -> loss -> backward_render -> backward_preprocess -> adam` onto one `MTLComputeCommandEncoder`.
- **FP16 scaled `sh_rest` Adam moments**: cuts `sh_rest` optimizer state memory by 50% with matching quality (toggleable via `--fp32_sh_moments`).
- **GPU block-quantized `sh_rest` packer**: `pack_sh_rest_quantized` matches the CPU `quantize_sh_rest()` encoder byte-for-byte.
- **Zero-copy live training**: `LiveTrainSession` trains directly on the same unified-memory buffers rendered by `instantgs-viewer` at interactive frame rates.

## Prerequisites & Build

- **Hardware / OS**: Apple Silicon Mac (M1/M2/M3/M4), macOS with Metal 3.1
- **Toolchain**: Xcode Command Line Tools + Metal compiler (`xcrun metal`)
- **Dependencies**:
  ```bash
  brew install cmake ninja glfw
  ```

Configure and build with CMake + Ninja:
```bash
cmake -S . -B build -G Ninja
cmake --build build
```

Built targets under `build/`:
- `instantgs-train` — standalone COLMAP training CLI
- `instantgs-viewer` — native Metal viewer with zero-copy live training
- `instantgs-metal-test` — Phase 1 scan, radix sort, SH decode, forward parity & inference benchmarks
- `instantgs-metal-train-test` — Phase 2 loss parity, end-to-end backward FD, multi-view convergence & training benchmarks
- `instantgs-metal-phase3-test` — Phase 3 GPU 3-NN KNN, structure tensor, prune/Morton/split invariants & dynamic training
- `instantgs-metal-phase4-test` — Phase 4 GPU SH packer, fused loss, FP16 SH3 Adam, hardened COLMAP `.txt` mixed-res test & benchmarks

## Training CLI (`instantgs-train`)

Supported COLMAP inputs:
- Binary (`sparse/0/{cameras,images,points3D}.bin`) and text (`sparse/0/{cameras,images,points3D}.txt`), plus `sparse/` and `points3D.ply` fallback
- Camera models: `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV` (logs a one-time pinhole-approximation notice when distortion coefficients are non-zero)
- Pre-downscaled folders (`images_2`, `images_4`, `images_8`), case-insensitive extension lookup, mixed portrait/landscape resolutions across views, and automatic progressive training (`quarter -> half -> full`)

Example:
```bash
# Train official Tanks & Temples truck scene at half resolution with 1-in-8 eval holdout
./build/instantgs-train -s /path/to/truck -m ./out/truck_1k --iterations 1000 --eval -r 2
```

| Flag | Default | Description |
| --- | --- | --- |
| `-s`, `--source_path` | *(required)* | COLMAP dataset root directory |
| `-m`, `--model_path` | *(required)* | Output model directory (`config.json`, `cameras.json`, `input.ply`, `point_cloud/`) |
| `-i`, `--images` | `images` | Images subdirectory name (auto-detects `images_<r>` when `-r` is `2`, `4`, or `8`) |
| `-r`, `--resolution` | `-1` | `1/2/4/8` divides size; other `>1` sets width; `-1` caps width at `1600` |
| `--iterations` | `1000` | Total training iterations |
| `--eval` | off | Hold out every 8th camera for test PSNR evaluation |
| `-w`, `--white_background` | off | Use white background instead of black |
| `--compact_box_mult` | `0.25` | Compact tile-culling box multiplier |
| `--lambda_dssim` | `0.2` | D-SSIM loss weight (`lambda_l1 = 1 - lambda_dssim`) |
| `--max_gaussians` | `2000000` | Hard cap on Gaussian count during densification |
| `--batch_size` | auto | Fixed mini-batch size (`1..8`); overrides progressive batch schedule |
| `--progressive` / `--no_progressive` | auto (`>= 800`) | Enable/disable `quarter -> half -> full` resolution training |
| `--fp32_sh_moments` | off | Use FP32 instead of FP16 scaled `sh_rest` Adam moments |
| `--sh_degree` | `3` | Maximum spherical harmonics degree (`0..3`) |

## Native Metal Viewer & Live Training (`instantgs-viewer`)

View a trained checkpoint:
```bash
./build/instantgs-viewer -m ./out/truck_1k
```

Headless PNG export:
```bash
./build/instantgs-viewer -m ./out/truck_1k --headless-png render.png --width 979 --height 546 --cameras
```

Zero-copy live training (orbit and inspect in real time while training runs on unified memory):
```bash
./build/instantgs-viewer --train -s /path/to/truck -m ./out/truck_live -r 2 --iterations 1000 --steps-per-frame 2
```

Controls:
- **Camera**: `W A S D` move, `Q / E` down/up, `RMB + drag` look, `RMB + wheel` speed, `Shift` faster, `U / O` roll
- **Modes & playback**: `V` Free/Follow camera, `Space` pause follow, `Left / Right` step camera, `P` snap nearest, `C` toggle camera frustums
- **Live training**: `T` pause/resume training, `K` save checkpoint PLY (`+1` step and `steps/frame` cycle `1/2/4/8` in UI panel)
- **General**: `H` hide UI, `F11` fullscreen, `Esc` quit

## Verified Apple M4 Pro Benchmarks

Measured on **Apple M4 Pro (24 GB unified memory)**, macOS arm64:

### Synthetic Kernel & Throughput Benchmarks
| Benchmark | Result |
| --- | ---: |
| Inference `P=100k @ 1280×720` (`477,623` pairs) | **`0.973 ms`** (**`1,027.5 FPS`**) |
| Inference `P=1M @ 1280×720` (`1,914,471` pairs) | **`4.047 ms`** (**`247.1 FPS`**) |
| Training `P=100k @ 800×600` (`279,591` pairs) | **`2.849 ms/iter`** (**`351.0 it/s`**) — fwd `0.730`, loss `0.194`, bwd_r `1.633`, bwd_p `0.094`, adam `0.161` ms |
| Training `P=100k @ 1280×720` (`362,309` pairs) | **`3.704 ms/iter`** (**`270.0 it/s`**) — fwd `0.905`, loss `0.364`, bwd_r `2.156`, bwd_p `0.087`, adam `0.159` ms |
| GPU `sh_rest` packer (`P=10,013`) | `0 / 470,752` byte mismatches, `0.391 ms` |
| Quantized SH inference switch (`P=2,048`) | `70.78 dB`, **`3.83x`** smaller, bit-exact FP32 restore (`0.00e+00`) |
| FP16 `sh_rest` Adam (SH deg 3) | `43.62 dB` (`16 KB`) vs FP32 `43.73 dB` (`33 KB`) — **50% memory savings** |

### Real-World Scene: Tanks & Temples `truck`
251 real photos (`219` train / `32` held-out test, `-r 2` → `978×545`, `136,029` initial SfM points → `581,345` final Gaussians, SH degree `3`, `1,000` iterations, progressive + FP16 SH moments):
- **Load**: `1.70 s` | **Init (GPU 3-NN KNN)**: `0.02 s` | **Train**: **`16.60 s`** (`60.3 it/s`) | **Total**: `19.18 s`
- **Train PSNR**: **`24.20 dB`** (219 views) | **Test PSNR (FP32)**: **`23.64 dB`** (32 held-out views)
- **Quantized SH Test PSNR**: **`23.64 dB`** (`99.8 MB -> 26.1 MB`, **`3.83x`** compression, `0.00 dB` drop)
- **Viewer render (`979×546`)**: **`7.43 ms`** (**`134 FPS`**)

### Running Verification Suites
```bash
./build/instantgs-metal-test
./build/instantgs-metal-train-test
./build/instantgs-metal-phase3-test
./build/instantgs-metal-phase4-test
```

## Python & PyTorch MPS Bindings

Build the optional pybind11 module (`_instantgs_metal` + `MetalGaussianRasterizer` PyTorch autograd wrapper):
```bash
uv venv --python python3.13 build/venv
uv pip install --python build/venv/bin/python pybind11 numpy torch
cmake -S . -B build -G Ninja -DINSTANTGS_BUILD_PYTHON=ON \
  -DPython3_EXECUTABLE=$PWD/build/venv/bin/python \
  -Dpybind11_DIR=$(./build/venv/bin/python -m pybind11 --cmakedir)
cmake --build build
PYTHONPATH=build/python ./build/venv/bin/python metal/tests/test_python_bindings.py
```

Minimal PyTorch MPS example:
```python
import torch, torch.nn.functional as F
import instantgs_metal as igs

rast = igs.MetalGaussianRasterizer()
cam = igs.make_camera_params(w2c_T_flat16, campos3, tan_fovx, tan_fovy)
pred = rast(means3D, scales, rotations, opacities, sh_dc, sh_rest, cam, W, H)  # device="mps"
loss = F.l1_loss(pred, target)
loss.backward()  # exact Metal gradients flow into torch.nn.Parameters on MPS
```
