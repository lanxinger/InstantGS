<h1 align="center">Plinth Splat</h1>

<p align="center"><strong>Native Apple Silicon (Metal 4.1) 3D Gaussian Splatting engine, capture pipeline &amp; macOS Studio app</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-27%2B_·_Apple_Silicon-black?logo=apple" alt="macOS 27+ Apple Silicon">
  <img src="https://img.shields.io/badge/Metal-4.1_·_MetalFX-blue" alt="Metal 4.1 & MetalFX">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="License: Apache 2.0"></a>
</p>

**Plinth Splat** (`lanxinger/plinth-splat`) is the Apple Silicon 3D Gaussian Splatting engine in the **Plinth** ecosystem alongside **Plinth** (iOS/macOS capture), [`colmap-metal`](https://github.com/lanxinger/colmap-metal) (Metal GPU SfM), **MetalSplatter**, and **SplatKit**. Built directly on **Metal 4.1**, **MetalFX**, **unified memory (`MTLResourceStorageModeShared`)**, **Accelerate/AMX**, **ImageIO**, and **SwiftUI**, it runs the entire pipeline locally on Mac — from raw iOS HEIC captures, Quick Scans, videos, or unposed photos through training, editing, and compressed splat or photo-textured USDZ/GLB export.

> **macOS version note:** Current builds target **macOS 27+ (Metal 4.1)**. For the final Metal 3.1 release (macOS 14–26), see [v0.4.0-metal](https://github.com/lanxinger/plinth-splat/releases/tag/v0.4.0-metal).

For the full CLI flag reference, architecture internals, and wave-by-wave benchmark history, see [metal/README.md](metal/README.md).

---

## Features & Architecture Highlights

- **Native Metal 4.1 Runtime & GPU-Driven Indirect Pipeline**: Uses `MTL4CommandQueue`, pooled `MTL4CommandBuffer`/`MTL4CommandAllocator`/`MTL4ArgumentTable`, per-slot `MTLResidencySet` diffing, unified compute+blit encoders with explicit barriers, `MTLSharedEvent` timeline sync, and single-command-buffer indirect dispatch with async `B=1` double-buffering.
- **High-Throughput Training & Quality Profile**: Parallel tile-list slicing (`> 512` splats/tile) for straggler tiles, 32-bit packed tile-depth radix sort (64-bit fallback), FP16 scaled `sh_rest` Adam moments (`50%` less optimizer memory), `uint8_t` CHW targets with LRU low-VRAM streaming, separable `11×11` Gaussian D-SSIM, `compact_box_mult` tail annealing, and auto-scaled Quality defaults (`>= 2500` iters).
- **2DGS Surfaces & Photo-Projected Textured Meshes**: Planar 2DGS disks (`--2dgs`), depth-normal consistency (`--lambda_normal`), order-invariant West/Welford depth-distortion regularization (`--lambda_distort`), GPU TSDF + Marching Tetrahedra extraction, Garland–Heckbert QEM decimation, and multi-view hardware-visibility photo-projected UV atlas baking to `.obj`, `.glb`, and `/usr/bin/usdchecker`-verified `.usdz`.
- **Advanced Reconstruction Controls**: Mip-Splatting 2D/3D anti-aliasing (`--mip_splatting`), gradient-weighted 3DGS-MCMC (`--mcmc`), zero-atomic per-view 3D bilateral grid (`--bilagrid`), affine appearance compensation (`--appearance`), analytical SE(3) pose refinement (`--opt_poses`), standalone `(cx, cy)` principal-point refinement (`--opt_pp`, `--native_pp`), SO(3) gravity prior (`--gravity_reg`), final-quarter EMA averaging (`--ema_final`), linear-light Cauchy-IRLS `ColorMatch` (`--color_match`), iOS EXIF EV100 exposure compensation (`--exif_exposure`), binary/alpha masked training with visual-hull floater culling (`--visual_hull_cull`, `--visual_hull_every`), checkpoint resume (`--resume` / `--save_resume`), and periodic held-out eval (`--eval_every`).
- **Metal-Accelerated SfM, Turntable Mode & Monocular Priors**: Built-in zero-install `instantgs-sfm-metal` (wrapping `ColmapSparse.xcframework` from [`lanxinger/colmap-metal`](https://github.com/lanxinger/colmap-metal)) plus desktop `colmap-metal` `global_mapper` support, automatic SfM → neural pose fallback (**Depth Anything 3** / **VGGT-1B** on PyTorch MPS when SfM fails or registers `< 50%`, configurable via `--min-reg-frac` and `--neural-fallback-max-views`), **Turntable Mode (`--turntable`)** running foreground masking before posing (`--ImageReader.mask_path` on `colmap-metal`, feathered masked staging + original-RGB restore on `ColmapSparse` / neural pose), zero-LiDAR **Depth Anything V3** monocular depth (`pearson_disp`), and foreground auto-masking with **BiRefNet** (default) or fast **Apple Vision** (`--mask-backend vision`).
- **Interactive MetalFX Viewer & Compact Compression**: Real-time `instantgs-viewer` with **MetalFX Spatial & Temporal** upscaling, FP16 compact inference layout (`24 B/G`, `~36–40%` less VRAM, `18%` faster real-scene frame time), split-screen Ground Truth comparison, keyframe MP4 export, interactive `Edit Scene` tools (crop, brush delete, PCA auto-level, undo/redo), and Metal GPU **PlayCanvas SOG v3** k-means & Morton decimation, **Niantic SPZ v2**, `.splat`, and `.ply` export.

---

## Supported Inputs & Plinth Capture Pipeline

| Input | Handling |
| --- | --- |
| **Plinth iOS HEIC photos** | Native ImageIO/AVFoundation extractor (`instantgs-heic-extract`) reads orientation-matched images, embedded `AVDepthData`, EXIF/TIFF gravity metadata, and focal priors (plus sibling `_depth.TIF` / `_gravity.TXT` sidecars). Aligns world leveling and LiDAR metric scale after SfM and attaches `--gravity_reg`. |
| **Plinth `ARQuickScan.json`** | Direct native loader with embedded ARKit poses and depth maps; optional `--refine-arquickscan` runs Metal SIFT known-pose bundle adjustment via `instantgs-sfm-metal`. |
| **Unposed photo folders** | Auto-routes through built-in `ColmapSparse-Metal` (`2..256` images, `PINHOLE`/`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`) or desktop `colmap-metal` (`global_mapper`), with automatic fallback to neural `DA3`/`VGGT` pose estimation if SfM fails or registers `< --min-reg-frac` (default `50%`, `<= 64` views). Add `--turntable` to mask out static backgrounds before posing. |
| **Walkthrough videos (`.mov`/`.mp4`)** | Extracts sharp frames via `ffmpeg` + Laplacian variance binning, then runs SfM / neural poses and optional DA3 mono-depth. |
| **Polycam `keyframes/`** | Direct zero-conversion loader preferring `corrected_images`/`corrected_cameras` + LiDAR depth maps. |
| **Record3D (`metadata` + `rgbd/`)** | Direct loader with native macOS `libcompression` LZFSE `.depth` decoding and metric point-cloud init. |
| **COLMAP (`sparse/`)** | Binary (`.bin`) and text (`.txt`) sparse reconstructions with automatic lens undistortion (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `FULL_OPENCV`, fisheye models). |
| **Nerfstudio / ARKit `transforms.json`** | Single or paired `transforms_train.json` + `transforms_test.json` with optional `depth_file_path` and `masks/`. |
| **Trained scenes** | Direct drag-and-drop viewing and editing of `.sog` (v2/v3), `.spz` (v2), `.splat`, `.ply`, or trained model directories. |

---

## Plinth Splat Studio (`PlinthSplat.app`)

A native macOS 27+ SwiftUI + Metal 4.1 2-pane studio app built directly over `libinstantgs_metal.a`:

- **Empty & Photo Browser**: Drop any supported capture, video, photo folder, or splat scene (Live Photo companion `.mov` files ignored automatically when paired photos are dropped). Browse up to `512` thumbnails with **All / Needs Attention** SfM diagnostics (**Used**, **Used with doubts** for `<40` support points or `>2×` exposure shift, **Left out** for low detail / no overlap / unregistered) plus optional foreground mask overlays, and jump the Metal viewport directly to any camera (`⌘←` / `⌘→`, `⌘0` overview).
- **Zero-Python Native Pipeline**: Runs **motion-spaced video frame extraction** (`AVAssetReader` Y-plane motion & sharpness scan + `AVFoundation`), Plinth HEIC depth/gravity extraction (`instantgs-heic-extract`), foreground masking (**CoreML BiRefNet** or built-in **Apple Vision** — zero downloads or Python), **Apple Vision `VNFeaturePrintObservation` adaptive top-12..20 pair retrieval** for built-in `instantgs-sfm-metal` and desktop `colmap-metal` (`matches_importer`), monocular depth (**CoreML DA3**), Metal SfM (`instantgs-sfm-metal` / desktop `colmap-metal`), and C++ gravity/LiDAR scale alignment (`plinth_align.mm`) natively inside the app bundle. Python is only invoked for optional PyTorch MPS neural pose (`DA3-Pose` / `VGGT-1B`) fallback.
- **Configure**: Presets (*Fast Preview*, *Balanced 3DGS*, *High Quality*, *Surface & Mesh*, *Compact MCMC*), Image Size, `Match Color`, `Refine Principal Point`, and collapsible sections exposing SfM backend, ARKit pose refinement, DA3 mono-depth, BiRefNet auto-masking, EXIF exposure compensation, visual-hull floater culling (auto-enabled on `Turntable`), 2DGS/MCMC, BilaGrid, gravity prior, resume, and low-VRAM controls.
- **Working (Live Train)**: Zero-copy Metal 4.1 `MTKView` viewport (`RGB` / `Depth`, `Split GT` `⌘G`, clickable **3D camera frustums** `⌘K` with cyan selection highlight & sparse COLMAP preview, `FP16`, `Turntable`, `Snapshot` `⇧⌘S`) with live step checklist, ETA, metrics, SwiftUI `Charts` strip, Pause/Resume (`Space`), and on-demand Train/Test evaluation.
- **Ready (`Summary | Edit | Export`)**: Review test PSNR/SSIM and memory; switch seamlessly from live training into `Edit` (FP16 compact, Auto-Level, Recenter, AABB/Sphere crop, GPU Morton decimation, 10-level Undo/Redo); export **SOG v3**, **SPZ v2**, `.splat`, `.ply`, native **360° turntable MP4** (`AVAssetWriter` H.264, `720p`/`1080p`, `4s`/`6s`/`8s`), and photo-projected textured `.usdz` / `.glb` / `.obj` meshes with Quick Look preview, plus a sequential **Batch Queue** (`⇧⌘B`) for multi-folder unattended capture-to-export runs.

---

## Prerequisites & Build

- **Hardware / OS**: Apple Silicon Mac (M1/M2/M3/M4), **macOS 27+** with **Metal 4.1**
- **Toolchain**: Xcode 27+ Command Line Tools (`xcrun metal -std=metal4.1`)
- **Dependencies**:
  ```bash
  brew install cmake ninja glfw
  ```
- **Optional `colmap-metal`**: CMake auto-discovers `ColmapSparse.xcframework` via `-DINSTANTGS_COLMAP_SPARSE_DIR=...`, `$COLMAP_METAL_DIR`, or a local `colmap-metal` checkout and builds `instantgs-sfm-metal` (bundling `sift.metallib` and third-party notices into Studio).

Clone and build:

```bash
git clone https://github.com/lanxinger/plinth-splat.git
cd plinth-splat
cmake -S . -B build -G Ninja
cmake --build build -j
```

Build and launch **Plinth Splat** (macOS Studio app):

```bash
cmake --build build -j --target instantgs-studio
open build/PlinthSplat.app
```

> **Download prebuilt `v1.4.1` binaries:** Notarized & signed `PlinthSplat.app` (`.dmg` + `.zip`), `InstantGS.app`, arm64 CLI tarball (including `instantgs-sfm-metal`, `instantgs-heic-extract` & `instantgs-vision-mask`), and Python MPS wheel are published on the [v1.4.1 Release](https://github.com/lanxinger/plinth-splat/releases/tag/v1.4.1).

> **Compatibility note:** Existing CLI, CMake target, and Python module names (`instantgs-train`, `instantgs-viewer`, `instantgs-sfm-metal`, `instantgs-heic-extract`, `instantgs_metal`) are intentionally kept stable while the macOS Studio app ships as `PlinthSplat.app` (`it.plinth.splat`).

---

## Usage Examples

### One-command capture pipeline (`capture_to_splat.py`)

Exports `.ply`, `.splat`, `.spz`, `.sog` (v3), and `.usdz` by default (pass `--no-sog` or `--no-usdz` to skip):

```bash
# Plinth iOS HEIC folder (auto-extracts embedded depth & gravity, runs Metal SfM, trains)
python3 metal/scripts/capture_to_splat.py /path/to/heic_capture --out ./out/object

# Plinth ARQuickScan.json with Metal SIFT known-pose BA refinement
python3 metal/scripts/capture_to_splat.py /path/to/quickscan --out ./out/scan --refine-arquickscan

# Walkthrough video (extracts sharp frames, runs SfM + optional DA3 mono-depth)
python3 metal/scripts/capture_to_splat.py /path/to/walkthrough.mov --out ./out/video --video-fps 2

# Turntable capture (runs BiRefNet before posing to mask static background, reuses masks for training)
python3 metal/scripts/capture_to_splat.py /path/to/turntable_photos --out ./out/turntable --turntable
```

### Training CLI (`instantgs-train`)

```bash
# Quality Profile (7k iters, 11×11 D-SSIM, tail annealing, held-out eval + resume checkpoint)
./build/instantgs-train -s /path/to/scene -m ./out/scene_q7k --iterations 7000 --eval --eval_every 1000 --save_resume

# 2DGS surface reconstruction + photo-projected textured USDZ/GLB mesh
./build/instantgs-train -s /path/to/scene -m ./out/scene_mesh --2dgs --lambda_normal 0.05 \
  --mesh_texture --mesh_faces 40000 --export_usdz ./out/scene.usdz --export_mesh ./out/scene.glb

# Gradient-weighted 3DGS-MCMC + mass-preserving GPU decimation to SOG v3
./build/instantgs-train -s /path/to/scene -m ./out/scene_mcmc --mcmc --mcmc_cap 150000 \
  --decimate 100000 --export_sog ./out/scene_100k.sog

# Resume from a saved checkpoint
./build/instantgs-train -s /path/to/scene -m ./out/scene_q7k --resume ./out/scene_q7k --iterations 15000
```

### Native Metal Viewer (`instantgs-viewer`)

```bash
./build/instantgs-viewer -m ./out/scene_q7k
./build/instantgs-viewer ./out/scene_100k.sog --upscale 0.67 --upscale_mode temporal
./build/instantgs-viewer --train -s /path/to/scene -m ./out/live -r 2 --iterations 3000 --eval
```

### Python & PyTorch MPS (`instantgs_metal`)

```bash
uv venv --python python3.13 build/venv
uv pip install --python build/venv/bin/python pybind11 numpy torch
uv pip install --python build/venv/bin/python --no-build-isolation -e metal/python
```

```python
import torch.nn.functional as F
import instantgs_metal as igs

rast = igs.MetalGaussianRasterizer()
cam = igs.make_camera_params(w2c_T_flat16, campos3, tan_fovx, tan_fovy)
pred = rast(means3D, scales, rotations, opacities, sh_dc, sh_rest, cam, W, H)  # device="mps"
F.l1_loss(pred, target).backward()
```

---

## Verified Apple M4 Pro Benchmarks

Measured on **Apple M4 Pro (24 GB unified memory)**, macOS 27.4 / Metal 4.1. Held-out test metrics use unified native-GT evaluation at unclipped 3DGS tails (`compact_box_mult = 1.0`).

### Quality Profile vs. Brush v1.0.0 (`-r 1 --eval`)

| Scene (native res) | Run | Final P | Train (s) | it/s | Peak RSS | Test PSNR / SSIM | LPIPS (Alex) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `playroom` (`1264×832`) | Brush v1.0.0 7k (`f2d=0.3`) | 586,697 | 163.0 | 42.9 | 2,017 MB | 29.95 / 0.9103 | — |
| `playroom` (`1264×832`) | **Plinth Splat 7k (W14/W16)** | 873,977 | **72.28** | **96.9** | **1,734 MB** | **30.33 / 0.9099** | **0.1771** |
| `playroom` (`1264×832`) | **Plinth Splat 15k (W13)** | 740,130 | **137.46** | **109.1** | **1,557 MB** | **30.54 / 0.9124** | — |
| `truck` (`979×546`) | Brush v1.0.0 7k (`f2d=0.3`) | 1,193,262 | 242.0 | 28.9 | 2,305 MB | 24.34 / 0.8639 | — |
| `truck` (`979×546`) | **Plinth Splat 7k (W14/W16)** | 995,017 | **90.30** | **77.5** | **1,728 MB** | **24.30 / 0.8726** | **0.1150** |
| `truck` (`979×546`) | **Plinth Splat 15k (W13)** | 877,534 | **170.29** | **88.1** | **1,608 MB** | **24.71 / 0.8788** | — |
| `train` (`980×545`) | **Plinth Splat 7k (W14/W16)** | 1,286,927 | **114.70** | **61.0** | **2,164 MB** | **20.63 / 0.8047** | **0.1791** |
| `drjohnson` (`1332×876`) | **Plinth Splat 7k (W14/W16)** | 1,352,989 | **98.45** | **71.1** | **2,549 MB** | **29.37 / 0.9047** | **0.2024** |

### Metal 4.1 Throughput, SfM & Compression

| Benchmark | Result |
| --- | ---: |
| Inference `P=100k @ 1280×720` (`289,350` pairs) | **`0.686 ms`** (**`1,458.5 FPS`**) |
| Inference `P=1M @ 1280×720` (`2,896,920` pairs) | **`2.668 ms`** (**`374.8 FPS`**) |
| Training `P=100k @ 800×600` (`train-test`) | **`2.927 ms/it`** (**`341.7 it/s`**) |
| Training `P=100k @ 1280×720` (`train-test`) | **`3.860 ms/it`** (**`259.0 it/s`**) |
| Metal SfM (`ColmapSparse-Metal`, 12 real `truck` images) | **12/12 views, 4,714 pts, `6.95s`** |
| Metal SfM (`COLMAP-Metal-Global`, 12 real `truck` images) | **12/12 views, `8.27s`** |
| Compression (`playroom`, SH3, `329,717` G) | PLY `72.78 MB` → SPZ v2 `5.55 MB` (`13.11×`) → **SOG v3 `4.92 MB` (`15.07×`, `0.92s`)** → `100k` decimated **SOG v3 `1.51 MB` (`48.74×`, `0.27s`)** |

See [metal/README.md](metal/README.md) for full Wave 1–20 results, ablation notes, and low-VRAM benchmarks.

---

## Repository Layout & Tests

All Apple Silicon / Metal 4.1 code lives under `metal/` (plus `CMakeLists.txt` and ImGui's Metal backend). The original upstream Linux/CUDA reference implementation (`instantgs/`, `viewer/`, `train.py`, etc.) remains unmodified at the repo root for reference.

| Path | Contents |
| --- | --- |
| `metal/runtime/` | Metal 4.1 `MetalContext`, residency sets, uniform arenas, unified compute+blit encoder, `MTLSharedEvent` sync |
| `metal/shaders/` | Metal 4.1 kernels (`-std=metal4.1`): indirect dispatch, scan, radix sort, tile slicing, forward/backward, `11×11` D-SSIM, 2DGS, BilaGrid, TSDF, GPU image prep/undistortion, GPU SOG v3 k-means & decimation |
| `metal/rasterizer/` | `MetalRasterizer` inference & training pipelines |
| `metal/training/` | `MetalTrainer`, `DensityManager`, `LiveTrainSession`, MCMC, GPU KNN, structure tensor, SSIM evaluator |
| `metal/cli/` | `instantgs-train`, `instantgs-heic-extract`, `instantgs-sfm-metal`, `sfm_refine` (in-SfM `(cx, cy)` BA & P3P retry), COLMAP/transforms/Polycam/Record3D/ARQuickScan loaders, `ColorMatch` |
| `metal/viewer/` | Native `instantgs-viewer` with MetalFX Spatial/Temporal upscaling, live training, and `Edit Scene` |
| `metal/studio/` | Native SwiftUI + Metal 4.1 **Plinth Splat** macOS app (`PlinthSplat.app`, `it.plinth.splat`) and Obj-C++ bridge |
| `metal/common/` | `.sog` v3, `.spz` v2, `.splat`, quantized SH, QEM mesh decimation, photo-projected UV atlas, `.obj`/`.glb`/`.usdz` export |
| `metal/scripts/` | `capture_to_splat.py`, `neural_pose.py`, `auto_mask.py`, `fetch_tandt_db.py`, `benchmark_scenes.py`, `train_mps.py` |
| `metal/python/` | `instantgs_metal` package with pybind11 bindings and zero-copy PyTorch MPS autograd |
| `metal/homebrew/` | Homebrew formula (`instantgs-metal.rb`) for macOS arm64 |
| `metal/tests/` | Native verification suites (Phases 1–4, Waves 5–20, Studio engine, Python bindings) |

Run key verification suites with Metal GPU Shader Validation enabled:

```bash
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave19-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave20-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave22-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave23-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave24-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave25-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-studio-test
```

See [metal/README.md](metal/README.md#running-verification-suites) for the full test list.

---

## Credits & Upstream

Plinth Splat started as an Apple Silicon port of [**InstantGS**](https://github.com/jonggul2/InstantGS) by Jongyoon Kim and Jungdam Won (Seoul National University) and has since diverged into a full macOS / Metal 4.1 reconstruction engine and studio application. If you use the underlying InstantGS algorithm, please cite the original paper:

```bibtex
@misc{kim2026instantgs,
  title  = {{InstantGS}: Redesigning {3D} Gaussian Splatting for Subsecond Training},
  author = {Kim, Jongyoon and Won, Jungdam},
  year   = {2026},
  eprint = {2612.29510},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.29510}
}
```

Additional upstream projects, papers, and inspirations integrated or referenced here:
- [**colmap-metal**](https://github.com/lanxinger/colmap-metal) — Metal GPU SIFT + `ColmapSparse` & desktop `global_mapper` SfM
- [**PlayCanvas SOG v3**](https://github.com/playcanvas/splat-transform) — Compressed Gaussian scene format & over-unity opacity profile
- [**Niantic Scaniverse SPZ**](https://github.com/nianticlabs/spz) — Compact `.spz` v2 format
- [**Brush**](https://github.com/ArthurBrussee/brush) & [**Gossamer**](https://github.com/Fabric-Project/Gossamer) — Quality schedule, parallel tile slicing, UI & calibration inspirations
- **3D Gaussian Splatting**, **Mip-Splatting**, **2DGS**, **3DGS-MCMC**, **BilaGrid**, **Depth Anything V3**, **VGGT-1B**, **BiRefNet**, and **SAD-GS**

## License

Licensed under [Apache-2.0](LICENSE).
