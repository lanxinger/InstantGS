# Plinth Splat — Technical Reference & Wave Log (Metal 4.1)

See the repository root [README.md](../README.md) for the quick-start overview, Plinth ecosystem context, and credits. This document holds the detailed architecture notes, full CLI flag reference, and wave-by-wave Apple M4 Pro benchmark log for the native **Metal 4.1** (`-std=metal4.1`, macOS 27+) engine built on **MetalFX**, **unified memory (`MTLResourceStorageModeShared`)**, **ImageIO**, and **ImGui Metal**. All original upstream Linux/CUDA files remain untouched.

> **macOS version note:** Wave 7 / `0.5.0`+ targets **macOS 27+ (Metal 4.1)**. For the final Metal 3.1 release (macOS 14–26), see [v0.4.0-metal](https://github.com/lanxinger/plinth-splat/releases/tag/v0.4.0-metal).

## Architecture & Key Apple Silicon Adaptations

All Metal port code lives under `metal/` (plus `CMakeLists.txt` and ImGui's Metal backend under `viewer/third_party/imgui/backends/`):

| Directory | Contents |
| --- | --- |
| `metal/runtime/` | Native Metal 4.1 `MetalContext` (`MTL4CommandQueue`, pooled `MTL4CommandBuffer`/`MTL4CommandAllocator`/`MTL4ArgumentTable`, per-slot `MTLResidencySet` diffing, unified compute+blit encoder with explicit barriers, `MTLSharedEvent` timeline sync, `drain_residency()`), shared unified-memory `MetalBuffer` with `gpu_address()`, pipeline cache |
| `metal/shaders/` | Metal 4.1 kernels (`-std=metal4.1`): `prepare_indirect_dispatch`, prefix scan, 32-bit/64-bit WLMS radix sort, preprocess, compact tile binning, forward/depth/backward rasterizer, single-pass tiled L1+D-SSIM+L2 loss, fused Adam + FP16 `sh_rest` + GPU SH packer, GPU 3-NN KNN, multi-scale structure tensor, densification/pruning/Morton reorder, viewer overlays |
| `metal/rasterizer/` | `MetalRasterizer` (inference & training forward/backward, scan, radix sort, GPU quantized `sh_rest` packer) |
| `metal/training/` | `MetalTrainer`, `DensityManager`, `LiveTrainSession`, GPU KNN, multi-scale structure tensor, training schedules, GPU 11×11 SSIM evaluator |
| `metal/cli/` | Unified COLMAP (`.bin`/`.txt`/`points3D.ply`) + Nerfstudio/Instant-NGP `transforms.json` loader (lens undistortion, binary/alpha masks, conservative mask mips, `ViewImageCache` LRU) and standalone `instantgs-train` CLI |
| `metal/viewer/` | Native `instantgs-viewer` (Splats / Depth / Initial Points / Ellipsoids, double-buffered texture ring, **MetalFX Spatial & Temporal** upscaling `--upscale` / `--upscale_mode spatial\|temporal`, `MTLSharedEvent` GPU-to-GPU sync, direct `.spz`/`.splat`/`.ply` opening, drag-and-drop hot-reload, exposure/gamma controls, `[B]` keyframe path editor + `--keyframes`, camera frustums, headless PNG & MP4 export, zero-copy live training with masks/appearance/bilagrid/2DGS/low-VRAM, live loss/PSNR sparkline, split-screen GT comparison, `[M]` Quant8/FP32 toggle, VRAM readout, opacity/scale filters) |
| `metal/homebrew/` | Homebrew formula (`instantgs-metal.rb`) for macOS arm64 |
| `metal/tests/` | Fourteen native verification & benchmark suites (Phases 1–4 + Waves 5–14) and Python/PyTorch MPS tests |
| `metal/macos/` | Native macOS `InstantGS.app` bundle (`Info.plist`, `build_app_bundle.sh` icon generator + ad-hoc signing) |
| `metal/studio/` | Native **SwiftUI + Metal 4.1** macOS Studio app (`PlinthSplat.app`, `it.plinth.splat`) covering the full pipeline from input ingest & DA3/video preprocessing to live training, charts, editing, and multi-format exports |
| `metal/common/` | Pure-C++ InstantGS block-quantized `sh_rest` encoder/decoder, `.splat` / Niantic `.spz` v2 exporters & loaders, and GPU TSDF + Marching Tetrahedra `.obj` / `.glb` / `.usdz` mesh exporter |
| `metal/python/` | Installable package (`pyproject.toml` + `setup.py` + `README.md`) with pybind11 bindings (`_instantgs_metal`) and zero-copy PyTorch MPS `MetalGaussianRasterizer` autograd wrapper |
| `metal/scripts/` | One-command Apple capture pipeline (`capture_to_splat.py`), selective HTTP Range dataset downloader (`fetch_tandt_db.py`), multi-scene benchmark runner (`benchmark_scenes.py`), and PyTorch MPS trainer (`train_mps.py`) |

Key optimizations for Apple Silicon:
- **No decoupled lookback + 32-bit packed tile-depth sort**: hierarchical threadgroup-safe exclusive prefix scan and double-buffered 4-pass **32-bit packed `(tile_id, fp32_prefix_depth)`** stable WLMS radix sort (`num_tiles <= 65,535`, ~4K resolution) with automatic fallback to 64-bit (`uchar` counts + `simd_ballot` histogram pre-aggregation).
- **Cache-localized AoS SIMD backward rasterizer**: `kSubBatch = 32`, `sg_max_c` sub-batch skip, geometry `simd_any(geom_hit)` skip, division-free `(w * 5958) >> 16` flush indexing, and AoS `[P, 11]` `projected_grads` atomics.
- **Single-pass tiled fused loss**: threadgroup-tiled L1 + 3×3 D-SSIM + L2 loss with cached `s_ssim[8][16]`, emitting scalar loss and MSE in one pass without intermediate global buffers.
- **Single-encoder command-buffer fusion**: encodes `forward_render -> loss -> backward_render -> backward_preprocess -> adam` onto one `MTLComputeCommandEncoder`.
- **FP16 scaled `sh_rest` Adam moments**: cuts `sh_rest` optimizer state memory by 50% with matching quality (toggleable via `--fp32_sh_moments`).
- **GPU block-quantized `sh_rest` packer**: `pack_sh_rest_quantized` matches the CPU `quantize_sh_rest()` encoder byte-for-byte.
- **Zero-copy live training**: `LiveTrainSession` trains directly on the same unified-memory buffers rendered by `instantgs-viewer` at interactive frame rates.
- **Wave 5 capture, masked training & low-memory runtime**:
  - **Unified dataset & undistortion loader**: auto-detects COLMAP or `transforms.json` (single or paired `transforms_train.json`/`transforms_test.json`, OpenGL→OpenCV pose conversion, dynamic ASCII/binary PLY reader, deterministic 10k fallback init) and undistorts `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, and `OPENCV_FISHEYE` frames with automatic border validity masking.
  - **Masked training & evaluation**: external binary masks (`--masks DIR|none`), RGBA alpha masks (`--alpha_masks` with un-premultiply), and `--invert_masks`, backed by exact 3-state zero-leakage fused L1 + 3×3 D-SSIM + L2 loss, masked 11×11 SSIM/PSNR, masked `accumulate_freq_stats`, conservative 2×2 erosion mask mips, and zero-grad tile/pixel early-exit in `backward_render` (`kSubBatch = 32` + `sg_geom_mask`).
  - **Per-camera affine appearance & decoupled opacity regularization**: optional per-view 3×4 affine color compensation (`--appearance`) and AdamW-style decoupled opacity regularization (`--lambda_opacity_reg`).
  - **`@autoreleasepool` draining & low-VRAM mode**: drains autoreleased `MTLCommandBuffer`/`MTLComputeCommandEncoder` objects per dispatch/iteration, compacts/reorders large SH buffers sequentially in 2 stages, computes structure-tensor maps lazily per view, fuses `B = 1` steps into one encoder, and adds `--low_vram` / `--image_cache_mb` LRU streaming — cutting `truck -r 1 3000` peak RSS by **72–74%** (`10,833 MB → 2,824–3,016 MB`) and `playroom -r 2 3000` to **`578 MB`**.
- **Wave 6 quality, Apple capture & async runtime**:
  - **Mip-Splatting anti-aliased rendering**: configurable 2D Mip filter (`--filter_2d_var`, default `0.1`, viewer selector `Mip 0.1` | `EWA 0.3` | `Off`) + 3D smoothing filter (`--mip_splatting`, `--mip_3d_filter_size`, exact backward scale + opacity compensation gradients, and baked export into `.ply`/`.splat`/`.spz`).
  - **Depth supervision (`--depths`)**: ingests iPhone LiDAR / Polycam / ARKit / Depth Anything maps alongside `transforms.json` (`depth_file_path`, `depth_unit_scale_factor`) and COLMAP (16-bit PNG/TIFF via raw `CGDataProviderCopyData`, `.npy`, `.pfm`, discontinuity-safe downscale/mips/undistortion, LRU streaming), with differentiable expected depth rendering and 4 loss modes (`inv`, `metric`, `pearson`, `pearson_disp`), masked zero-leakage, and exponential weight decay.
  - **Async `B=1` GPU pipelining**: overlaps `cb2(t)` execution with CPU view selection/decoding and `cb1(t+1)` submission (`--async_pipeline` ON by default, `--no_async_pipeline` opt-out; `flush_async()` at all sync boundaries).
- **Wave 7 native Metal 4.1 runtime, GPU-driven indirect pipeline & MetalFX**:
  - **Native Metal 4.1 command & residency stack**: shaders compile with `-std=metal4.1`; `MetalContext` runs on `MTL4CommandQueue`, a 6-slot pool of reusable `MTL4CommandBuffer` + `MTL4CommandAllocator` + `MTL4ArgumentTable` + growing 256 KB uniform arenas, per-slot `MTLResidencySet` diffing with ARC-retained allocations, `MTLSharedEvent` timeline synchronization (`commit_async_signal` / `wait_completed`), unified compute+blit encoder (`encode_fill_buffer`, `encode_copy_buffer`, explicit intra-encoder & inter-encoder barriers), and `drain_residency()` cleanup after large buffer reshapes (legacy `MTLCommandQueue` retained only for ImGui/MetalFX presentation).
  - **Single-command-buffer GPU-driven indirect pipeline**: `prepare_indirect_dispatch` (1 thread) populates scan, radix-sort, duplicate, and tile-range `DispatchArgs16` buffers on the GPU, eliminating the `cb1 → CPU → cb2` stall for both inference (`render_to_buffer`, `render_to_texture`, `render_depth_to_texture`, with 64-bit sort fallback for `num_tiles > 65,535`) and `B=1` training (sync & async) with automatic overflow detection, capacity growth, and sync replay.
  - **Concurrent compute waves & inline blits**: runs Adam (`adam_step_geometry_dc` + `adam_step_sh_rest_*` + `adam_step_appearance`), `B>1` accumulate/scale, and densification `compact_all` / `reorder_morton` Stage 1 concurrently inside one `MTL4ComputeCommandEncoder` with inline `fillBuffer:`/`copyFromBuffer:` blits.
  - **MetalFX spatial upscaling & GPU-to-GPU sync**: `instantgs-viewer` links `MetalFX` (`MTLFXSpatialScaler`, perceptual mode, private textures) with `--upscale FLOAT` (`0.5..1.0`) and an in-UI selector (`Off | 0.67x | 0.5x`), synchronized via `MTLSharedEvent` across interactive, headless PNG, and video export paths.
- **Wave 8 bilateral grid, 2DGS/normals, TSDF/USDZ & MetalFX Temporal**:
  - **Double-buffered viewer textures & MetalFX Temporal (`--upscale_mode temporal`)**: 2-slot ring (`splat_tex[2]`, `splat_low_tex[2]`, `depth_low_tex[2]`, `motion_low_tex[2]`) with per-slot `present_done_ev` sync overlaps compute with presentation; single-pass `render_forward_temporal_gbuffer` emits `RGBA8Unorm` color, `R32Float` NDC depth, and `RG16Float` pixel motion vectors fed into `MTLFXTemporalScaler` with 8-sample Halton jitter and automatic camera-cut/resize/live-train reset.
  - **Per-view 3D bilateral grid (`--bilagrid`)**: `16×16×8×12` affine color compensation per view with exact analytical luma-guidance chain-rule backward, 3D finite-difference TV smoothness (`--bilagrid_tv`), and indirect-overflow-gated Adam (`--bilagrid_lr`).
  - **2DGS planar disks (`--2dgs`) & depth-normal consistency (`--lambda_normal`)**: rank-2 tangent disks (`s_eff.z = 0`, `grad_scales_raw.z = 0`), analytical camera-facing normals (`compute_projected_normals`), depth+normal forward/backward rasterization, and exact `loss_normal_consistency` rotation + depth gradients.
  - **GPU TSDF + Marching Tetrahedra & `.obj` / `.glb` / `.usdz` export**: `tsdf_integrate` kernel + 6-tetrahedra extraction with edge-key deduplication, glTF 2.0 binary `.glb`, and 64-byte-aligned store-only `.usdz` (`UsdPreviewSurface` + `primvars:displayColor`, verified by Apple `/usr/bin/usdchecker`).
  - **One-command Apple capture pipeline (`metal/scripts/capture_to_splat.py`)**: auto-detects Polycam / ARKit / Object Capture / Record3D / Nerfstudio (`transforms.json`) / COLMAP, converts Record3D `metadata` + `rgbd/`, auto-enables `--mip_splatting`, `--depths`, `--bilagrid`, and `--low_vram`, and outputs `.ply`, `.splat`, `.spz`, and `.usdz`.
- **Wave 9 speed, MCMC, over-unity decimation, textured meshes, viewer editing & macOS app**:
  - **Zero-atomic `--bilagrid` backward**: splits backward into `bilagrid_backward_pixels` + `bilagrid_backward_grid` (1 `16×16` threadgroup per grid vertex, `simd_sum` reduction, zero global atomics), cutting `truck -r 1 1k --bilagrid` time by **`35.5%`** (`36.68s → 23.65s`, **`1.55×` faster**).
  - **Apple Accelerate AMX (`cblas_sgemm`) SOG v3 SH k-means**: packs subset vectors and computes Lloyd distances on Apple Silicon AMX, cutting `playroom` SH3 `.sog` export time from **`4.80s → 0.95s` (`5.05×` faster)**.
  - **3DGS-MCMC densification (`--mcmc`, `--mcmc_cap`, `--mcmc_noise_lr`)**: dead-Gaussian relocation with Eq. 9 opacity conservation & exact binomial scale multiplier, budget-controlled growth hard-capped at `mcmc_cap`, and opacity-gated anisotropic PCG+Box-Muller noise injection (`step_scale` clamped at `0.5`).
  - **SOG v3 over-unity opacity (`A > 1`) & mass-preserving decimation (`--decimate N`)**: preserves linear opacity up to `1.5625` in `.sog` v3 and renders the SOG v3 §3.6 opaque-core profile (`c = 3.0`) directly in `preprocess.metal`/`forward.metal`; `decimate_gaussians` merges Morton-window neighborhoods with Jacobi 3×3 covariance matching (`341k → 100k` in `0.04s`, **`1.48 MB` `.sog` = `51.78×` vs PLY**).
  - **QEM mesh decimation & UV atlas texture baking (`--mesh_faces`, `--mesh_texture`, `--mesh_atlas_res`)**: Garland–Heckbert quadric decimation (boundary penalty + normal-flip rejection), unwelded right-triangle grid UV atlas with TSDF trilinear color bake + 2-pass gutter dilation + `ImageIO` JPEG (`q=0.88`), textured `.glb` (`TEXCOORD_0` + `baseColorTexture`), and 64-byte-aligned textured `.usdz` (`UsdUVTexture` sRGB, verified by `/usr/bin/usdchecker`).
  - **Interactive viewer cleanup & editing (`Edit Scene`)**: collapsible view-mode editor with lightweight `alive + similarity transform` undo/redo (`Cmd+Z` / `Cmd+Shift+Z`, max 10), AABB/sphere crop overlay (`Crop Inside` / `Crop Outside`), `Shift+LMB` brush delete with HiDPI reticle, PCA `Auto-Level`, `Recenter`, `Scale 0.5x`/`2x`, and edited `.sog`/`.spz`/`.splat`/`.ply` re-export.
  - **Video-to-splat (`capture_to_splat.py <video.mov>`)**: extracts sharp frames via `ffmpeg` + NumPy Laplacian variance temporal binning (`--video-fps`, `--max-frames`), invokes COLMAP SfM when installed (with clear `brew install colmap` message preserving extracted frames if absent), and forwards `--mcmc`, `--decimate`, and `--mesh-texture`.
  - **Native macOS `InstantGS.app` bundle**: `cmake --build build --target instantgs-app` packages `instantgs-viewer`, metallib, fonts, generated `AppIcon.icns`, `Info.plist` (`.sog`/`.spz`/`.splat`/`.ply` document types, `LSMinimumSystemVersion 27.0`), `kAEOpenDocuments` handler, zero-arg welcome screen with `NSOpenPanel`, and ad-hoc `codesign`.
- **Wave 10 Apple Silicon speed, compact FP16 viewer & interactive handoff**:
  - **FP16 compact inference layout (`CompactGaussianHalf`, 24 B)**: keeps FP32 `means3D` while packing `scales_raw`, `opacity_lin`, `rotations`, and `sh_dc` into half-precision (`preprocess_gaussians_compact`, `--fp16` default in view mode / `--no-fp16` opt-out, live `[F]` toggle button, training guard throwing in compact mode). Cuts 1M SH0 VRAM from **`53.4 → 34.3 MB` (`-35.7%`, `-40.0%` with `opacity_linear`)**, maintains **`62.4–69.3 dB` color / `76.4–80.0 dB` depth parity** across 3DGS/2DGS/over-unity scenes, and speeds up real-scene `playroom` (`329,717` G, SH3) viewer frame time by **`18%`** (`1.009 → 0.855 ms`).
  - **Metal GPU SOG v3 SH k-means & GPU Morton decimation (`sog_gpu.metal`)**: tiled zero-distance-matrix `sog_kmeans_assign_tiled` (2-level coarse+batched fine assignment with 16-slice `dispatch_apply` Level-1 centroid accumulation), `sog_compute_morton_63` (shared `morton_order_gpu` helper used by both `export_sog` and `decimate_gaussians`), and `sog_decimate_merge` (Jacobi 3×3 covariance merge, 2DGS axis-2 flattening, over-unity `A > 1` propagation). Runs **`1M → 250k` SH3 decimation in `0.033s`**, `playroom` `327k → 100k` in **`0.02s`** (`2×` faster than Wave 9 CPU) + **`0.25s`** `.sog` (`1.51 MB`, **`48.74×` vs PLY**), `playroom` `330k` SH3 `.sog` in **`0.92s`**, and `1M` SH3 GPU `.sog` (`K=4096, webp=0`) in **`0.957s`**.
  - **Live Training → Edit handoff & one-click textured TSDF mesh export**: Live Training panel gains a 3rd row (`Edit`, `USDZ`, `GLB`); `Edit` flushes async training, switches to FP32 `sh_rest`, bakes 3D Mip filter + 2DGS flattening into host `EditState`, and opens `Edit Scene` directly. Both Live Training and `Edit Scene` panels trigger textured TSDF `.usdz`/`.glb` export (`res=192, views=48, faces=40k, atlas=2048`) with RAII `compact_fp16` disable/restore.
- **Wave 11 geometry, quality & mesh realism**:
  - **Multi-view photo-projected UV texture baking (`mesh_depth_vs/fs` + `mesh_project_view_atlas`)**: renders exact hardware `R32Float`+`Depth32Float` mesh visibility maps per view and projects camera images (`u8` GT photos during CLI/live training, rendered views in view mode) onto the QEM mesh UV atlas with cosine⁴ × inverse-square-distance × border-fade weighting, mask rejection, TSDF/vertex fallback, and 4-pass gutter dilation (`--no_photo_bake` opts back into TSDF voxel color). On `playroom` (`39,999` tris, `2048` atlas), photo-projected bake runs in **`7.57s`** (faster than Wave 9 CPU TSDF bake `8.22s`), producing `6.31 MB` `.glb` / `12.41 MB` `.usdz` (`usdchecker`: Success).
  - **2DGS depth-distortion regularization (`--lambda_distort`, default `2.0` under `--2dgs`, `--distort_from_iter 300`)**: computes exact, order-invariant West/Welford weighted L2 distortion `dist_meta` (`float2(m_mean, V_dist)`, $L = 2WV = \sum_{i,j} w_i w_j (m_i - m_j)^2$) in `render_forward_training_depth_normal` and analytical depth+opacity+position+scale+rotation gradients in `backward_render_depth_normal` with mask zero-leakage (`cos = 0.9982–1.0000` vs central FD, `1080p` same-bucket tie `cos = 0.99911`, `mask_leak = 0.0`), collapsing separated translucent layers (`z_gap 1.600 → 0.105`) and boosting `playroom --2dgs` test quality **`28.08 / 0.8830 → 28.23 / 0.8893`**.
  - **Gradient-weighted 3DGS-MCMC (`--mcmc_grad_weight`, default `1.0`)**: weights live parent sampling by `opacity × (norm_screen_grad + 0.05)^w` (cleanly falling back to opacity-only when `denom == 0` or `w == 0`). On `playroom -r 2 1k --mcmc --mcmc_cap 150000`, test PSNR jumps **`26.19 → 27.53 dB` (`+1.34 dB`)** and test SSIM **`0.8555 → 0.8695` (`+0.0140`)** at the same `150k` splat budget (`4.59s`, `473 MB`).
  - **Zero-LiDAR monocular depth in `capture_to_splat.py`**: runs **Depth Anything V3** (`depth-anything/DA3MONO-LARGE` via CoreML `.mlpackage` or PyTorch MPS, `--mono-depth auto|on|off`, `--depth-model`, `--depth-coreml`, `--depth-batch`) when captures lack sensor depth, converts positive depth → float32 disparity `.npy`, and automatically feeds `--depths <dir> --depth_mode pearson_disp --lambda_depth <F>` into `instantgs-train`.
- **BiRefNet foreground auto-masking (`metal/scripts/auto_mask.py`, `capture_to_splat.py`, `PlinthSplat.app`)**: generates content-hashed binary `0/255` (or `--soft`) foreground masks via `ZhengPeng7/BiRefNet`, `BiRefNet_lite`, or `BiRefNet_HR` on Apple Silicon MPS (optional CoreML `.mlpackage` via `--mask-coreml`; install MPS deps with `pip install transformers timm einops kornia`), emits canonical `.birefnet_cache_manifest.json` (`mask_map`) resolved collision-safely across COLMAP, `transforms.json`, Polycam, and Record3D loaders in `colmap_loader.mm`, and supports `--auto-mask off|on|auto`, `--mask-model`, `--mask-res`, `--mask-batch`, `--mask-threshold`, `--mask-dilate`, `--mask-erode`, `--mask-soft`, and `--invert-masks` (applied solely at train time with zero double-inversion).
- **4× smaller training image footprint**: `ColmapView` targets and progressive mips are stored as `uint8_t` CHW and decoded on the fly in `loss_fused_l1_ssim_u8`, `eval_ssim_11x11_u8`, and `st_u8_to_f32`, unlocking full-resolution (`-r 1`, `1957×1091`) training on 24 GB unified memory.
- **Compressed export formats**: `.splat` (32 B/Gaussian web-viewer format, importance-sorted) and Niantic Scaniverse `.spz` v2 (gzip-compressed fixed-point + bucket-quantized SH via system `libz`), both directly viewable in `instantgs-viewer`.

## Prerequisites & Build

- **Hardware / OS**: Apple Silicon Mac (M1/M2/M3/M4), **macOS 27+** with **Metal 4.1** (use `v0.4.0-metal` for Metal 3.1)
- **Toolchain**: Xcode 27+ Command Line Tools + Metal 4.1 compiler (`xcrun metal -std=metal4.1`)
- **Dependencies** (or install directly from the included Homebrew formula):
  ```bash
  brew install cmake ninja glfw
  # Or install via a local Homebrew tap using metal/homebrew/instantgs-metal.rb:
  brew tap-new --no-git local/instantgs
  cp metal/homebrew/instantgs-metal.rb "$(brew --repository local/instantgs)/Formula/"
  brew install local/instantgs/instantgs-metal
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
- `instantgs-metal-wave5-test` — Wave 5 masked loss/SSIM/training, `OPENCV` undistortion + border mask, `transforms.json` + mask mips, affine appearance FD, decoupled opacity reg & low-VRAM LRU parity
- `instantgs-metal-wave6-test` — Wave 6 Mip-Splatting 3D+2D FD & baked PLY reload, expected depth forward + 4-mode FD + mask zero-leakage, depth-supervised convergence, PNG16/NPY/PFM loader + LRU + OOB checks, and async `B=1` parity & throughput
- `instantgs-metal-wave7-test` — Wave 7 Metal 4.1 runtime & inline blit, single-CB indirect inference (+ forced overflow & `P=0`), single-CB indirect `B=1` training (sync/async + overflow replay), and throughput benchmarks
- `instantgs-metal-wave8-test` — Wave 8 BilaGrid FD/TV/vignetting, 2DGS/normals, TSDF+OBJ/GLB/USDZ + `usdchecker`, MetalFX Temporal G-buffer, and SOG v3 round-trips
- `instantgs-metal-wave9-test` — Wave 9 zero-atomic BilaGrid FD + 1080p timing, AMX SOG v3 SH3 round-trip, 3DGS-MCMC relocation/noise/cap, over-unity `A=1.5` opaque-core + `decimate_gaussians`, and QEM + UV atlas + textured GLB/USDZ (`usdchecker`)
- `instantgs-metal-wave10-test` — Wave 10 FP16 compact inference parity/VRAM/training guard + 1M bench, GPU SOG v3 k-means parity & 1M timing, GPU Morton decimation parity & `1M→250k` bench, and FP16→FP32 textured TSDF `.usdz`/`.glb` (`usdchecker`) + headless `--fp16`/`--no-fp16` viewer checks
- `instantgs-metal-wave11-test` — Wave 11 multi-view photo-projected UV baking & occlusion test (`usdchecker`), 2DGS depth-distortion FD + mask zero-leakage + 2-layer collapse, gradient-weighted 3DGS-MCMC sampling bias/fallback, and `capture_to_splat.py` DA3 disparity `.npy` loader check
- `instantgs-metal-wave16-test` — Wave 16 parallel tile-list slicing parity & overflow straddle checks
- `instantgs-metal-wave17-test` — Wave 17 principal point `(cx, cy)` FD + recovery + `IGSQ` round-trip, GPU EMA exact math, and linear-light `ColorMatch` tests
- `instantgs-metal-wave19-test` — Wave 19 Plinth iOS HEIC auxiliary `AVDepthData` + EXIF/TIFF gravity round-trips (`1, 6, 3, 8`), sidecar `_depth.TIF`/`_gravity.TXT`, native `ARQuickScan.json` loader + training, SO(3) gravity prior FD/convergence, and `instantgs-heic-extract` CLI probe
- `instantgs-heic-extract` — native macOS ImageIO/AVFoundation CLI tool for probing and batch-extracting oriented JPEGs, float32 `.npy` depth maps, and Plinth gravity vectors
- `instantgs-sfm-metal` — optional built-in Metal GPU SIFT + Accelerate Sparse BA SfM CLI (powered by `ColmapSparse` from [`lanxinger/colmap-metal`](https://github.com/lanxinger/colmap-metal), zero Homebrew deps, live `SFM_PROGRESS` callbacks, cooperative cancellation, and `ARQuickScan.json` known-pose BA refinement)
- `instantgs-metal-wave20-test` — Wave 20 real-image `truck` SfM verification for built-in `ColmapSparse-Metal`, Plinth sidecar `000001.jpg` remapping, and desktop `colmap-metal` `global_mapper`
- `instantgs-app` — builds and ad-hoc signs `build/InstantGS.app` (`cmake --build build --target instantgs-app`)
- `instantgs-studio` — builds and ad-hoc signs the native SwiftUI **Plinth Splat** app (`build/PlinthSplat.app`, `it.plinth.splat`, `cmake --build build --target instantgs-studio`)
- `instantgs-studio-test` — end-to-end verification of `IGSStudioEngine` (probe, live 2DGS+distort training, RGB/Depth/GT Metal texture rendering, Train/Test eval, Live→Edit handoff, crop/undo/redo/GPU decimate, `.sog`/`.spz`/`.splat`/`.ply`/`.usdz`/`.glb` export + `usdchecker` + `.sog` reload)

## Training CLI (`instantgs-train`)

Supported dataset inputs:
- **COLMAP**: binary (`sparse/0/{cameras,images,points3D}.bin`) and text (`sparse/0/{cameras,images,points3D}.txt`), plus `sparse/` and `points3D.ply` fallback
- **Nerfstudio / Instant-NGP / Polycam**: `transforms.json` or paired `transforms_train.json` + `transforms_test.json` (OpenGL→OpenCV `c2w`, dynamic ASCII/binary `ply_file_path` or `points3D.ply`, or deterministic 10k-point fallback)
- Camera models: `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `OPENCV_FISHEYE` (automatically undistorted with border masking unless `--no_undistort` is set)
- Pre-downscaled folders (`images_2`, `images_4`, `images_8`), case-insensitive extension lookup, mixed portrait/landscape resolutions across views, binary/alpha masks (`masks/` auto-detected or `--masks DIR`), and automatic progressive training (`quarter -> half -> full`)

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
| `--eval` | off | Hold out every 8th camera for test PSNR and 11×11 SSIM evaluation |
| `-w`, `--white_background` | off | Use white background instead of black |
| `--compact_box_mult` | `0.25` | Compact tile-culling box multiplier |
| `--lambda_dssim` | `0.2` | D-SSIM loss weight (`lambda_l1 = 1 - lambda_dssim`) |
| `--lambda_opacity_reg` | `0.0` | Decoupled AdamW-style opacity regularization (try `0.01–0.03` to trim floaters) |
| `--lambda_scale_reg` | `1e-7` | Scale regularization during densification |
| `--masks DIR\|none` | auto (`masks/`) | Binary mask directory (`0` = ignore, `255` = valid); `none` disables auto-detection |
| `--alpha_masks` | off | Extract validity mask from RGBA alpha channel (un-premultiplies RGB) |
| `--invert_masks` | off | Invert binary/alpha masks (`0` = valid, `255` = ignore) |
| `--no_undistort` | off | Disable automatic lens undistortion and use pinhole approximation |
| `--native_pp` | off | Keep off-center `(cx, cy)` principal point natively in projection instead of remapping pinhole images |
| `--eval_every N` | `0` (off) | Evaluate held-out test PSNR & `11×11` SSIM every `N` iterations |
| `--resume DIR\|PLY` | off | Resume training from a model folder, iteration directory, or `point_cloud.ply` (restores `optimizer.bin` if present) |
| `--save_resume` | off | Save `optimizer.bin` (FP16/FP32 moments, step, optional BilaGrid/appearance state) alongside `point_cloud.ply` |
| `--appearance` | off | Enable per-camera 3×4 affine color compensation (`--appearance_lr`, `--appearance_reg`) |
| `--mip_splatting` | off | Enable 3D Mip-Splatting smoothing filter (baked into exported `.ply`/`.splat`/`.spz`) |
| `--mip_3d_filter_size` | `0.2` | 3D smoothing filter kernel variance multiplier |
| `--filter_2d_var` | `0.1` | 2D screen-space Mip/EWA low-pass variance (`0.1` Mip, `0.3` EWA, `0` off) |
| `--depths DIR\|none` | off | Depth map directory (16-bit PNG/TIFF, `.npy`, `.pfm`) or `transforms.json` `depth_file_path` |
| `--depth_mode` | `inv` | Depth loss mode: `inv`, `metric`, `pearson`, or `pearson_disp` |
| `--lambda_depth` | `0.0` | Initial depth loss weight (decays exponentially via `--depth_decay`) |
| `--depth_decay` | `0.1` | Final-to-initial weight ratio for exponential decay toward `lambda_depth * depth_decay` over the run |
| `--depth_scale` | `0` (auto) | Divisor converting raw depth values to scene units (e.g. `1000` for mm→m; `0` uses JSON `depth_unit_scale_factor` or defaults) |
| `--async_pipeline` / `--no_async_pipeline` | on | Double-buffer `B=1` GPU training steps in flight (`--no_async_pipeline` forces sync) |
| `--no_tile_slicing` | off (`ON`) | Disable parallel tile-list slicing (`> 512` splats/tile) for straggler tiles |
| `--opt_pp` | off | Refine per-camera principal point `(cx, cy)` (`±1% max(W,H)` clamp, saved via `IGSQ` tag; works standalone or with `--opt_poses`) |
| `--pp_lr F` | `0.25` | Initial principal-point learning rate in px/step (decays exponentially to `0.01`) |
| `--ema_final` | off | Average log-scales & opacity logits via EMA (`decay=0.98`) over the final 25% of iterations (after densification) |
| `--color_match` | off | Linear-light Cauchy-IRLS exposure & white-balance pre-pass across training views (requires resident full-res images; warn w/ `--low_vram`) |
| `--exif_exposure` | off | Normalize handheld/turntable exposure drift using iOS EXIF EV100 (`ExposureTime`, `FNumber`, `ISOSpeedRatings`) with shoulder-preserving sRGB↔linear LUT |
| `--visual_hull_cull` | off | Periodically project Gaussians against foreground masks (`±4 px` 5-point conservative check) to prune background floaters outside the object silhouette |
| `--visual_hull_every N` | `500` | Visual-hull pruning interval in iterations (min `50`) |
| `--low_vram` / `--image_cache_mb N` | off (`0`) | Stream full-res images via bounded LRU cache (`--low_vram` = `384 MB`) |
| `--densify_until_iter` | auto | Stop densification after iteration `N` (Quality mode scales to `min(iters*0.6, 15000)`) |
| `--quality` / `--fast_preset` | auto (`>= 2500`) | Force Quality (Brush-inspired calmer Adam, `11×11` D-SSIM, scaled schedule, `cbm→1.0`) or Fast (legacy 1k) profile |
| `--fast_ssim` | off (`11×11` ON) | Use faster `3×3` fused D-SSIM loss instead of separable `11×11` Gaussian D-SSIM (`σ=1.5`) |
| `--no_anneal_cbm` | off (anneal ON) | Keep `compact_box_mult` fixed instead of annealing `0.25 → 1.0` over the final `[80%, 95%]` of steps |
| `--no_mip_splatting` | off | Explicitly disable default 3D Mip-Splatting in Quality mode |
| `--bg_noise F` | `0.05` (Quality) | Per-step uniform background jitter amplitude in `[0, 0.5]` during training (clean background at eval) |
| `--prune_max_scale` | `0.0` | Prune Gaussians larger than `F * cameras_extent` (`0` = disabled) |
| `--max_gaussians` | `2000000` | Hard cap on Gaussian count during densification |
| `--batch_size` | auto | Fixed mini-batch size (`1..8`); overrides progressive batch schedule |
| `--progressive` / `--no_progressive` | auto (`>= 800`) | Enable/disable `quarter -> half -> full` resolution training |
| `--fp32_sh_moments` | off | Use FP32 instead of FP16 scaled `sh_rest` Adam moments |
| `--sh_degree` | `3` | Maximum spherical harmonics degree (`0..3`) |
| `--export_splat PATH` | off | Export antimatter15 / web-viewer `.splat` (32 B/Gaussian) |
| `--export_spz PATH` | off | Export Niantic Scaniverse `.spz` v2 (gzip via `libz`) |
| `--export_sog PATH` | off | Export PlayCanvas **SOG v3** (`.sog` ZIP bundle, or directory / `meta.json`; static `libwebp` lossless, ImageIO PNG fallback) |
| `--sog_palette N` | `0` (auto) | Fixed SH palette size for `--export_sog` (`0` = exact for `P <= 1024`, up to `16384` auto, max `262144`) |
| `--decimate N` | `0` (off) | Mass-preserving Morton-window decimation before `.sog`/`.spz`/`.splat` export (keeps full-res PLY; emits over-unity `A > 1` in `.sog` v3) |
| `--mcmc` | off | Enable 3DGS-MCMC relocation densification (defaults `--lambda_opacity_reg 5e-4`, keeps `--lambda_scale_reg 1e-7`) |
| `--mcmc_cap N` | `500000` | Hard Gaussian cap for `--mcmc` |
| `--mcmc_noise_lr F` | `5000` | Opacity-gated anisotropic noise LR for `--mcmc` |
| `--mcmc_grad_weight F` | `1.0` | Screen-space gradient weighting exponent for MCMC parent sampling (`0` = opacity-only) |
| `--lambda_distort F` | `0.0` (`2.0` w/ `--2dgs`) | 2DGS depth-distortion regularization weight |
| `--distort_from_iter N` | `300` | Iteration to activate depth-distortion regularization |
| `--export_mesh PATH` | off | Export TSDF mesh (`.obj`, `.glb`, or `.usdz`) |
| `--export_usdz PATH` | off | Export TSDF `.usdz` mesh (`UsdPreviewSurface`, verified by `/usr/bin/usdchecker`) |
| `--mesh_res N` | `256` | TSDF max axis voxel resolution (`16..512`) |
| `--mesh_views N` | `64` | Evenly sampled views integrated into TSDF (`1..256`) |
| `--mesh_faces N` | `0` (`50000` w/ `--mesh_texture`) | Garland–Heckbert QEM target triangle count |
| `--mesh_texture` | off | Bake photo-projected UV atlas JPEG texture for `.glb`/`.usdz` |
| `--no_photo_bake` | off | Use TSDF voxel color instead of multi-view photo projection for `--mesh_texture` |
| `--mesh_atlas_res N` | `2048` | Square UV atlas resolution in pixels (`256..4096`) |

## Native Metal Viewer & Live Training (`instantgs-viewer`)

View a trained checkpoint, or open a standalone `.sog` (v2/v3), SOG `meta.json`/folder, `.spz`, `.splat`, or `.ply` directly (auto-framed orbit cameras):
```bash
./build/instantgs-viewer -m ./out/truck_1k
./build/instantgs-viewer ./out/truck.sog
./build/instantgs-viewer ./out/truck.spz
./build/instantgs-viewer ./out/truck.splat
```

Headless PNG export, Turbo depth view, tone controls, & camera-path MP4 export (via `ffmpeg`):
```bash
./build/instantgs-viewer -m ./out/truck_1k --headless-png render.png --width 979 --height 546 --cameras
./build/instantgs-viewer ./out/truck.spz --mode depth --headless-png depth.png --width 960 --height 540
./build/instantgs-viewer ./out/truck.spz --exposure 0.8 --gamma 1.1 --headless-png bright.png --width 960 --height 540
./build/instantgs-viewer ./out/truck.spz --export-frames ./frames --export-video turntable.mp4 --num-frames 120 --video-fps 30 --width 1280 --height 720
./build/instantgs-viewer ./out/truck.spz --keyframes keyframes.json --export-video custom_path.mp4 --num-frames 120 --video-fps 30
```

Zero-copy live training (orbit and inspect in real time while training runs on unified memory, with live loss/PSNR sparkline, one-click `.ply`/`.spz`/`.splat` export, split-screen Ground Truth comparison, Wave 5 `--masks`/`--alpha_masks`/`--invert_masks`/`--no_undistort`/`--appearance`/`--lambda_opacity_reg`/`--low_vram`, and Wave 6 `--mip_splatting`/`--mip_3d_filter_size`/`--filter_2d_var`/`--depths`/`--depth_mode`/`--lambda_depth`/`--depth_decay`/`--depth_scale`/`--async_pipeline`/`--no_async_pipeline` flags):
```bash
./build/instantgs-viewer --train -s /path/to/truck -m ./out/truck_live -r 2 --iterations 1000 --steps-per-frame 2 --eval
```

Headless split-screen Ground Truth comparison PNG:
```bash
./build/instantgs-viewer --train -s /path/to/truck -r 2 --iterations 300 --eval --split-gt 0.5 --headless-png split.png --width 978 --height 545
```

Controls:
- **Camera**: `W A S D` move, `Q / E` down/up, `RMB + drag` look, `RMB + wheel` speed, `Shift` faster, `U / O` roll
- **Modes & inspection**: `V` Free/Follow camera, `Space` pause follow, `Left / Right` step camera, `P` snap nearest, `C` toggle camera frustums, `Mode` dropdown (`Splats` / `Depth` / `Initial Points` / `Ellipsoids`), `2D Filter` selector (`Mip 0.1` / `EWA 0.3` / `Off`), `FX Spat` / `FX Temp` selectors (`Off` / `0.67x` / `0.5x`, CLI `--upscale FLOAT --upscale_mode spatial|temporal`), `F` toggle FP16 compact / FP32 full inference layout (`--fp16` default in view mode, `--no-fp16` opt-out), `M` toggle Quant8/FP32 SH precision (with live VRAM readout), `Min α` / `Max scale` filters (`--min-opacity`, `--max-scale`), `Exposure` / `Gamma` sliders (`--exposure`, `--gamma`)
- **Keyframes & drag-and-drop**: `B` add camera keyframe (`Play`, `Save JSON`, `Clear`, `Export MP4` in panel; load via `--keyframes PATH.json`), drag-and-drop `.sog` / `meta.json` / `.spz` / `.splat` / `.ply` / model folder onto the window to hot-reload
- **Scene editing (`Edit Scene` in view mode)**: AABB/sphere crop overlay (`Crop Inside` / `Crop Outside`), `Brush Delete` (`Shift + LMB` drag with HiDPI reticle), `Auto-Level` (PCA ground alignment), `Recenter`, `Scale 0.5x`/`2x`, Undo/Redo (`Cmd+Z` / `Cmd+Shift+Z`, up to 10 steps), `<stem>_edited.{sog,spz,splat,ply}` export, and one-click textured TSDF `Mesh USDZ` / `Mesh GLB` export
- **Live training**: `T` pause/resume training, `G` toggle split-screen Ground Truth comparison (drag divider with LMB), `K` save checkpoint PLY (`+1` step, `steps/frame` cycle `1/2/4/8`, `SPZ`, `SOG`, `Splat` export buttons, plus `Edit` handoff to `Edit Scene` and one-click textured TSDF `USDZ` / `GLB` mesh export buttons in UI panel)
- **General**: `H` hide UI, `F11` fullscreen, `Esc` quit; launching `InstantGS.app` or `instantgs-viewer` with no arguments opens a drag-and-drop welcome screen with an **Open File...** button

## Plinth Splat Studio (`PlinthSplat.app`, SwiftUI + Metal 4.1)

A native macOS 27+ SwiftUI application built directly over `libinstantgs_metal.a` via an Objective-C++ zero-copy bridge (`metal/studio/Bridge/IGSStudioEngine.{h,mm}`):

```bash
cmake -S . -B build -G Ninja
cmake --build build -j --target instantgs-studio instantgs-studio-test
open build/PlinthSplat.app
```

- **Wave 18 Gossamer-inspired native macOS 2-pane UI**: Adaptive Light/Dark Mode layout replacing the 5-stage dark wizard with a calm `EmptyScreen` drop target and a clean `VSplitView` (`SceneArea` above, `PhotoArea` thumbnail grid below with up to `512` `CGImageSource` thumbnails + floating bottom-left `PhotoCard` + optional BiRefNet mask overlay, live `Charts` strip, and `Console` drawer) alongside a `296 pt` phase-driven right sidebar (`Configure` → `Working` step checklist → `Ready` with `Summary | Edit | Export` segmented tabs).
- **Empty & Photo Browser**: drag-and-drop or browse unposed photos, videos (`.mov`/`.mp4`), COLMAP, Polycam, Record3D, ARKit / Nerfstudio `transforms.json`, or trained splat scenes (`.sog`/`.spz`/`.splat`/`.ply` / model folder); workspace dataset quick-open; clicking any photo jumps the Metal viewport to that camera (`⌘←`/`⌘→` step, `⌘0` overview).
- **Configure (Choosing sidebar)**: Preset menu (*Fast Preview*, *Balanced 3DGS*, *High Quality*, *Surface & Mesh*, *Compact MCMC*), segmented Image Size, one-click `Match Color` (`--color_match`) & `Refine Principal Point` (`--opt_pp`) toggles, plus clean `DisclosureGroup` sections preserving every InstantGS control: video extraction, GLOMAP/COLMAP/DA3/VGGT pose estimation, DA3 mono-depth, BiRefNet auto-masking, Quality Profile, `11×11` D-SSIM, tail annealing, Mip-Splatting, Bilateral Grid, affine appearance, final-quarter EMA, SE(3) pose refinement, 2DGS + normal + depth distortion, gradient-weighted MCMC, depth supervision, lens undistortion/masks, native `(cx, cy)`, periodic test eval (`--eval_every`), low-VRAM LRU cache, and checkpoint resume.
- **Working (Live Train sidebar)**: zero-copy Metal 4.1 `MTKView` viewport with clean top-right `.regularMaterial` controls (`RGB` / `Depth`, `Split GT` `⌘G`, `FP16`, `Turntable`, `Show Everything` `⌘0`, `Snapshot` `⇧⌘S`), `Shift`/right-drag pan, trackpad scroll pan & pinch zoom, WASD fly, live step checklist + ETA + metrics grid, optional SwiftUI `Charts` strip, Pause/Resume (`Space`), on-demand GPU Train/Test evaluation, and Cancel.
- **Ready (`Summary | Edit | Export` sidebar)**: `Summary` displays Photo match / Test PSNR & SSIM / SH degree / time / memory with one-click Export, Edit Scene (seamless Live → Edit handoff baking 3D Mip & 2DGS flattening while keeping the photo browser active), and Change Settings; `Edit` exposes Splat Scale/FOV, FP16 compact (`24 B/G`), Auto-Level, Recenter, Scale/Rotate, collapsible AABB & Sphere crops, GPU Morton decimation, and 10-level Undo/Redo (`⌘Z` / `⇧⌘Z`); `Export` handles PlayCanvas **SOG v3**, Scaniverse **SPZ v2**, `.splat`, PLY/checkpoint, and photo-projected TSDF textured `.usdz` / `.glb` / `.obj` meshes with Quick Look, Reveal in Finder, and Copy Path.

## Verified Apple M4 Pro Benchmarks

Measured on **Apple M4 Pro (24 GB unified memory)**, macOS arm64:

### Synthetic Kernel & Throughput Benchmarks
| Benchmark | Result |
| --- | ---: |
| Inference `P=100k @ 1280×720` (`477,623` pairs) | **`0.988–1.875 ms`** (**`533–1,012 FPS`**) |
| Inference `P=1M @ 1280×720` (`1,914,471` pairs, 32-bit sort) | **`2.870–3.096 ms`** (**`323.0–348.5 FPS`**) |
| Inference `P=1M @ 1280×720` (`2,896,920` pairs, `instantgs-metal-test`) | **`2.570–3.365 ms`** (**`297.1–389.2 FPS`**) |
| Training `P=100k @ 800×600` (`279,593` pairs, `train-test`) | **`3.037 ms/iter`** (**`329.3 it/s`**) — fwd `0.627`, loss `0.194`, bwd_r `1.854`, bwd_p `0.094`, adam `0.156` ms |
| Training `P=100k @ 1280×720` (`362,320` pairs, `train-test`) | **`3.879 ms/iter`** (**`257.8 it/s`**) — fwd `0.790`, loss `0.365`, bwd_r `2.462`, bwd_p `0.089`, adam `0.156` ms |
| GPU `sh_rest` packer (`P=10,013`) | `0 / 470,752` byte mismatches, `0.181–0.439 ms` |
| Quantized SH inference switch (`P=2,048`) | `70.78 dB`, **`3.83x`** smaller, bit-exact FP32 restore (`0.00e+00`) |
| FP16 `sh_rest` Adam (SH deg 3) | `43.69 dB` (`16 KB`) vs FP32 `43.64 dB` (`33 KB`) — **50% memory savings** |
| Zero-copy PyTorch MPS fwd+bwd (`P=100k @ 800×600`) | **`4.17 ms`** vs **`8.65 ms`** CPU-staged (**`2.07x`** speedup, `0.00e+00` img diff) |
| GPU 11×11 SSIM evaluator (`137×99`) | `0.99284` (`9.34e-08` err vs FP64 CPU reference) |
| `.spz` v2 round-trip (`P=4,096` SH3) | `945 KB` PLY → `117 KB` SPZ (**`8.08x`**), `34.49 dB` round-trip PSNR |

### Multi-Scene Real-World Benchmarks (Tanks & Temples + Deep Blending, `-r 2 --eval`)
Download scenes selectively via HTTP Range:
```bash
python3 metal/scripts/fetch_tandt_db.py --scenes truck train playroom drjohnson --out build/datasets
python3 metal/scripts/benchmark_scenes.py --scenes truck train playroom drjohnson --iterations 1000 --resolution 2
python3 metal/scripts/benchmark_scenes.py --scenes truck train playroom drjohnson --iterations 3000 --resolution 2
```

| Scene | Res | Iters | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM | Quant SH PSNR / SSIM (ratio) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck` | 978×545 | 1000 | 582,922 | 16.64 | 60.1 | 5,558 MB | 24.20 / 0.8587 | 23.63 / 0.8500 | 23.63 / 0.8500 (3.83x) |
| `train` | 979×545 | 1000 | 592,921 | 19.06 | 52.5 | 7,410 MB | 20.72 / 0.7684 | 19.45 / 0.7507 | 19.45 / 0.7507 (3.83x) |
| `playroom` | 632×416 | 1000 | 367,175 | 6.98 | 143.3 | 3,911 MB | 30.89 / 0.9190 | 28.42 / 0.8810 | 28.42 / 0.8810 (3.83x) |
| `drjohnson` | 666×438 | 1000 | 521,323 | 9.34 | 107.1 | 5,684 MB | 29.05 / 0.8730 | 26.91 / 0.8490 | 26.91 / 0.8490 (3.83x) |
| `truck` | 978×545 | 3000 | 406,642 | 49.21 | 61.0 | 6,851 MB | 25.74 / 0.8854 | 24.66 / 0.8693 | 24.66 / 0.8693 (3.83x) |
| `train` | 979×545 | 3000 | 444,365 | 60.06 | 50.0 | 7,924 MB | 23.03 / 0.8217 | 21.00 / 0.7900 | 21.00 / 0.7900 (3.83x) |
| `playroom` | 632×416 | 3000 | 259,238 | 22.32 | 134.4 | 3,545 MB | 34.08 / 0.9490 | 29.76 / 0.9028 | 29.76 / 0.9028 (3.83x) |
| `drjohnson` | 666×438 | 3000 | 386,180 | 30.75 | 97.6 | 5,203 MB | 32.38 / 0.9234 | 28.87 / 0.8882 | 28.87 / 0.8882 (3.83x) |

Real-scene compressed export sizes on `truck` (`1,000` iters, `584,025` Gaussians, SH degree `3`):
- **PLY (`point_cloud.ply`)**: **`131.45 MB`**
- **`.splat` (web viewer, 32 B/Gaussian)**: **`17.82 MB`** (**`7.38x`** vs PLY)
- **`.spz` (Niantic Scaniverse v2 gzip)**: **`10.09 MB`** (**`13.03x`** vs PLY)

### Full-Resolution (`-r 1`, `uint8_t` Targets) Benchmarks on Apple M4 Pro (24 GB)
Storing training images as `uint8_t` CHW (`4×` smaller) with persistent batch accumulators and automatic release of stale mips / structure-tensor maps cuts `truck -r 2` peak RSS to `5,311 MB` (`64.3 it/s`) and unlocks full-resolution `-r 1` training up to `30,000` iterations.

**Wave 4 M4 Pro GPU Optimization Speedup** (32-bit packed radix sort + AoS `backward_render` vs. Wave 3 baseline):
- `Inference P=1M @ 1280×720` (`1,914,471` pairs): radix sort **`1.659 ms → 0.721 ms`** (**`2.30×` faster**), batched **`3.972 ms (251.8 FPS) → 2.813 ms (355.5 FPS)`** (**`+41.2%`**).
- `Inference P=1M @ 1280×720` (`instantgs-metal-test`, `2,896,920` pairs): **`4.692 ms (213.1 FPS) → 3.003 ms (333.0 FPS)`** (**`+56%`**).
- `Train P=100k` forward pass: `800×600` **`0.862 → 0.649 ms`** (`-25%`), `1280×720` **`1.024 → 0.883 ms`** (`-14%`); `800×600` `bwd_r` **`1.942 → 1.829 ms`** (`-6%`).

| Scene | Res | Iters | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM | Test LPIPS | Quant SH PSNR / SSIM (ratio) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck` (`-r 2`) | 978×545 | 1,000 | 583,741 | 15.55 | 64.3 | 5,311 MB | 24.20 / 0.8587 | 23.66 / 0.8502 | — | 23.66 / 0.8502 (3.83×) |
| `truck` (`-r 1`) | 1957×1091 | 1,000 | 1,181,822 | 30.15 | 33.2 | 6,471 MB | 24.39 / 0.8675 | 23.71 / 0.8561 | — | 23.71 / 0.8561 (3.83×) |
| `truck` (`-r 1`) | 1957×1091 | 3,000 | 877,140 | 87.34 | 34.3 | 10,833 MB | 26.08 / 0.8922 | 24.79 / 0.8727 | — | 24.79 / 0.8727 (3.83×) |
| `playroom` (`-r 1`) | 1264×832 | 3,000 | 597,123 | 40.62 | 73.9 | 6,184 MB | 34.06 / 0.9340 | 29.74 / 0.8924 | — | 29.74 / 0.8924 (3.83×) |
| `truck` (`-r 1`) | 1957×1091 | 7,000 | 826,324 | 206.54 | 33.9 | 8,497 MB | 27.04 / 0.9027 | 25.46 / 0.8809 | **0.1317** | 25.46 / 0.8809 (3.83×) |
| `train` (`-r 1`) | 1959×1090 | 7,000 | 870,623 | 224.45 | 31.2 | 10,104 MB | 24.16 / 0.8477 | 21.25 / 0.8023 | **0.2095** | 21.25 / 0.8023 (3.83×) |
| `playroom` (`-r 1`) | 1264×832 | 7,000 | 550,717 | 98.54 | 71.0 | 5,833 MB | 34.92 / 0.9390 | 29.62 / 0.8924 | **0.1717** | 29.62 / 0.8924 (3.83×) |
| `drjohnson` (`-r 1`) | 1332×876 | 7,000 | 794,947 | 129.51 | 54.1 | 7,738 MB | 33.78 / 0.9329 | 29.05 / 0.8909 | **0.2001** | 29.05 / 0.8909 (3.83×) |
| `truck` (`-r 1`) | 1957×1091 | 30,000 | 829,384 | 917.50 | 32.7 | 9,560 MB | 27.78 / 0.9105 | 25.72 / 0.8818 | **0.1223** | 25.72 / 0.8818 (3.83×) |
| `playroom` (`-r 1`) | 1264×832 | 30,000 | 556,838 | 447.65 | 67.0 | 5,889 MB | 35.66 / 0.9446 | 28.53 / 0.8818 | **0.1902** | 28.53 / 0.8818 (3.83×) |

### Wave 5 Memory & Quality Benchmarks (`@autoreleasepool`, Fusion, Appearance & Opacity Reg)
Measured on **Apple M4 Pro (24 GB unified memory)** after draining autoreleased Metal command buffers/encoders, sequential 2-stage SH compaction/Morton gather, lazy per-view structure tensors, and single-encoder `B=1` fusion:

| Scene / Flags | Final P | Train (s) | it/s | Peak RSS (vs Wave 4) | Train PSNR / SSIM | Test PSNR / SSIM (vs Wave 4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck -r 1 1k` (default) | 1,103,403 | **22.15** | **45.2** | **3,336 MB** (`-48%` vs `6,471`) | 24.81 / 0.8758 | **24.09 / 0.8648** (`+0.38 dB`) |
| `truck -r 1 1k --low_vram` (`384 MB`) | 1,112,375 | 26.69 | 37.5 | 3,530 MB | 24.80 / 0.8758 | 24.07 / 0.8646 |
| `truck -r 1 1k --image_cache_mb 64` | 1,101,558 | 27.65 | 36.2 | **3,200 MB** (`-51%`) | 24.81 / 0.8757 | 24.06 / 0.8646 |
| `truck -r 1 3k` (default) | 816,407 | **81.02** | **37.0** | **3,016 MB** (`-72%` vs `10,833`) | 26.30 / 0.8941 | **25.00 / 0.8755** (`+0.21 dB`) |
| `truck -r 1 3k --low_vram` (`384 MB`) | 819,796 | 94.37 | 31.8 | **2,824 MB** (`-74%` vs `10,833`) | 26.30 / 0.8942 | **25.00 / 0.8756** |
| `train -r 2 3k --appearance` | 420,004 | **54.45** | **55.1** | **1,238 MB** (`-84%` vs `7,924`) | 22.68 / 0.8217 | **21.10 / 0.7934** (`+0.10 dB`) |
| `playroom -r 2 3k --lambda_opacity_reg 0.02` | **234,337** | **19.09** | **157.2** | **578 MB** (`-84%` vs `3,545`) | 34.17 / 0.9499 | **30.15 / 0.9091** (`+0.39 dB`, `-9.6%` G) |

### Wave 6 Quality, Capture & Async Benchmarks (Mip-Splatting & Async `B=1` Pipelining)
Measured on **Apple M4 Pro (24 GB unified memory)** (`1,000` iterations, `--eval`):

| Scene / Flags | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck -r 1 1k` (`--no_async_pipeline`) | 1,107,382 | 22.11 | 45.2 | 3,123.2 MB | 24.81 / 0.8758 | 24.07 / 0.8646 |
| `truck -r 1 1k` (`async` default ON) | 1,105,676 | **22.06** | **45.3** | **3,121.1 MB** | 24.81 / 0.8756 | **24.07 / 0.8646** |
| `truck -r 1 1k --low_vram --no_async_pipeline` | 1,108,426 | 26.61 | 37.6 | 1,766.1 MB | 24.82 / 0.8756 | 24.08 / 0.8644 |
| `truck -r 1 1k --low_vram` (`async` default ON) | 1,101,540 | **26.54** | **37.7** | **1,758.6 MB** | 24.82 / 0.8758 | **24.10 / 0.8647** |
| `truck -r 1 1k --mip_splatting` | 1,102,266 | 22.21 | 45.0 | 3,119.5 MB | 24.80 / 0.8755 | 24.06 / 0.8643 |
| `playroom -r 2 1k --mip_splatting` | 328,804 | **5.47** | **182.7** | **638.3 MB** | 31.63 / 0.9305 | **29.07 / 0.8962** |

*Synthetic `B=1` async pipelining (`instantgs-metal-wave6-test` Test 5): `482.5 → 545.1 it/s` (`+13.0%`), `loss_diff = 0.00e+00`, `param_diff = 7.15e-07`.*

### Wave 7 Metal 4.1 Benchmarks (Single-CB Indirect, Unified Encoder & Concurrent Waves)
Measured on **Apple M4 Pro (24 GB unified memory)** (`1,000` iterations, `--eval`, macOS 27.4 / Metal 4.1):

| Scene / Flags | Final P | Wave 6 (Metal 3.1) | Wave 7 (Metal 4.1) | Speedup | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck -r 1 1k` (`async` ON) | 1,105,860 | 22.06s (`45.3 it/s`) | **21.49s (`46.5 it/s`)** | **`-2.6%`** | 3,121.6 MB | 24.80 / 0.8759 | **24.08 / 0.8648** |
| `truck -r 1 1k --low_vram` | 1,101,015 | 26.54s (`37.7 it/s`) | **26.01s (`38.4 it/s`)** | **`-2.0%`** | **1,758.8 MB** | 24.80 / 0.8756 | **24.10 / 0.8646** |
| `truck -r 1 1k --mip_splatting` | 1,100,847 | 22.21s (`45.0 it/s`) | **21.68s (`46.1 it/s`)** | **`-2.4%`** | 3,121.8 MB | 24.79 / 0.8755 | **24.05 / 0.8644** |
| `playroom -r 2 1k` | 329,585 | — | **5.41s (`184.8 it/s`)** | — | **636.8 MB** | 31.67 / 0.9311 | **28.98 / 0.8958** |
| `playroom -r 2 1k --mip_splatting` | 326,671 | 5.47s (`182.7 it/s`) | **5.47s (`183.0 it/s`)** | `±0%` | 639.9 MB | 31.61 / 0.9302 | **29.01 / 0.8955** |

Synthetic Metal 4.1 throughput on M4 Pro:
- `instantgs-metal-test`: `P=100k @ 1280×720` (`289,350` pairs) **`0.686 ms (1,458.5 FPS)`**; `P=1M @ 1280×720` (`2,896,920` pairs) **`2.668 ms (374.8 FPS)`** (down from `3.003 ms` in Wave 4 / `4.692 ms` in Wave 3).
- `instantgs-metal-train-test`: `P=100k @ 800×600` **`2.927 ms (341.7 it/s)`** (vs `3.037 ms / 329.3 it/s`); `1280×720` **`3.860 ms (259.0 it/s)`**.
- `instantgs-metal-wave7-test` (single-CB GPU-driven indirect): `P=100k @ 1280×720` (`556,315` pairs) `2.121 ms (471.6 FPS)`; `P=1M @ 1280×720` (`5,560,269` pairs) `4.765 ms (209.9 FPS)`; single-CB async train `P=50k @ 640×480` **`1.937 ms/it (516.1 it/s)`**.

### Wave 8 Quality, Geometry & Apple Ecosystem Benchmarks
Measured on **Apple M4 Pro (24 GB unified memory)** (`1,000` iterations, `--eval`, macOS 27.4 / Metal 4.1):

| Scene / Flags | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck -r 1 1k` (default) | 1,101,426 | **21.65** | **46.2** | 3,123.6 MB | 24.81 / 0.8757 | **24.08 / 0.8646** |
| `truck -r 1 1k --bilagrid` | 1,072,849 | 36.68 | 27.3 | 3,165.2 MB | 24.70 / **0.8785** | 24.07 / **0.8672** (`+0.0026`) |
| `playroom -r 2 1k` (default) | 330,923 | **5.51** | **181.4** | **640.7 MB** | 31.71 / 0.9311 | **29.09 / 0.8970** |
| `playroom -r 2 1k --2dgs --lambda_normal 0.05 --export_usdz` | 342,361 | 5.94 | 168.3 | 650.4 MB | 30.59 / 0.9168 | 28.08 / 0.8830 |
| `train -r 2 1k --bilagrid` | 551,748 | **18.72** | **53.4** | **1,379.2 MB** | **21.11 / 0.7835** | **20.01 / 0.7666** (`+0.56 dB` vs Wave 3/4) |

*TSDF mesh on `playroom` (`--mesh_res 128 --mesh_views 48`): **`277,377` verts / `541,314` tris** extracted in **`0.09s`**, exported to `37.19 MB` `.usdz` (validated with Apple `/usr/bin/usdchecker`: `Success!`).*

*PlayCanvas SOG v3 compression on `playroom` (`-r 2 --iterations 1000 --mip_splatting`, `323,342` Gaussians, SH deg 3): `.ply` **`72.78 MB`** → `.spz` **`5.55 MB` (`13.11×`)** → **`.sog` v3 `4.86 MB` (`14.98×` vs PLY)** in **`4.80s`** (`shN.count = 16,384`, lossless WebP via statically linked `libwebp`, zero runtime dylib deps).*

### Wave 9 Benchmarks (Zero-Atomic BilaGrid, AMX SOG v3, MCMC, Decimation & Textured USDZ)
Measured on **Apple M4 Pro (24 GB unified memory)** (`1,000` iterations, macOS 27.4 / Metal 4.1):

| Scene / Flags | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `truck -r 1 1k --bilagrid --eval` | 1,076,348 | **23.65** | **42.3** | 3,167.8 MB | 24.69 / 0.8788 | **24.04 / 0.8674** | **`1.55×` faster** than Wave 8 (`36.68s`) |
| `playroom -r 2 1k --mip_splatting --export_sog` | 327,793 | 10.91* | 91.7* | 423.9 MB | 31.61 / 0.9300 | **28.90 / 0.8951** | AMX `.sog` **`0.95s`** (`5.05×` vs `4.80s`), `4.91 MB` (`15.03×`) |
| `playroom -r 2 1k --mip_splatting --decimate 100000 --export_sog` | 341,274 → **100,000** | 10.71* | 93.3* | 654.4 MB | 31.47 / 0.9276 | — | `0.04s` decimate (`25,707` `A>1`), **`1.48 MB` `.sog` (`51.78×`)** in `0.24s` |
| `playroom -r 2 1k --mcmc --mcmc_cap 150000 --eval` | **150,000** | **4.43** | **225.8** | **473.0 MB** | 27.91 / 0.8879 | **26.19 / 0.8555** | 46% of standard splat budget |
| `playroom -r 2 1k --2dgs --lambda_normal 0.05 --mesh_texture --mesh_faces 40000` | 343,042 | **5.80** | **172.5** | 666.9 MB | 30.79 / 0.9187 | — | QEM+2048 atlas `8.22s` (`39,999` tris), `.glb` `5.95 MB`, `.usdz` `12.04 MB` (`usdchecker`: Success) |

*\*`playroom --mip_splatting` SOG/decimate runs executed concurrently with `truck`.*

### Wave 10 Benchmarks (FP16 Compact Viewer, GPU SOG v3 K-Means & GPU Decimation)
Measured on **Apple M4 Pro (24 GB unified memory)** (macOS 27.4 / Metal 4.1):

| Benchmark / Scene | Result | Notes |
| --- | --- | --- |
| FP16 compact parity (`SH3-3DGS` / `2DGS` / `OverUnity`) | **`63.95` / `69.29` / `62.43 dB`** color | Depth PSNR **`80.03` / `76.38` / `79.69 dB`** |
| 1M SH0 VRAM (`FP32 → FP16`) | **`53.4 → 34.3 MB` (`-35.7%`)** | `-40.0%` vs FP32 + `opacity_linear` |
| Viewer `playroom` (`329,717` G, SH3, `640×480`) | **`0.855 ms` (`--fp16`)** vs `1.009 ms` (`--no-fp16`) | **`18.0%` faster** frame time |
| GPU SOG v3 k-means `50k` SH3 (`K=2048`) | GPU **`0.11s`** (`27.15 dB`) vs CPU `0.10s` (`26.69 dB`) | `+0.46 dB` reconstruction vs original |
| GPU SOG v3 `1M` SH3 (`K=4096, webp=0`) | **`0.957s`** (`15.94 MB`) | Full end-to-end incl. Morton, WebP & ZIP |
| GPU Morton decimation `1M → 250k` SH3 | **`0.033s`** | 3DGS `99.3%` exact (`120 dB`), 2DGS/OverUnity `100%` exact |
| `playroom -r 2 1k --mip_splatting --export_sog` | **`0.92s`** (`4.92 MB`, `15.07×` vs PLY) | `329,717` G (vs Wave 9 AMX `0.95s`) |
| `playroom -r 2 1k --mip_splatting --decimate 100000 --export_sog` | **`0.02s`** decimate + **`0.25s`** `.sog` | `327,309 → 100,000` (`21,788` `A>1`), **`1.51 MB` (`48.74×`)** |

### Wave 11 Benchmarks (Photo-Projected UV Atlas, Depth Distortion & Gradient-Weighted MCMC)
Measured on **Apple M4 Pro (24 GB unified memory)** (macOS 27.4 / Metal 4.1):

| Scene / Flags | Final P | Train (s) | it/s | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `playroom -r 2 1k --mcmc --mcmc_cap 150000 --eval` | **150,000** | **4.59** | **218.0** | **473.0 MB** | **28.79 / 0.8952** | **27.53 / 0.8695** | **`+1.34 dB` test / `+0.0140` SSIM** vs Wave 9 (`26.19 / 0.8555`) |
| `playroom -r 2 1k --2dgs --lambda_normal 0.05 --lambda_distort 2.0 --eval` | 329,575 | **5.72** | **174.8** | 639.8 MB | 30.69 / 0.9198 | **28.23 / 0.8893** | Order-invariant West/Welford L2 distortion (photo-bake QEM+2048 atlas **`7.57s`**, `39,999` tris, `.glb` `6.31 MB`, `.usdz` `12.41 MB`, `usdchecker`: Success) |

*Synthetic Wave 11 verification: photo-bake occlusion `front(var=0.0942, rg=0.374)` vs `occluded_back(var=0.0000, rg=0.000)`; West/Welford L2 depth-distortion FD cosine `means=0.99993, scales=0.99943, rots=0.99818, ops=1.00000` (`mask_leak=0.0`, 2-layer `z_gap 1.600 → 0.105`, 1080p same-bucket tie `cos=0.99911`); gradient-weighted MCMC high-grad share `97.0%` (`gw=1.0`) vs `52.0%` (`gw=0.0` / `denom=0`).*

*Note: `Test LPIPS` uses real AlexNet LPIPS (`lpips 0.1.4` on PyTorch MPS) evaluated over held-out `i % 8 == 0` views. On `playroom`, held-out test quality peaks around 3k–7k iterations before mildly overfitting at 30k (`35.66 dB` train vs `28.53 dB` test).*

### Wave 12: Unposed Photos, Neural Pose Init, SE(3) Pose Refinement & Native Raw Captures
- **Unposed Photo Folder → Auto-SfM → Live Training**: Drop a folder of raw photos (`.jpg`, `.png`, `.heic`, `.webp`, `.tif`) or multiple selected images directly into `PlinthSplat.app` or `capture_to_splat.py`. Supports **GLOMAP** global SfM (auto-preferred when installed) and **COLMAP** fallback with configurable camera model (`OPENCV`, `OPENCV_FISHEYE`, `SIMPLE_RADIAL`, `RADIAL`, `PINHOLE`), shared vs. per-image intrinsics, exhaustive vs. sequential matching, blur outlier filtering, and `--prepare-only` direct handoff into interactive Metal 4.1 Live Training.
- **Neural Pose & Dense Point Cloud Init on Apple Silicon (`metal/scripts/neural_pose.py`)**: `--pose-backend da3` (Depth Anything 3) or `--pose-backend vggt` (`facebook/VGGT-1B`) runs on PyTorch MPS to predict camera poses, intrinsics, dense binary `points3D.ply`, and `pearson_disp` disparity maps without COLMAP.
- **Metal 4.1 Joint Camera SE(3) Pose Optimization (`--opt_poses`)**: Exact analytical left-multiplicative SE(3) camera pose gradients in `backward_preprocess` + `backward_add_normal_grad` (covering position, covariance, SH view direction, and 2DGS normal consistency) with per-view Adam + Rodrigues retraction (`--opt_poses --pose_lr 1e-4 --pose_from_iter 100`).
- **Extended Lens Distortion & Native Raw Captures**: Added `FULL_OPENCV` (rational `k1..k6, p1, p2`), `SIMPLE_RADIAL_FISHEYE`, and `RADIAL_FISHEYE` undistortion for RGB/masks/depth, plus direct zero-conversion C++ loaders for raw **Polycam `keyframes/`** (preferring `corrected_images`/`corrected_cameras` + LiDAR PNG depth) and **Record3D** (`metadata` + `rgbd/` with native macOS `libcompression` LZFSE `.depth` decoding and metric point-cloud init).

### Wave 13: Quality Profile, `11×11` D-SSIM & Standard-3DGS Portability Benchmarks
Measured on **Apple M4 Pro (24 GB unified memory)** (macOS 27.4 / Metal 4.1) using unified native-GT evaluation at **standard unclipped 3DGS tails (`compact_box_mult = 1.0`)**:
- Added auto-scaled **Quality Profile** (default for `iterations >= 2500`, override via `--quality` / `--fast_preset`), separable **`11×11` Gaussian D-SSIM (`σ=1.5`)** with exact masked adjoints (`--fast_ssim` keeps `3×3`), **`compact_box_mult` tail annealing (`0.25 → 1.0` over `[80%, 95%]`)**, **never-upscale** loader clamping (e.g., `truck -r 1` loads exact `979×546` instead of upscaling `1957×1091`), **Brush-style refinement** (oversized screen-extent split, mass-conserving opacity `1 - (1 - α)^(1/√2)`, dead-splat slot replacement, gradient-ranked per-step growth cap, continuous opacity decay), and **FP16 SH Adam stability guards** (`eps >= 1e-6` + non-finite guard).

| Scene | Engine / Run | Final P | Train (s) | it/s | Peak RSS | Self-Eval PSNR / SSIM | Native-GT `cbm=1.0` PSNR / SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `playroom` (`1264×832`) | Baseline InstantGS 3k | 543,982 | 36.92 | 81.3 | 1,538 MB | 29.73 / 0.8954 | 29.29 / 0.8978 |
| `playroom` (`1264×832`) | **Wave 13 InstantGS 3k** | **459,284** | **25.29** | **118.6** | **1,229 MB** | 29.71 / 0.8962 | **29.92 / 0.9035** (`+0.63 dB`) |
| `playroom` (`1264×832`) | Baseline InstantGS 7k | 550,325 | 94.27 | 74.3 | 1,546 MB | 29.75 / 0.8922 | 29.33 / 0.8978 |
| `playroom` (`1264×832`) | Brush v1.0.0 7k (`f2d=0.3`) | 586,697 | 163.0 | 42.9 | 2,017 MB | 30.04 / 0.9104 | 29.95 / 0.9103 |
| `playroom` (`1264×832`) | **Wave 13 InstantGS 7k** | **873,252** | **73.28** | **95.5** | **1,757 MB** | **30.20 / 0.9027** | **30.42 / 0.9099** (`+1.09 dB` vs base, **`+0.47 dB` & `2.22×` faster** vs Brush 7k) |
| `playroom` (`1264×832`) | **Wave 13 InstantGS 15k** | **740,130** | **137.46** | **109.1** | **1,557 MB** | **30.31 / 0.9051** | **30.54 / 0.9124** (`+1.21 dB` vs base, **`+0.12 dB` vs Brush 15k peak**) |
| `truck` (`979×546`) | Baseline InstantGS `-r2` 3k | 391,986 | 42.64 | 70.4 | 1,069 MB | 24.83 / 0.8719 | 23.60 / 0.8420 |
| `truck` (`979×546`) | Wave 13 InstantGS `-r1` 3k | 595,537 | **36.94** | **81.2** | 1,230 MB | 23.34 / 0.8441 | 23.35 / 0.8448 |
| `truck` (`979×546`) | Baseline InstantGS `-r2` 7k | 394,753 | 103.97 | 67.3 | 1,073 MB | 25.43 / 0.8812 | 24.02 / 0.8521 |
| `truck` (`979×546`) | Brush v1.0.0 7k (`f2d=0.3`) | 1,193,262 | 242.0 | 28.9 | 2,305 MB | 25.04 / 0.8829 | 24.34 / 0.8639 |
| `truck` (`979×546`) | **Wave 13 InstantGS `-r1` 7k** | **994,543** | **92.94** | **75.3** | **1,733 MB** | 24.29 / 0.8720 | **24.31 / 0.8727** (`+0.29 dB / +0.0206 SSIM` vs base, **`2.60×` faster** vs Brush 7k) |
| `truck` (`979×546`) | Baseline InstantGS `-r2` 15k | 395,471 | 226.46 | 66.2 | 1,074 MB | 25.53 / 0.8823 | 23.81 / 0.8516 |
| `truck` (`979×546`) | **Wave 13 InstantGS `-r1` 15k** | **877,534** | **170.29** | **88.1** | **1,608 MB** | **24.69 / 0.8781** | **24.71 / 0.8788** (`+0.90 dB / +0.0272 SSIM` vs base, **`+0.37 dB` & faster than Brush 7k**) |

*Note: Scaling `iters > 8000` to ~9 structure-densify waves (`structure_densification_interval = 1000` @ 15k / `1600` @ 30k, `densification_interval = 200`, `max_growth_ratio_per_step = 0.25`) keeps `15k` runs under `900k` splats at `88–109 it/s` with zero overfitting on `playroom` (`30.54 dB / 0.9124`).*

### Wave 14: Native Principal Point, Checkpoint Resume, Periodic Eval, Mask Overlay & FP16 `ssim_dm_`
- **Native off-center `(cx, cy)` (`--native_pp`)**: Skips pinhole image recentering/border masking when enabled and applies `cx_offset_frac`/`cy_offset_frac` directly across rasterizer preprocess, temporal G-buffer, densification frequency stats, and 2DGS normal consistency (default stays `false` for full backward compatibility).
- **Checkpoint resume (`--resume DIR|PLY`, `--save_resume`)**: Saves/restores `optimizer.bin` (`IGSO` binary header, step, FP16/FP32 `sh_rest` moments, `compact_box_mult`, `sh_degree`, and optional `IGSB` BilaGrid / `IGSA` appearance tail) alongside `point_cloud.ply` in both CLI and `PlinthSplat.app`.
- **Periodic test evaluation (`--eval_every N`)**: Streams held-out test PSNR & `11×11` SSIM checkpoints during training and plots them directly over the Train PSNR curve in Studio `LiveChartsStripView`.
- **Studio mask overlay preview**: Adds a live translucent emerald mask overlay toggle in `IngestView.swift`'s thumbnail filmstrip (`masks/` or BiRefNet output dir).
- **FP16 `ssim_dm_` scratch buffer**: Halves `11×11` D-SSIM intermediate adjoint VRAM/bandwidth (`-21 MB` peak RSS on `playroom 7k` @ `1264×832`, identical `95.5 it/s` throughput, `ref_rel <= 1.0e-4`).

Measured on **Apple M4 Pro (24 GB unified memory)** (`7,000` iters Quality `-r 1 --eval --eval_every 1000 --save_resume`, native-GT `cbm=1.0`, AlexNet LPIPS on PyTorch MPS):

| Scene | Native Res | Final P | Train (s) | it/s | Peak RSS | Self-Eval PSNR / SSIM | Native-GT PSNR / SSIM | Test LPIPS (Alex) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `playroom` | 1264×832 | 873,977 | 73.60* | 95.1* | 1,739.4 MB | 30.10 / 0.9027 | **30.33 / 0.9099** | **0.1771** |
| `truck` | 979×546 | 995,017 | 93.53* | 74.8* | 1,730.5 MB | 24.28 / 0.8719 | **24.30 / 0.8726** | **0.1150** |
| `train` | 980×545 | 1,286,927 | 118.89* | 58.9* | 2,162.0 MB | 20.61 / 0.8038 | **20.63 / 0.8047** | **0.1791** |
| `drjohnson` | 1332×876 | 1,352,989 | 100.91* | 69.4* | 2,549.3 MB | 29.32 / 0.9024 | **29.37 / 0.9047** | **0.2024** |

*\*Train time includes 7 full test-set evaluations (`--eval_every 1000`). Without `--eval_every`, `playroom 7k` runs in `73.30s` (`95.5 it/s`, `1,735.6 MB` peak RSS).*

*Real-scene CLI `--resume` smoke test on `playroom` (`873,977` G, `7000 → 7020`): restored `optimizer.bin` cleanly in `0.22s`, completed 20 steps in `0.36s` (`1,558.2 MB` peak RSS, `30.05 dB / 0.9025` test).*

### Wave 15: Metal 4.1 `backward_render` & `loss_ssim11` Speed Optimizations
- **`backward_render` / `backward_render_depth` / `backward_render_depth_normal`**: Replaced inner-loop `if (splat_rank >= sg_max_c) continue;` tail checks with exact `k_start` skipping + decrementing `splat_rank`, and switched `T / max(1 - alpha, 1e-6)` to `fast::divide` (`kSubBatch=32` retained as M4 Pro occupancy sweet spot; verified `kSubBatch=16/64` and zero-TG-`red` direct simdgroup flush were slower due to atomic contention).
- **`loss_ssim11_*` coalesced `half4` `dm_buf` & magic divide**: Interleaved `(d_mu1, d_s11, d_s12, 0)` into a single 64-bit `half4` load/store per element (replacing 3 planar arrays) and replaced `i / 26u` with exact `(i * 2521u) >> 16u`.
- **Verified M4 Pro Speedups (Quality `-r 1`, 7k iters, zero warnings, `MTL_SHADER_VALIDATION=1` green)**:
  - `playroom 7k` (`873,792` G): **`71.89s` (`97.4 it/s`, `1,733.3 MB` RSS, `30.09 / 0.9027` self-eval)** — down from `73.30s` (`95.5 it/s`).
  - `truck 7k` (`994,702` G): **`91.13s` (`76.8 it/s`, `1,725.1 MB` RSS, `24.28 / 0.8718` self-eval)** — down from `92.94s` (`75.3 it/s`), **`2.66×` faster** than Brush 7k (`242s`).
  - Isolated `backward_render` (`P=100k`): `800×600` **`1.854 → 1.811 ms` (`-2.3%`)**, `1280×720` **`2.462 → 2.401 ms` (`-2.5%`)**.
  - Ablation note: `11×11` D-SSIM costs `6.83s` (`9.5%`) on `playroom 7k` vs `--fast_ssim` (`65.28s`) for **`+0.16 dB / +0.0013 SSIM`**. Enabling `--bilagrid` lowered uncalibrated holdout test PSNR on `train` (`20.61 → 20.26 dB`) and `drjohnson` (`29.32 → 27.16 dB`), so it remains opt-in.

### Wave 16: Gossamer-Inspired Parallel Tile-List Slicing (`> 512` Splats/Tile)
- Profiling real tile-list lengths on Apple M4 Pro showed extreme straggler skew: `train` hits **`44,824` splats** in a single quarter-res tile (**`16,730`** half, **`6,341`** full, median **`192`**), and `truck` hits **`10,819`** quarter (**`3,966`** half, **`1,752`** full, median **`145`**).
- Added atomic zero-scan slice allocation (`build_tile_slices` + `prepare_slice_dispatch`), concurrent short-tile + parallel-slice forward (`render_forward_training_short` + `render_forward_slices` + `join_slices_forward`), and concurrent front-to-back slice backward (`backward_render_slices`, no `T` division-back-out, skips occluded trailing slices via `slice_active`), preserving exact `IGS_SLICE_LEN = 512` parity (`grad_cos = 1.000000`, `rel_l2 = 1.22e-04`, `max_img_err = 5.42e-05` with `MTL_SHADER_VALIDATION=1`). Toggle off with `--no_tile_slicing`.
- **Verified M4 Pro A/B Benchmarks**:
  - `truck 1k Fast -r 1`: **`13.29s (75.3 it/s) → 11.83s (84.5 it/s)`** (**`-11.0%` / `1.12×` faster**, `23.52 dB`, `+3.9 MB` RSS)
  - `train 1k Fast -r 1`: **`15.41s (64.9 it/s) → 13.04s (76.7 it/s)`** (**`-15.4%` / `1.18×` faster**, `19.58 dB`, `+1.9 MB` RSS)
  - `train 7k Quality -r 1`: **`118.89s → 114.70s` (`61.0 it/s`, `-3.5%`, `20.64 / 0.8033` self-eval)**
  - `drjohnson 7k Quality -r 1`: **`100.91s → 98.45s` (`71.1 it/s`, `-2.4%`, `29.28 / 0.9021` self-eval)**
  - `truck 7k Quality -r 1`: **`91.13s → 90.30s` (`77.5 it/s`, `-0.9%`, `24.31 / 0.8718` self-eval)**
  - `playroom 7k Quality -r 1`: `71.89s → 72.28s` (`96.9 it/s`, `30.13 / 0.9028` self-eval; 0 tiles `> 512` at full res)

### Wave 17: Gossamer-Inspired Principal Point Refinement, Final-Quarter EMA & Linear `ColorMatch`
All three features are **opt-in** (also exposed in `PlinthSplat.app` `ConfigureView`) and verified under `MTL_SHADER_VALIDATION=1` (`instantgs-metal-wave17-test`):
- **Per-camera principal point optimization (`--opt_pp`, `--pp_lr F`)**: Sums exact analytical `dL/dcx = sum(dL_dmx)`, `dL/dcy = sum(dL_dmy)` in `backward_preprocess` via `simd_sum` into `grad_cam_pose[6..7]` (with `vw/W, vh/H` mip scaling during progressive training, clamped to `±1%` of `max(W, H)` drift, standalone safe without touching locked SE(3) poses, persisted in `optimizer.bin` via `IGSQ` tag while keeping `IGSP` backward-compatible). Verified `cos = 0.999999` vs FD (`cbm = 1.0`), recovering `(+2.50, -2.00) px` → `(0.037, 0.038) px` (`32.26 → 58.55 dB`, `locked_vm_diff = 0`).
- **Final-quarter EMA averaging (`--ema_final`)**: Tracks `float4(log_scale_xyz, opacity_logit)` EMA (`decay = 0.98`) over `iter >= 0.75 * iterations` after densification stops, encoded directly on the training command buffer (zero async stall on steady-state steps; `max_err = 1.50e-07` vs FP64 reference) and applied before final eval/export.
- **Linear-light `ColorMatch` pre-pass (`--color_match`, `metal/cli/color_match.h`)**: Projects shared sparse 3D points into unclipped `20..225` pixels, solves 6-round Cauchy IRLS per RGB channel in log-linear space with highlight-preserving shoulder rolloff above `0.8` linear, and applies LUTs in place across `image_chw`, `image_chw_half`, and `image_chw_quarter` (prints warning when `--low_vram` / `--image_cache_mb > 0`). Synthetic test recovers `0.698..1.405×` gains (true `0.70..1.40×`), cutting inter-view log-variance **`-97.1%`** (`0.04810 → 0.00141`) while preserving clipped white (`255`).

Measured on **Apple M4 Pro (24 GB unified memory)** (`7,000` iters Quality `-r 1 --eval`, compared vs Wave 16 baseline):

| Scene / Flags | Train (s) / it/s | Final P | Peak RSS | Train PSNR / SSIM | Test PSNR / SSIM (raw holdout) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `playroom` (W16 base) | 72.28 / 96.9 | 874,564 | 1,733.9 MB | 34.32 / 0.9354 | 30.13 / 0.9028 |
| `playroom --ema_final` | 72.50 / 96.5 | 874,775 | 1,748.1 MB | **34.37 / 0.9355** | 30.09 / 0.9025 |
| `truck` (W16 base) | 90.30 / 77.5 | 993,186 | 1,727.9 MB | 25.84 / 0.8909 | 24.31 / 0.8718 |
| `truck --ema_final` | 90.46 / 77.4 | 994,864 | 1,735.1 MB | **25.90 / 0.8916** | **24.33 / 0.8724** |
| `truck --opt_poses --opt_pp` | **90.26 / 77.6** | 998,100 | 1,731.2 MB | **26.04 / 0.8959** | 24.05 / 0.8652* |
| `train` (W16 base) | 114.70 / 61.0 | 1,284,510 | 2,163.6 MB | 23.53 / 0.8484 | 20.64 / 0.8033 |
| `train --color_match` (`0.361..4.953×`) | **113.75 / 61.5** | 1,268,246 | 2,296.2 MB | **24.17 / 0.8526** | 19.20 / 0.7833* |
| `drjohnson` (W16 base) | 98.45 / 71.1 | 1,348,448 | 2,534.6 MB | 33.57 / 0.9330 | 29.28 / 0.9021 |
| `drjohnson --color_match` (`0.578..1.676×`) | 99.70 / 70.2 | 1,357,074 | 2,804.6 MB | 32.77 / 0.9309 | 27.41 / 0.8973* |

*\*Holdout test views remain uncalibrated (unadjusted exposure and raw COLMAP poses/principal points), so uncalibrated test PSNR drops even when training consistency jumps (`+0.20 dB` on `truck --opt_poses --opt_pp`, `+0.64 dB` on `train --color_match`). All three flags stay opt-in for real-world uncalibrated / multi-lens / variable-exposure captures.*

### Wave 19: Plinth iOS HEIC Embedded Depth, Gravity Metadata & `ARQuickScan.json`
Native macOS capture support for **Plinth iOS** captures (`metal/cli/heic_capture.{h,mm}`, `instantgs-heic-extract`, `colmap_loader.mm`, `capture_to_splat.py`, `PlinthSplat.app`):
- **Embedded HEIC `AVDepthData` & Plinth gravity (`instantgs-heic-extract`)**: Reads Apple auxiliary `kCGImageAuxiliaryDataTypeDepth`/`Disparity` directly via `AVDepthData` (detecting `AVDepthDataAccuracyAbsolute` metric LiDAR vs relative disparity, preserving `AVCameraCalibrationData` focal length) and Plinth EXIF/TIFF gravity (`MakerNote`, `UserComment "GRAVITY:...;PlinthFocus:..."`, `TIFF ImageDescription "PlinthGravity:..."`, plus `<stem>_gravity.TXT` and `<stem>_depth.TIF` sidecars). Transforms `CMDeviceMotion.gravity` into the EXIF-oriented OpenCV camera frame (`0.0000°` error across orientations `1, 6, 3, 8`), bakes EXIF orientation into exported JPEG + float32 `.npy` depth maps, and filters `*_depth.tif`/`*_depth.tiff` sidecars out of RGB photo discovery. Also supports direct in-process `.heic` depth/gravity loading in `colmap_loader.mm`.
- **Gravity-aligned world leveling & LiDAR metric scale alignment (`capture_to_splat.py`)**: After COLMAP/GLOMAP or neural pose estimation on Plinth HEIC folders, `align_colmap_with_plinth_meta()` rotates `sparse/0` so robust mean gravity aligns to OpenCV `(0, +1, 0)` (rejecting `> 25°` outliers in pass 2, flagging `> 15°` views), scales camera translations & sparse 3D points to **true meters** via median LiDAR/SfM depth ratio (`rel_mad <= 0.35`, verified `2.5000×` exact recovery), writes `gravity.json`, and skips DA3 mono-depth when real Plinth depth is present.
- **Native `ARQuickScan.json` loader (`colmap_loader.mm`, Studio)**: Auto-detects `ARQuickScan.json` (ARKit column-major poses + intrinsics + raw/smoothed Float32 `.bin` depth + UInt8 `.bin` confidence masking + ARKit `(0, -1, 0)` gravity vector per view) and seeds Gaussians directly from reliable LiDAR depth.
- **Analytical SO(3) gravity prior (`--gravity_reg F`)**: When `--opt_poses` is enabled and per-view gravity is available (default `0.02`, configurable in CLI & Studio `ConfigureView`), `CameraPoseOptimizer::step_view` adds the exact left-multiplicative tangent gradient $\lambda_g (\mathbf{g}_c \times \mathbf{R}_{w2c}\mathbf{g}_w)$ (`cos = 0.99999996` vs FD, `17.91° → 0.0000°` tilt convergence) to suppress roll/pitch drift while leaving yaw free.
- **Studio app integration**: `IGSStudioEngine::probeInputAtPath:` detects Plinth HEIC depth/gravity and `ARQuickScan.json` (`LiDAR` / `Depth` / `Gravity` badges in `PhotoArea`), bundles `instantgs-heic-extract` inside `PlinthSplat.app/Contents/MacOS/`, and exposes `Gravity Prior` in `ConfigureView`.

### Wave 20: Native `colmap-metal` Integration (Built-in `ColmapSparse` + Desktop `global_mapper`)
Replaces CPU-only macOS COLMAP/GLOMAP with two complementary Metal-accelerated SfM paths from [`lanxinger/colmap-metal`](https://github.com/lanxinger/colmap-metal):
- **Built-in `instantgs-sfm-metal` (`ColmapSparse`, zero external installs)**: Discovers `ColmapSparse.xcframework` (`INSTANTGS_COLMAP_SPARSE_DIR`, `$COLMAP_METAL_DIR`, or local checkout), bundles `instantgs-sfm-metal`, `sift.metallib`, and `ColmapSparse_THIRD_PARTY_NOTICES.md` inside `PlinthSplat.app`, runs Metal GPU SIFT extraction/matching + Accelerate Sparse BA in-process, seeds initial intrinsics from Plinth `AVCameraCalibrationData`/EXIF (`focal_px`), auto-caps >16 MP photos (e.g. 48 MP HEICs), streams `SFM_PROGRESS` directly to Studio, remaps `000001.jpg` outputs back to Plinth `plinth_meta.json`/`depths/*.npy`, and supports optional `--refine-arquickscan` known-pose BA via `cm_sparse_job_create_with_poses()`.
- **Desktop `colmap-metal` CLI (`--pose-backend colmap-metal`, `COLMAP_BIN`, `--colmap-bin`)**: Probes `colmap -h` for `"with Metal"` and built-in `"global_mapper"`, automatically passes `--FeatureExtraction.use_gpu 1`, `--FeatureMatching.use_gpu 1`, and `--FeatureMatching.guided_matching 1`, and runs `colmap global_mapper` directly (no separate `glomap` install required).
- **Updated `auto` routing**: Prefers built-in `ColmapSparse-Metal` for `2..256` images (falling back to desktop `colmap-metal` `global_mapper` for `>128` unordered sets, `colmap`/`glomap`, or neural `DA3-Pose`/`VGGT-1B`).
- **M4 Pro verification (`instantgs-metal-wave20-test`, 12 real `truck` images, `MTL_SHADER_VALIDATION=1`)**:
  - `ColmapSparse-Metal`: **12/12 views, 4,735 points, `0.4822 px` reproj error, `6.78s`**.
  - `COLMAP-Metal-Global` (`global_mapper`): **12/12 views, `9.63s`**.

### Wave 21: Turntable Mode (Pre-Pose BiRefNet Masking) & Smart SfM → Neural Fallback
- **Smart SfM → Neural Pose Fallback (`--min-reg-frac`, default `0.5`; `--neural-fallback-max-views`, default `64`)**: In `auto` mode, enforces `min_reg_frac` across both `ColmapSparse-Metal` and desktop `colmap-metal`. When SfM fails or registers fewer than `ceil(n_imgs * min_reg_frac)` views, `auto` backs up original filenames/sidecars, automatically tries `DA3-Pose` / `VGGT-1B` (with `--opt_poses` enabled), or cleanly retains the best partial SfM reconstruction if neural pose is unavailable or exceeds `neural_fallback_max_views`.
- **Turntable Capture Mode (`--turntable` / Studio toggle)**: Runs BiRefNet (or reuses explicit `--masks DIR`) **before** posing to remove static backgrounds during alignment and reuses the exact same masks for training (zero double BiRefNet inference):
  - **Desktop `colmap-metal` (preferred when installed in turntable mode)**: Stages exact-size `<image_name>.png` masks and passes native `--ImageReader.mask_path` to `colmap feature_extractor`.
  - **Built-in `ColmapSparse-Metal` & Neural Pose (`DA3-Pose` / `VGGT-1B`)**: Composites eroded/feathered mid-gray masked copies for feature extraction / ViT inference (suppressing silhouette-edge keypoints and filtering `points3D.ply` to foreground pixels only), then restores original unmasked RGB images for training.
- **Studio UI (`ConfigureView.swift`, `StudioViewModel.swift`)**: Adds **Turntable Capture (Mask Before Posing)** toggle, automatic fallback status hint, and sparse-capture (`<= 16` photos) hint recommending `DA3-Pose` / `VGGT-1B`.
- **Verification (`metal/tests/test_wave21.py`)**: All 7 tests pass, including real desktop `colmap-metal` `--ImageReader.mask_path` (`COLMAP-Metal-Global: 6/6 views registered with mask_path` on `truck`, `Mask: Yes` on every frame), stale `.bin` cleanup before neural fallback, full `ColmapSparse` partial snapshot restore, neural exception recovery, and `neural_fallback_max_views` enforcement across no-SfM shortcuts.

### Wave 22: Zero-Python Native Studio (CoreML BiRefNet & DA3 + Apple Vision + AVFoundation + C++ Plinth Alignment)
Turns **Plinth Splat** (`PlinthSplat.app`) into a self-contained native macOS app that no longer requires Python for standard capture-to-splat workflows:
- **Native C++ Plinth COLMAP Alignment (`metal/cli/plinth_align.{h,mm}`)**: Ports gravity leveling (`R_level @ g_mean -> (0, +1, 0)`), metric LiDAR scale alignment (track-observed `POINT3D_ID` with z-buffer fallback), atomic `images.{bin,txt}` / `points3D.{bin,txt,ply}` rewriting, and `gravity.json` emission into `libinstantgs_metal.a` and exposes `IGSStudioEngine.alignColmapAtPath:plinthMetaPath:error:` + `writeNpyFloat32:width:height:toPath:error:`.
- **Native CoreML & Apple Vision Runner (`NativeCoreMLRunner.swift`)**: Loads compiled `.mlmodelc` or compiles `.mlpackage` models once into `~/Library/Caches/PlinthSplat/CoreML/` (`computeUnits = .all`). Supports selecting **BiRefNet** (default: CoreML `.mlpackage` when set, else PyTorch MPS, or Apple Vision fallback) or fast built-in macOS **Apple Vision** (`VNGenerateForegroundInstanceMaskRequest`, zero downloads, zero Python) via the Studio UI (`MaskBackend`) or CLI (`--mask-backend vision`, backed by `instantgs-vision-mask`). Runs **CoreML DA3** (`PLINTH_DA3_COREML` or UI picker) to generate `pearson_disp` `.npy` disparity maps with canonical manifest caching.
- **Native Capture Pipeline (`NativeCapturePipeline.swift`)**: Replaces `capture_to_splat.py` for Studio workflows with `AVFoundation` sharp-frame video extraction (Laplacian variance temporal binning), `instantgs-heic-extract` staging, `ARQuickScan.json` Metal SIFT BA refinement, turntable pre-pose masking, `instantgs-sfm-metal` / desktop `colmap-metal` orchestration, collision-free `000001.jpg` remapping, and C++ Plinth alignment. Falls back to Python only if explicitly running PyTorch MPS `DA3-Pose`/`VGGT-1B` or if native SfM under-registers and Python is present.
- **Verification (`instantgs-metal-wave22-test`, `MTL_SHADER_VALIDATION=1`)**: All 4 tests pass — C++ Plinth alignment (`scale=2.5000`, `gravity.json` + `.bin` + `.ply`), `writeNpyFloat32` v1.0 `<f4` round-trip, `detectLocalTools` (`native_pipeline=1 vision_mask=1 colmap_sparse=1 heic_extract=1 colmap_metal=1`), and zero-`ffmpeg` `AVAssetWriter`→`AVAssetImageGenerator` frame extraction.

### Wave 23: Visual-Hull Floater Culling, iOS EXIF Exposure Compensation, Native Turntable MP4 & Batch Queue
- **Visual-hull floater culling (`--visual_hull_cull`, `--visual_hull_every N`)**: `DensityManager::run_visual_hull_prune` projects live Gaussians against foreground masks via parallel `dispatch_apply` with a conservative 5-point `±4 px` margin check and compacts survivors while preserving Adam moments (`alive >= min(P, 100u)` safety guard). Auto-enabled when `Turntable` mode is active in Studio.
- **iOS EXIF EV100 exposure compensation (`--exif_exposure`)**: `heic_capture.mm` reads `ExposureTime`, `FNumber`, and `ISOSpeedRatings` (falling back to `ISOSpeed`) into `plinth_meta.json`, computes `EV100 = log2(N²/t) - log2(ISO/100)`, and `colmap_loader.mm` applies shoulder-preserving (>0.8 linear) sRGB→linear→gain→sRGB LUTs across full/half/quarter mips and `ViewImageCache::acquire_full_res`.
- **Native 360° turntable MP4 export (`IGSStudioEngine.exportTurntableMP4ToPath:...`)**: Reuses Metal 4.1 `renderToTexture:` → `CVPixelBuffer` → `AVAssetWriter` (H.264 `.mp4`, zero `ffmpeg`) with `720p`/`1080p` and `4s`/`6s`/`8s` presets in `ExportStudioView`, restoring camera pose and principal-point state afterward.
- **Studio Batch Queue (`BatchQueueView.swift`, `⇧⌘B`)**: Drop multiple Plinth capture folders into a sequential headless queue exporting `.sog`, `.usdz`, and 360° turntable `.mp4` preview videos.
- **Verification (`instantgs-metal-wave23-test`, `MTL_SHADER_VALIDATION=1`)**: All 3 tests pass — visual-hull culling (`100/200` floaters pruned, `100` interior retained), EXIF EV100 normalization (`gains=(1.00, 2.00, 0.50) -> matched u8=(137, 137, 137)`), and native H.264 MP4 export (`13836 B`, `0.40s`, `320×180 · 12f @ 30fps`).

### Wave 24: Gossamer-Inspired Diagnostics, 3D Frustums & Picking, Motion-Spaced Video & Vision Pair Retrieval
- **Per-photo SfM diagnostics & "Needs Attention" UX (`IGSStudioEngine.inspectColmapDiagnosticsAtPath:`)**: Parses COLMAP `images.{bin,txt}` point support and `plinth_meta.json` / EXIF EV100 gains (handling `_cs_name_map.json` remapping), classifying photos as **Used** (green), **Used with doubts** (orange: `<40` support points or `>2×` exposure shift), or **Left out** (red: `no_detail` / `no_overlap` / `unregistered`) with **All / Needs Attention** filtering, thumbnail badges, and actionable shooting advice in `PhotoCard`.
- **Sparse 3D preview, clickable 3D camera frustums (`⌘K`) & live selection (`camera_selected_vert`)**: Adds `loadSparsePreviewAtColmapDir:`, `renderOverlaysToCommandBuffer:`, and `pickCameraAtScreenX:y:` to `IGSStudioEngine`. COLMAP ingests and post-SfM handoffs frame all camera frustums and up to `150k` sparse points immediately before training; clicking any frustum in 3D selects its photo and highlights it in cyan.
- **Motion-spaced video selection & Live Photo filtering (`NativeCapturePipeline.swift`)**: Single-pass `AVAssetReader` Y-plane scan (`64×36` coarse-to-fine SAD shift + Laplacian sharpness) selects sharp frames evenly spaced along camera travel (skipping redundant pauses and locally blurry spikes, falling back to uniform time bins on static clips). Ignores Live Photo companion `.mov` files when paired images are dropped.
- **Apple Vision top-24 pair retrieval (`NativeCoreMLRunner.computeVisionTopKPairs`)**: Computes `VNGenerateImageFeaturePrintObservation` embeddings (zero bundled weights, Apache-clean) for unordered desktop `colmap-metal` sets with `>32` photos and feeds `vision_pairs.txt` into `colmap matches_importer` (with automatic `exhaustive_matcher` fallback).
- **Verification (`instantgs-metal-wave24-test`, `MTL_SHADER_VALIDATION=1`)**: All 4 tests pass — diagnostics (`used=3, few_points=1, exposure=1, no_detail=1, no_overlap=1`), sparse preview/frustum overlay + cyan highlight + pick HIT/MISS (`bright=448 px, cyan_selected=16 px`), motion-spaced video Y-plane scan (`pan_diff=33.70, pause_diff=0.00`), and Vision FeaturePrint similarity (`similar=0.1440 < dissimilar=0.7831`).

### Wave 25: Multi-Lens EXIF Grouping, In-SfM `(cx, cy)` & Pose Retry, Live SfM Streaming & GPU Image Prep
- **Multi-lens EXIF grouping (`heic_capture`, `heic_extract_main`, `instantgs-sfm-metal`, `NativeCapturePipeline`)**: Extracts TIFF Make/Model, EXIF `LensModel`, `FocalLength`, and `FocalLengthIn35mmFilm` to build normalized `lens_group_key` buckets (resilient to autofocus breathing via 35 mm-equivalent rounding while keeping distinct lenses separate; untagged photos bucket cleanly as `<W>x<H>|||default`). `instantgs-sfm-metal --multi-lens <0|1>` (default `1`) assigns one COLMAP `calibration_id` per lens group with median focal seeding; desktop COLMAP auto-switches to per-image intrinsics when `>1` distinct lenses are detected.
- **In-SfM `(cx, cy)` optimization & outlier pose-retry (`sfm_refine.h/.mm`, `instantgs-sfm-metal`, `IGSStudioEngine.refineColmapSparseAtPath:`)**: Runs Lambda-Twist P3P RANSAC + Huber pose-only LM refinement for high-residual cameras, prunes gross outlier observations (`>6 px` or behind camera), re-triangulates degraded tracks via Accelerate `dsyev_` DLT + GN polish, and runs exact Levenberg-Marquardt Schur-complement bundle adjustment (Accelerate `dposv_`) refining focal lengths, distortion, and shared or per-image `(cx, cy)`. Exposed via `--refine-pp <0|1>`, `--refine-pp-per-image <0|1>`, and `--pose-retry <0|1>` (plus automatic boosted-overlap retry in `instantgs-sfm-metal` if registration fails or drops below `90%`).
- **Live-streaming SfM progress into the 3D viewport (`IGSStudioEngine.updateSparsePreviewAtSparseDir:imagesDir:resetCamera:`, `SFM_SNAPSHOT`)**: Streams sparse camera frustums and points into Studio's Metal viewport while preserving the user's orbited camera (`resetCamera:NO`). Parses `SFM_PROGRESS` / `SFM_SNAPSHOT` from `instantgs-sfm-metal`, polls `--Mapper.snapshot_path` every `400 ms` during incremental `colmap mapper`, pushes a gravity-leveled snapshot right after `alignColmap`, and displays determinate progress plus live camera/point counts in `WorkingSidebarView` and `MetalViewportView`.
- **Metal 4.1 GPU image prep & lens undistortion (`image_prep.metal`, `colmap_loader`, `instantgs-train --no_gpu_image_prep`)**: Moves RGBA8→CHW8 conversion (with alpha unpremultiply, mask fusion, invert, and divergence-free `simd_sum` valid pixel counting), lens undistortion across all 9 COLMAP models (RGB + mask + discontinuity-aware depth), and 2×/4× box/mask/depth mip generation to Metal 4.1 compute kernels (CPU fallback via `--no_gpu_image_prep`).
- **Verification (`instantgs-metal-wave25-test`, `MTL_SHADER_VALIDATION=1`)**: All 4 tests pass — multi-lens EXIF grouping (3 distinct lenses separated, autofocus breathing merged, untagged `128x96|||default`), in-SfM BA + P3P retry (`retried=12, recovered=12, pruned=111, reproj=30.87->0.1039px, fx=519.98, fy=522.04, pp=(337.91,226.73) [err=0.73px], k1=-0.0796 [err=0.0004], per-img reproj=0.1037px`), live-streaming sparse preview (`4->10 cams, 20->80 pts, orbited pose preserved`), and GPU image prep parity across all 6 camera models + masks + depth (`<=1` RGB diff, `>=99.9%` mask agreement, `<=1e-4` depth; `1600×1200` OPENCV full load+undistort+mips: GPU `18.83 ms` vs CPU `23.73 ms`, `1.26×`).

### Releases & Continuous Integration
- Latest Apple Silicon binaries & Python wheel (Metal 4.1, macOS 27+): [v1.4.1 Release](https://github.com/lanxinger/plinth-splat/releases/tag/v1.4.1) (`plinth-splat-v1.4.1-macos-arm64.tar.gz`, `PlinthSplat-v1.4.1-macos-arm64.dmg`, `PlinthSplat-v1.4.1-macos-arm64.app.zip`, `InstantGS-v1.4.1-macos-arm64.app.zip`, `instantgs_metal-1.4.1-cp313-cp313-macosx_27_0_arm64.whl`, and self-contained source tarball). Final Metal 3.1 release (macOS 14–26): [v0.4.0-metal Release](https://github.com/lanxinger/plinth-splat/releases/tag/v0.4.0-metal).
- GitHub Actions workflow [`.github/workflows/metal-macos.yml`](../.github/workflows/metal-macos.yml) is configured for **manual `workflow_dispatch` only** due to GitHub hosted macOS arm64 runner capacity constraints.

### Running Verification Suites
```bash
./build/instantgs-metal-test
./build/instantgs-metal-train-test
./build/instantgs-metal-phase3-test
./build/instantgs-metal-phase4-test
./build/instantgs-metal-wave5-test
./build/instantgs-metal-wave6-test
./build/instantgs-metal-wave7-test
./build/instantgs-metal-wave8-test
./build/instantgs-metal-wave9-test
./build/instantgs-metal-wave10-test
./build/instantgs-metal-wave11-test
./build/instantgs-metal-wave12-test
./build/instantgs-metal-wave13-test
./build/instantgs-metal-wave14-test
./build/instantgs-metal-wave16-test
./build/instantgs-metal-wave17-test
./build/instantgs-metal-wave19-test
./build/instantgs-metal-wave20-test
./build/venv/bin/python metal/tests/test_wave21.py
./build/instantgs-metal-wave22-test
./build/instantgs-metal-wave23-test
./build/instantgs-metal-wave24-test
./build/instantgs-metal-wave25-test
./build/instantgs-studio-test
```

## Python & PyTorch MPS Bindings

Install as an editable package (builds `_instantgs_metal` and stages `instantgs_metal.metallib`):
```bash
uv venv --python python3.13 build/venv
uv pip install --python build/venv/bin/python pybind11 numpy torch
uv pip install --python build/venv/bin/python --no-build-isolation -e metal/python
build/venv/bin/python metal/tests/test_python_bindings.py
build/venv/bin/python metal/scripts/train_mps.py --synthetic --iterations 120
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
