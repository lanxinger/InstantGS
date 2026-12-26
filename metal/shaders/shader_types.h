#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define IGS_STATIC_ASSERT static_assert
#define IGS_CONST constant constexpr
#else
#include <cstdint>
#define IGS_STATIC_ASSERT static_assert
#define IGS_CONST constexpr
#endif

// Tile dimensions matching InstantGS (BLOCK_X=16, BLOCK_Y=8, BLOCK_SIZE=128).
IGS_CONST uint32_t IGS_BLOCK_X = 16;
IGS_CONST uint32_t IGS_BLOCK_Y = 8;
IGS_CONST uint32_t IGS_BLOCK_SIZE = IGS_BLOCK_X * IGS_BLOCK_Y;

// Scan / radix sort constants.
IGS_CONST uint32_t IGS_SCAN_THREADS = 256;
IGS_CONST uint32_t IGS_SCAN_ITEMS_PER_THREAD = 2;
IGS_CONST uint32_t IGS_SCAN_BLOCK_ITEMS = IGS_SCAN_THREADS * IGS_SCAN_ITEMS_PER_THREAD;  // 512

IGS_CONST uint32_t IGS_RADIX_THREADS = 256;
IGS_CONST uint32_t IGS_RADIX_BITS = 8;
IGS_CONST uint32_t IGS_RADIX_BINS = 1u << IGS_RADIX_BITS;  // 256
IGS_CONST uint32_t IGS_RADIX_ITEMS_PER_THREAD = 8;
IGS_CONST uint32_t IGS_RADIX_BLOCK_ITEMS = IGS_RADIX_THREADS * IGS_RADIX_ITEMS_PER_THREAD;  // 2048

// InstantGS rasterizer constants (verified from kernels.h, projection.cuh, formats.h).
IGS_CONST float IGS_NEAR_PLANE = 0.2f;
IGS_CONST float IGS_FRUSTUM_GUARD = 1.3f;
IGS_CONST float IGS_FILTER_VARIANCE = 0.1f;
IGS_CONST float IGS_DETERMINANT_FLOOR = 1e-6f;
IGS_CONST float IGS_LOG2E = 1.4426950408889634f;
IGS_CONST float IGS_CONIC_LOG2_SCALE = -0.5f * IGS_LOG2E;
IGS_CONST int IGS_MIN_ALPHA_EXPONENT = 8;
IGS_CONST float IGS_MIN_ALPHA_LOG2 = -8.0f;
IGS_CONST float IGS_INV_MIN_ALPHA = 256.0f;
IGS_CONST float IGS_MAX_ALPHA = 255.0f / 256.0f;
// Real transmittance stop threshold (InstantGS uses kHalfColorScale/8192 = 1/64 on 128-scaled T -> 1/8192 real T).
IGS_CONST float IGS_STOP_TRANSMITTANCE = 1.0f / 8192.0f;
IGS_CONST float IGS_CUTOFF_MARGIN_BASE = 0.0625f;
IGS_CONST float IGS_CUTOFF_MARGIN_TERMS = 1.0f / 262144.0f;

// SH layout constants (matches instantgs/common/formats.h).
IGS_CONST int IGS_SH_REST_COEFFS = 15;
IGS_CONST int IGS_SH_REST_VALUES = 45;
IGS_CONST int IGS_SH_REST_ROWS = 47;
IGS_CONST int IGS_SH_BLOCK_GAUSSIANS = 32;
IGS_CONST int IGS_SH_BLUE_OFFSET = 64;

// Note: NEVER put MSL float3 in shared C++/MSL structs (MSL float3 is 16-byte aligned).
// Always use scalar floats or float[N].

struct ScanUniforms {
    uint32_t count;
    uint32_t num_blocks;
    uint32_t write_total;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(ScanUniforms) == 16, "ScanUniforms size");

struct RadixUniforms {
    uint32_t count;
    uint32_t num_blocks;
    uint32_t bit_shift;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(RadixUniforms) == 16, "RadixUniforms size");

struct PreprocessUniforms {
    float viewmatrix[16];     // world_view_transform = W2C^T stored row-major (same as InstantGS)
    float cam_pos[4];         // xyz + pad
    float limx;
    float limy;
    float focal_x;
    float focal_y;
    float image_centre_x;
    float image_centre_y;
    float last_pixel_x;
    float last_pixel_y;
    float compact_box_mult;
    float scale_modifier;
    uint32_t num_gaussians;
    uint32_t sh_degree;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t width;
    uint32_t height;
    uint32_t sh_rest_is_float;  // 0 = InstantGS quantized int8 blocks, 1 = raw float [P, 3, 15]
    float min_opacity_cutoff;   // > 0: cull Gaussians with sigmoid(opacity) < cutoff (inference only)
    float max_scale_cutoff;     // > 0: cull Gaussians with max axis scale > cutoff (inference only)
    uint32_t has_filter_3d;     // 1 = apply Mip-Splatting 3D smoothing variance buffer
    float filter_2d_var;        // 2D EWA/Mip screen-space low-pass variance (default 0.1)
    uint32_t is_2dgs;           // 1 = planar tangent disk (s_eff.z = 0)
    float jitter_x;             // subpixel x offset added to image_centre_x (temporal AA)
    float jitter_y;             // subpixel y offset added to image_centre_y (temporal AA)
};
IGS_STATIC_ASSERT(sizeof(PreprocessUniforms) == 176, "PreprocessUniforms size");

// Per-projected Gaussian geometry & conic (FP32 for exact parity).
struct Mean2DConicOpacity {
    float x;
    float y;
    float conic_a;        // positive (negated conic * kConicLog2Scale)
    float conic_b;        // signed   (negated conic * kConicLog2Scale)
    float conic_c;        // positive (negated conic * kConicLog2Scale)
    float opacity;        // filtered sigmoid opacity in [0, 1]
    float depth;          // view-space z > 0
    float filter_factor;  // sqrt(det_unfiltered / det_filtered)
};
IGS_STATIC_ASSERT(sizeof(Mean2DConicOpacity) == 32, "Mean2DConicOpacity size");

// AoS projected gradient buffer layout [P, 11] (total floats = P * IGS_PROJ_GRAD_FIELDS).
IGS_CONST uint32_t IGS_PROJ_GRAD_FIELDS = 11;
IGS_CONST uint32_t IGS_GRAD_MEAN_X = 0;
IGS_CONST uint32_t IGS_GRAD_MEAN_Y = 1;
IGS_CONST uint32_t IGS_GRAD_CONIC_A = 2;
IGS_CONST uint32_t IGS_GRAD_CONIC_B = 3;
IGS_CONST uint32_t IGS_GRAD_CONIC_C = 4;
IGS_CONST uint32_t IGS_GRAD_COLOR_R = 5;
IGS_CONST uint32_t IGS_GRAD_COLOR_G = 6;
IGS_CONST uint32_t IGS_GRAD_COLOR_B = 7;
IGS_CONST uint32_t IGS_GRAD_OPACITY_W = 8;
IGS_CONST uint32_t IGS_GRAD_ABS_MEAN_X = 9;
IGS_CONST uint32_t IGS_GRAD_ABS_MEAN_Y = 10;

struct LossUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t pad;
    float lambda_l1;
    float lambda_dssim;
    float lambda_l2;
    float C1;
    float C2;
    float inv_count;
    float pad0;
    float pad1;
};
IGS_STATIC_ASSERT(sizeof(LossUniforms) == 48, "LossUniforms size");

struct BackwardRenderUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t grid_x;
    uint32_t grid_y;
    float bg_r;
    float bg_g;
    float bg_b;
    uint32_t num_gaussians;
    float distort_weight;
    uint32_t has_mask;
    uint32_t pad0;
    uint32_t pad1;
};
IGS_STATIC_ASSERT(sizeof(BackwardRenderUniforms) == 48, "BackwardRenderUniforms size");

struct BackwardPreprocessUniforms {
    float viewmatrix[16];     // world_view_transform = W2C^T stored row-major
    float cam_pos[4];         // xyz + pad
    float limx;
    float limy;
    float focal_x;
    float focal_y;
    float scale_modifier;
    uint32_t num_gaussians;
    uint32_t sh_degree;
    uint32_t sh_rest_is_float;
    float filter_2d_var;
    uint32_t has_filter_3d;
    uint32_t has_depth_grad;
    uint32_t flags;           // bit 0 = is_2dgs, bit 1 = has_normal_grad, bit 2 = opt_pose
};
IGS_STATIC_ASSERT(sizeof(BackwardPreprocessUniforms) == 128, "BackwardPreprocessUniforms size");

struct AdamUniforms {
    uint32_t count;
    uint32_t step;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float inv_bc1;
    float inv_bc2_sqrt;
    float weight_decay;
    float scale_reg;
    float pad0;
    float pad1;
};
IGS_STATIC_ASSERT(sizeof(AdamUniforms) == 48, "AdamUniforms size");

struct RGBOpacity {
    float r;
    float g;
    float b;
    float opacity_exp;  // log2(min(opacity, kMaxAlpha))
};
IGS_STATIC_ASSERT(sizeof(RGBOpacity) == 16, "RGBOpacity size");

struct TileRect {
    uint32_t min_x;
    uint32_t max_x;
    uint32_t min_y;
    uint32_t max_y;
};
IGS_STATIC_ASSERT(sizeof(TileRect) == 16, "TileRect size");

struct BinningUniforms {
    uint32_t num_gaussians;
    uint32_t num_tiles;
    uint32_t num_pairs;
    uint32_t grid_x;
    uint32_t grid_y;
    float compact_box_mult;
    float last_pixel_x;
    float last_pixel_y;
    uint32_t tile_bits;
    uint32_t depth_bits;
    uint32_t pad0;
    uint32_t pad1;
};
IGS_STATIC_ASSERT(sizeof(BinningUniforms) == 48, "BinningUniforms size");

struct RenderUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t grid_x;
    uint32_t grid_y;
    float bg_r;
    float bg_g;
    float bg_b;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(RenderUniforms) == 32, "RenderUniforms size");

struct TileRange {
    uint32_t start;
    uint32_t end;
};
IGS_STATIC_ASSERT(sizeof(TileRange) == 8, "TileRange size");

struct ViewerOverlayUniforms {
    float view[16];
    float proj_x;
    float proj_y;
    float proj_z;
    float proj_w;
    float pixel_x;
    float pixel_y;
    float point_size;
    float ellipsoid_scale;
    float camera_scale;
    float cx_shift;
    float cy_shift;
    float pad2;
};
IGS_STATIC_ASSERT(sizeof(ViewerOverlayUniforms) == 112, "ViewerOverlayUniforms size");

struct OverlayVertex {
    float x, y, z;
    float r, g, b;
};
IGS_STATIC_ASSERT(sizeof(OverlayVertex) == 24, "OverlayVertex size");

struct EllipsoidInstance {
    float x, y, z;
    float r, g, b;
    float rx, ry, rz;
    float qw, qx, qy, qz;
};
IGS_STATIC_ASSERT(sizeof(EllipsoidInstance) == 52, "EllipsoidInstance size");

// --- Phase 3: Densification, Frequency Statistics & Morton Reorder ---

struct DensificationStats {
    float grad_accum;
    float grad_abs_accum;
    uint32_t denom;
    float max_screen_extent;
};
IGS_STATIC_ASSERT(sizeof(DensificationStats) == 16, "DensificationStats size");

struct FreqStats {
    uint32_t accum_view_count;
    uint32_t eta_high_count;
    uint32_t eta_low_count;
    uint32_t split_k_packed;  // byte 0=kx, byte 1=ky, byte 2=kz (each 1..4)
};
IGS_STATIC_ASSERT(sizeof(FreqStats) == 16, "FreqStats size");

struct DensityStatsUniforms {
    uint32_t count;
    uint32_t width;
    uint32_t height;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(DensityStatsUniforms) == 16, "DensityStatsUniforms size");

struct FreqStatsUniforms {
    float viewmatrix[16];
    float focal_x;
    float focal_y;
    float cx;
    float cy;
    float limx;
    float limy;
    uint32_t width;
    uint32_t height;
    uint32_t count;
    uint32_t seed;
    float opacity_threshold;
    float grad_threshold;
    float eta_high_threshold;
    float eta_low_threshold;
    float scale_modifier;
    uint32_t flags;  // bit 0 = has_mask, bit 1 = is_2dgs
};
IGS_STATIC_ASSERT(sizeof(FreqStatsUniforms) == 128, "FreqStatsUniforms size");

struct LongAxisSelectUniforms {
    uint32_t count;
    uint32_t opacity_gate;
    float grad_threshold;
    float child_opacity_scale;
    float prune_min_opacity;
    float score_base;
    float score_weight;
    float ratio_eps;
    float screen_extent_threshold;
    uint32_t mass_conserving;
    uint32_t pad0;
    uint32_t pad1;
};
IGS_STATIC_ASSERT(sizeof(LongAxisSelectUniforms) == 48, "LongAxisSelectUniforms size");

struct LongAxisSplitUniforms {
    uint32_t old_count;
    uint32_t max_capacity;
    float log_long_axis_scale;
    float log_other_axis_scale;
    float child_opacity_scale;
    float child_offset;
    uint32_t is_2dgs;
    uint32_t flags;  // bit 0 = mass_conserving opacity
};
IGS_STATIC_ASSERT(sizeof(LongAxisSplitUniforms) == 32, "LongAxisSplitUniforms size");

struct StructureSelectUniforms {
    uint32_t count;
    float split_ratio_grad_threshold;
    float split_ratio_threshold;
    float prune_ratio_threshold;
    float structure_grad_threshold;
    float structure_grad_abs_threshold;
    float dense_extent_threshold;
    float importance_score_threshold;
    float prune_min_opacity;
    float prune_max_scale;
    uint32_t max_scale_gate;
    uint32_t is_2dgs;
};
IGS_STATIC_ASSERT(sizeof(StructureSelectUniforms) == 48, "StructureSelectUniforms size");

struct StructureApplyUniforms {
    uint32_t old_count;
    uint32_t clone_count;
    uint32_t max_capacity;
    float child_opacity_scale;
    float child_scale_power;
    uint32_t is_2dgs;
    float pad1;
    float pad2;
};
IGS_STATIC_ASSERT(sizeof(StructureApplyUniforms) == 32, "StructureApplyUniforms size");

struct MortonUniforms {
    float min_x, min_y, min_z;
    uint32_t count;
    float max_x, max_y, max_z;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(MortonUniforms) == 32, "MortonUniforms size");

// --- Phase 4: Fused Geometry+DC Adam & FP16 Scaled SH-Rest Moments ---

struct FusedAdamGeomUniforms {
    uint32_t count;
    uint32_t step;
    float beta1;
    float beta2;
    float eps;
    float inv_bc1;
    float inv_bc2_sqrt;
    float scale_reg;
    float lr_xyz;
    float lr_scales;
    float lr_rotations;
    float lr_opacities;
    float lr_sh_dc;
    float opacity_reg;
    uint32_t pad1;
    uint32_t pad2;
};
IGS_STATIC_ASSERT(sizeof(FusedAdamGeomUniforms) == 64, "FusedAdamGeomUniforms size");

struct AppearanceUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t view_idx;
    uint32_t pad0;
    float pad1;
    float pad2;
    float pad3;
    float pad4;
};
IGS_STATIC_ASSERT(sizeof(AppearanceUniforms) == 32, "AppearanceUniforms size");

struct AppearanceAdamUniforms {
    uint32_t view_idx;
    uint32_t step;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float inv_bc1;
    float inv_bc2_sqrt;
    float lambda_prior;
    float pad0;
    float pad1;
    float pad2;
};
IGS_STATIC_ASSERT(sizeof(AppearanceAdamUniforms) == 48, "AppearanceAdamUniforms size");

struct SplitBlitUniforms {
    float split_x;
    uint32_t enabled;
    float divider_width_uv;
    float exposure_mult;
    float gamma_inv;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
IGS_STATIC_ASSERT(sizeof(SplitBlitUniforms) == 32, "SplitBlitUniforms size");

// --- Wave 6: Mip-Splatting & Depth Supervision ---

struct MipCameraInfo {
    float viewmatrix[16];
    float cam_pos[4];
    float focal_x;
    float focal_y;
    float tan_fovx;
    float tan_fovy;
};
IGS_STATIC_ASSERT(sizeof(MipCameraInfo) == 96, "MipCameraInfo size");

struct MipFilter3DUniforms {
    uint32_t num_gaussians;
    uint32_t num_cameras;
    float filter_size;
    float pad0;
};
IGS_STATIC_ASSERT(sizeof(MipFilter3DUniforms) == 16, "MipFilter3DUniforms size");

struct DepthLossUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t has_mask;
    uint32_t mode;          // 0=inv, 1=metric, 2=pearson, 3=pearson_disp
    float lambda_depth;
    float min_depth;
    float inv_count;
    float pad0;
    float pad1;
    float pad2;
    float pad3;
    float pad4;
};
IGS_STATIC_ASSERT(sizeof(DepthLossUniforms) == 48, "DepthLossUniforms size");

struct DepthPearsonStats {
    float count;
    float sum_x;
    float sum_y;
    float sum_dx2;
    float sum_dy2;
    float sum_dxdy;
    float loss_val;
    float pad0;
};
IGS_STATIC_ASSERT(sizeof(DepthPearsonStats) == 32, "DepthPearsonStats size");

// --- Wave 7: Metal 4.1 GPU-Driven Indirect Single-CB Pipeline ---

struct DispatchArgs16 {
    uint32_t tg_x;  // Matches MTLDispatchThreadgroupsIndirectArguments (first 12 bytes)
    uint32_t tg_y;
    uint32_t tg_z;
    uint32_t pad0;
};
IGS_STATIC_ASSERT(sizeof(DispatchArgs16) == 16, "DispatchArgs16 size");

struct IndirectPrepUniforms {
    uint32_t num_gaussians;
    uint32_t num_tiles;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t pair_capacity;
    uint32_t tile_bits;
    uint32_t depth_bits;
    uint32_t pad0;
    float compact_box_mult;
    float last_pixel_x;
    float last_pixel_y;
    float pad1;
};
IGS_STATIC_ASSERT(sizeof(IndirectPrepUniforms) == 48, "IndirectPrepUniforms size");

struct IndirectPipelineState {
    uint32_t overflow;
    uint32_t total_pairs;
    uint32_t clamped_pairs;
    uint32_t pad0;

    BinningUniforms bin_u;         // offset 16
    RadixUniforms radix_u[4];      // offset 64
    ScanUniforms scan_l0_u;        // offset 128
    ScanUniforms scan_l1_u;        // offset 144
    ScanUniforms scan_l2_u;        // offset 160

    DispatchArgs16 args_dup;       // offset 176
    DispatchArgs16 args_radix;     // offset 192
    DispatchArgs16 args_scan_l0;   // offset 208
    DispatchArgs16 args_scan_l1;   // offset 224
    DispatchArgs16 args_scan_l2;   // offset 240
    DispatchArgs16 args_scan_add1; // offset 256
    DispatchArgs16 args_scan_add0; // offset 272
    DispatchArgs16 args_ranges;    // offset 288
    DispatchArgs16 args_bwd_prep;  // offset 304
    DispatchArgs16 args_adam_g;    // offset 320
    DispatchArgs16 args_adam_rest; // offset 336
    DispatchArgs16 args_adam_app;  // offset 352
    DispatchArgs16 args_bilagrid;  // offset 368
};
IGS_STATIC_ASSERT(sizeof(IndirectPipelineState) == 384, "IndirectPipelineState size");

// --- Wave 8: MetalFX Temporal, Bilateral Grid, Normals/2DGS & TSDF ---

struct TemporalRenderUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t grid_x;
    uint32_t grid_y;
    float bg_r;
    float bg_g;
    float bg_b;
    float near_z;
    float far_z;
    float focal_x;
    float focal_y;
    float cx;
    float cy;
    float prev_focal_x;
    float prev_focal_y;
    float prev_cx;
    float prev_cy;
    float jitter_x;
    float jitter_y;
    float pad0;
    float cur_c2w[16];   // row-major 4x4 camera-to-world
    float prev_w2c[16];  // row-major 4x4 world-to-prev-camera
};
IGS_STATIC_ASSERT(sizeof(TemporalRenderUniforms) == 208, "TemporalRenderUniforms size");

IGS_CONST uint32_t IGS_BILAGRID_W = 16;
IGS_CONST uint32_t IGS_BILAGRID_H = 16;
IGS_CONST uint32_t IGS_BILAGRID_L = 8;
IGS_CONST uint32_t IGS_BILAGRID_ELEMS = IGS_BILAGRID_W * IGS_BILAGRID_H * IGS_BILAGRID_L * 12u;

struct BilaGridUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t view_idx;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t grid_l;
    float tv_weight;
    float pad0;
};
IGS_STATIC_ASSERT(sizeof(BilaGridUniforms) == 32, "BilaGridUniforms size");

struct NormalLossUniforms {
    uint32_t width;
    uint32_t height;
    float focal_x;
    float focal_y;
    float cx;
    float cy;
    float lambda_normal;
    uint32_t has_mask;
    uint32_t accum_depth;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
IGS_STATIC_ASSERT(sizeof(NormalLossUniforms) == 48, "NormalLossUniforms size");

struct TSDFUniforms {
    float viewmatrix[16];  // W2C^T row-major
    float origin[3];
    float voxel_size;
    uint32_t res_x;
    uint32_t res_y;
    uint32_t res_z;
    uint32_t width;
    uint32_t height;
    float focal_x;
    float focal_y;
    float cx;
    float cy;
    float trunc_dist;
    float max_depth;
    float pad0;
};
IGS_STATIC_ASSERT(sizeof(TSDFUniforms) == 128, "TSDFUniforms size");

struct McmcNoiseUniforms {
    uint32_t count;
    uint32_t seed;
    uint32_t is_2dgs;
    uint32_t pad;
    float noise_lr;
    float lr_xyz;
    float opacity_thresh;
    float sharpness;
};
IGS_STATIC_ASSERT(sizeof(McmcNoiseUniforms) == 32, "McmcNoiseUniforms size");

// --- Wave 10: FP16 Compact Inference Layout & GPU SOG v3 K-Means / Decimation ---

#ifdef __METAL_VERSION__
struct CompactGaussianHalf {
    half scale_x, scale_y, scale_z, opacity_lin;
    half rot_w, rot_x, rot_y, rot_z;
    half dc_r, dc_g, dc_b, pad;
};
#else
struct CompactGaussianHalf {
    uint16_t scale_x, scale_y, scale_z, opacity_lin;
    uint16_t rot_w, rot_x, rot_y, rot_z;
    uint16_t dc_r, dc_g, dc_b, pad;
};
#endif
IGS_STATIC_ASSERT(sizeof(CompactGaussianHalf) == 24, "CompactGaussianHalf size");

struct SogKmeansUniforms {
    uint32_t num_points;
    uint32_t dim;
    uint32_t k_total;
    uint32_t num_buckets;
    uint32_t is_batched;
    uint32_t pad0, pad1, pad2;
};
IGS_STATIC_ASSERT(sizeof(SogKmeansUniforms) == 32, "SogKmeansUniforms size");

struct SogDecimateUniforms {
    uint32_t num_in;
    uint32_t num_out;
    uint32_t has_rest;
    uint32_t is_2dgs;
    uint32_t has_op_lin;
    uint32_t pad0, pad1, pad2;
};
IGS_STATIC_ASSERT(sizeof(SogDecimateUniforms) == 32, "SogDecimateUniforms size");

// --- Wave 11: Multi-View Photo-Projected UV Texture Baking ---

struct MeshDepthUniforms {
    float viewmatrix[16];  // W2C^T row-major
    float focal_x, focal_y, cx, cy;
    float near_z, far_z;
    uint32_t width, height;
};
IGS_STATIC_ASSERT(sizeof(MeshDepthUniforms) == 96, "MeshDepthUniforms size");

struct MeshProjectUniforms {
    float viewmatrix[16];  // W2C^T row-major
    float cam_pos[4];
    float focal_x, focal_y, cx, cy;
    uint32_t width, height, atlas_res, is_u8;
    uint32_t has_mask, pad0;
    float depth_eps, min_cos;
};
IGS_STATIC_ASSERT(sizeof(MeshProjectUniforms) == 128, "MeshProjectUniforms size");

// --- Wave 16: Gossamer-inspired Tile-List Slicing for Straggler Tiles ---

IGS_CONST uint32_t IGS_SLICE_LEN = 512;
IGS_CONST uint32_t IGS_SLICE_CAP_DEFAULT = 12288;

struct TileSlice {
    uint32_t tile_id;
    uint32_t begin;
    uint32_t end;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(TileSlice) == 16, "TileSlice size");

struct SliceBuildUniforms {
    uint32_t num_tiles;
    uint32_t slice_cap;
    uint32_t slice_len;
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(SliceBuildUniforms) == 16, "SliceBuildUniforms size");

struct SliceMeta {
    uint32_t counter;
    uint32_t overflow;
    uint32_t total_slices;
    uint32_t pad;
    DispatchArgs16 args_slices;
};
IGS_STATIC_ASSERT(sizeof(SliceMeta) == 32, "SliceMeta size");

// --- Wave 17: Final-quarter EMA scale/opacity averaging (Gossamer-inspired) ---

struct EmaUniforms {
    uint32_t count;
    uint32_t init_mode;
    float decay;
    float pad;
};
IGS_STATIC_ASSERT(sizeof(EmaUniforms) == 16, "EmaUniforms size");

// --- Wave 25: Metal 4.1 GPU Image Prep & Lens Undistortion ---

struct ImagePrepRGBAUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t flags;  // bit 0 = use_alpha_mask, bit 1 = has_ext_mask, bit 2 = invert_mask, bit 3 = write_mask
    uint32_t pad;
};
IGS_STATIC_ASSERT(sizeof(ImagePrepRGBAUniforms) == 16, "ImagePrepRGBAUniforms size");

struct ImageUndistortUniforms {
    uint32_t width;
    uint32_t height;
    int32_t model_id;
    uint32_t flags;  // bit 0 = has_src_mask, bit 1 = apply_final_mask (depth)
    float fx;
    float fy;
    float cx;
    float cy;
    float out_cx;
    float out_cy;
    float pad0;
    float pad1;
    float d[8];
};
IGS_STATIC_ASSERT(sizeof(ImageUndistortUniforms) == 80, "ImageUndistortUniforms size");

struct ImageDownsampleUniforms {
    uint32_t sw;
    uint32_t sh;
    uint32_t dw;
    uint32_t dh;
    uint32_t flags;  // bit 0 = has_mask, bit 1 = fallback_any (mask dilation / depth any-valid)
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
IGS_STATIC_ASSERT(sizeof(ImageDownsampleUniforms) == 32, "ImageDownsampleUniforms size");
