#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

struct TriangleMesh {
    std::vector<std::array<float, 3>> positions;
    std::vector<std::array<float, 3>> normals;
    std::vector<std::array<float, 3>> colors;    // per-vertex sRGB in [0, 1]
    std::vector<std::array<float, 2>> uvs;       // optional per-vertex UV (v=0 bottom, v=1 top)
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<uint8_t> texture_encoded;        // optional JPEG/PNG atlas bytes
    std::string texture_mime;                    // e.g. "image/jpeg"
};

struct PhotoBakeView {
    CameraParams cam{};
    uint32_t width = 0;
    uint32_t height = 0;
    const uint8_t* rgb_chw_u8 = nullptr;   // optional [3, H, W] uint8
    const float* rgb_chw_f32 = nullptr;    // optional [3, H, W] float32 in [0, 1]
    const uint8_t* mask_u8 = nullptr;      // optional [H, W] uint8 (>127 = valid)
};

struct TSDFExtractConfig {
    uint32_t resolution = 256;    // max axis voxel count
    uint32_t max_views = 64;      // evenly sampled views
    float trunc_mult = 4.0f;      // truncation = trunc_mult * voxel_size
    float min_weight = 1.0f;      // minimum voxel observation weight
    float scale_modifier = 1.0f;
    uint32_t target_faces = 0;    // 0 = keep full extracted mesh (otherwise QEM decimate)
    bool bake_texture = false;    // bake UV atlas texture from TSDF volume / vertex colors
    uint32_t atlas_res = 2048;    // square UV atlas resolution in pixels
    std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    bool photo_project = true;    // Wave 11: visibility-tested multi-view photo projection onto UV atlas
    uint32_t photo_views = 32;    // max views projected into UV atlas
};

// Runs GPU TSDF integration across evenly-sampled views + Marching Cubes extraction.
TriangleMesh extract_tsdf_mesh(
    MetalContext& ctx,
    MetalRasterizer& rast,
    const std::vector<CameraParams>& cams,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    const TSDFExtractConfig& cfg = {},
    const std::vector<PhotoBakeView>* photo_views = nullptr);

// Pure-CPU Marching Cubes over a dense TSDF volume (exposed for unit tests).
TriangleMesh marching_cubes_tsdf(
    const float* tsdf,
    const float* weight,
    const float* rgb,
    uint32_t res_x, uint32_t res_y, uint32_t res_z,
    const std::array<float, 3>& origin,
    float voxel_size,
    float min_weight = 1.0f);

// Garland-Heckbert QEM mesh decimation preserving shape and open boundaries.
void decimate_mesh_qem(TriangleMesh& mesh, uint32_t target_faces);

// Unwelded right-triangle grid UV atlas packing, optional TSDF trilinear color bake,
// 2-pass gutter dilation, and ImageIO JPEG encoding.
void bake_mesh_uv_atlas(
    TriangleMesh& mesh,
    uint32_t atlas_res = 2048,
    const float* tsdf_rgb = nullptr,
    const float* tsdf_weight = nullptr,
    uint32_t res_x = 0, uint32_t res_y = 0, uint32_t res_z = 0,
    const std::array<float, 3>& origin = {0.0f, 0.0f, 0.0f},
    float voxel_size = 1.0f);

// Wave 11: Visibility-tested multi-view photo-projected UV texture atlas baking on Metal.
void bake_mesh_uv_atlas_multiview(
    MetalContext& ctx,
    TriangleMesh& mesh,
    const std::vector<PhotoBakeView>& views,
    uint32_t atlas_res = 2048,
    const float* tsdf_rgb = nullptr,
    const float* tsdf_weight = nullptr,
    uint32_t res_x = 0, uint32_t res_y = 0, uint32_t res_z = 0,
    const std::array<float, 3>& origin = {0.0f, 0.0f, 0.0f},
    float voxel_size = 1.0f);

// Format exporters sharing TriangleMesh.
void export_mesh_obj(const std::string& path, const TriangleMesh& mesh);
void export_mesh_glb(const std::string& path, const TriangleMesh& mesh);
void export_mesh_usdz(const std::string& path, const TriangleMesh& mesh);
// Dispatches by lowercase file extension (.obj, .glb, .usdz).
void export_mesh_auto(const std::string& path, const TriangleMesh& mesh);

}  // namespace igs_metal
