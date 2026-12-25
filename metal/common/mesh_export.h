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
    std::vector<std::array<uint32_t, 3>> faces;
};

struct TSDFExtractConfig {
    uint32_t resolution = 256;    // max axis voxel count
    uint32_t max_views = 64;      // evenly sampled views
    float trunc_mult = 4.0f;      // truncation = trunc_mult * voxel_size
    float min_weight = 1.0f;      // minimum voxel observation weight
    float scale_modifier = 1.0f;
    std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
};

// Runs GPU TSDF integration across evenly-sampled views + Marching Cubes extraction.
TriangleMesh extract_tsdf_mesh(
    MetalContext& ctx,
    MetalRasterizer& rast,
    const std::vector<CameraParams>& cams,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    const TSDFExtractConfig& cfg = {});

// Pure-CPU Marching Cubes over a dense TSDF volume (exposed for unit tests).
TriangleMesh marching_cubes_tsdf(
    const float* tsdf,
    const float* weight,
    const float* rgb,
    uint32_t res_x, uint32_t res_y, uint32_t res_z,
    const std::array<float, 3>& origin,
    float voxel_size,
    float min_weight = 1.0f);

// Format exporters sharing TriangleMesh.
void export_mesh_obj(const std::string& path, const TriangleMesh& mesh);
void export_mesh_glb(const std::string& path, const TriangleMesh& mesh);
void export_mesh_usdz(const std::string& path, const TriangleMesh& mesh);
// Dispatches by lowercase file extension (.obj, .glb, .usdz).
void export_mesh_auto(const std::string& path, const TriangleMesh& mesh);

}  // namespace igs_metal
