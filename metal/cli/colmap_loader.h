#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

struct ColmapView {
    int id = 0;
    std::string name;
    std::string stem;                   // filename without extension (cameras.json img_name)
    std::string image_path;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t width_half = 0;
    uint32_t height_half = 0;
    uint32_t width_quarter = 0;
    uint32_t height_quarter = 0;
    std::array<double, 3> position{};   // camera center (world)
    std::array<double, 9> rotation{};   // camera-to-world rotation, row-major
    double fx = 0.0;
    double fy = 0.0;
    CameraParams camera{};
    MetalBuffer image_chw;              // uint8_t [3, height, width] in [0, 255]
    MetalBuffer image_chw_half;         // optional 1/2-res mip for progressive training
    MetalBuffer image_chw_quarter;      // optional 1/4-res mip for progressive training
};

struct ColmapScene {
    std::vector<ColmapView> train_views;
    std::vector<ColmapView> test_views;
    std::vector<float> points_xyz;      // [N * 3]
    std::vector<float> points_rgb;      // [N * 3] in [0, 1]
    double cameras_extent = 1.0;
};

// Loads a binary or text COLMAP scene (sparse/0/{cameras,images,points3D}.{bin,txt} or sparse/...)
// supporting SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, and OPENCV camera models,
// pre-downscaled images_<r> folders, case-insensitive extension lookup, and mip generation.
ColmapScene load_colmap_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const std::string& images_dir,
    int resolution_arg,
    bool eval_split);

// Writes InstantGS-compatible config.json, cameras.json, and optional input.ply.
void save_instantgs_metadata(
    const std::string& model_dir,
    const ColmapScene& scene,
    float compact_box_mult,
    bool white_background,
    bool eval_split);

}  // namespace igs_metal
