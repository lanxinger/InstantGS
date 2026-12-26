#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

struct ColmapView {
    int id = 0;
    std::string name;
    std::string stem;                   // filename without extension (cameras.json img_name)
    std::string image_path;
    std::string mask_path;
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
    MetalBuffer mask_chw;               // optional uint8_t [height, width] (0=ignore, 255=valid)
    MetalBuffer mask_chw_half;
    MetalBuffer mask_chw_quarter;
    MetalBuffer depth_f32;              // optional float32 [height, width] in meters (0=invalid)
    MetalBuffer depth_f32_half;
    MetalBuffer depth_f32_quarter;
    uint32_t valid_pixels = 0;
    uint32_t valid_pixels_half = 0;
    uint32_t valid_pixels_quarter = 0;
    bool has_mask = false;
    bool has_depth = false;
    bool depth_is_metric = false;
    std::string depth_path;
    std::string depth_conf_path;        // optional Plinth ARQuickScan UInt8 confidence map (.bin)
    float depth_scale = 0.0f;           // explicit override (0 = auto)
    float json_depth_unit_scale = 0.0f; // Nerfstudio depth_unit_scale_factor (e.g. 0.001)
    float json_depth_scale = 0.0f;      // divisor convention (e.g. 1000.0)
    bool has_gravity = false;
    std::array<double, 3> gravity_cam{0.0, 1.0, 0.0};  // unit gravity vector in OpenCV camera frame
    float exif_exposure_gain = 1.0f;    // Wave 23: linear exposure multiplier normalized to dataset median EV100
    bool has_color_match_lut = false;
    std::array<std::array<uint8_t, 256>, 3> color_match_lut{};

    // Decode & undistortion metadata (allows on-demand re-decoding in low-VRAM mode).
    int dist_model_id = 1;              // 0=SIMPLE_PINHOLE, 1=PINHOLE, 2=SIMPLE_RADIAL, 3=RADIAL, 4=OPENCV, 5=OPENCV_FISHEYE, 6=FULL_OPENCV, 8=SIMPLE_RADIAL_FISHEYE, 9=RADIAL_FISHEYE
    bool needs_undistort = false;
    bool use_alpha_mask = false;
    bool invert_mask = false;
    bool keep_native_size = false;
    bool gpu_image_prep = true;
    uint32_t raw_width = 0;
    uint32_t raw_height = 0;
    uint32_t raw_depth_w = 0;           // explicit depth dims for headerless LZFSE .depth (Record3D)
    uint32_t raw_depth_h = 0;
    double raw_fx = 0.0;
    double raw_fy = 0.0;
    double raw_cx = 0.0;
    double raw_cy = 0.0;
    std::array<double, 8> dist_params{};  // k1, k2, p1/k3, p2/k4, k3, k4, k5, k6
};

struct SceneLoadOptions {
    std::string images_dir = "images";
    std::string masks_dir;              // "" = auto-detect source_path/masks or mask_path; "none" = disable
    std::string depths_dir;             // "" = auto-detect transforms depth_file_path or source_path/depths; "none" = disable
    float depth_scale = 0.0f;           // 0 = auto (uint16: mm->m or JSON scale; float: meters)
    int resolution = -1;
    bool eval_split = false;
    bool undistort = true;
    bool native_principal_point = false;  // Keep off-center (cx, cy) natively in projection instead of remapping pinhole images
    bool alpha_masks = false;
    bool invert_masks = false;
    bool exif_exposure = false;         // Wave 23: normalize exposure drift using EXIF EV100 tags
    bool gpu_image_prep = true;         // Wave 25: Metal 4.1 GPU RGBA->CHW, undistortion & 2x mip gen
    size_t image_cache_mb = 0;          // 0 = keep full-res in RAM; >0 = release full-res after mips and stream via ViewImageCache
};

struct ColmapScene {
    std::vector<ColmapView> train_views;
    std::vector<ColmapView> test_views;
    std::vector<float> points_xyz;      // [N * 3]
    std::vector<float> points_rgb;      // [N * 3] in [0, 1]
    double cameras_extent = 1.0;
    std::string dataset_type = "COLMAP";
    size_t masked_view_count = 0;
    size_t depth_view_count = 0;
    size_t undistorted_view_count = 0;
    size_t gravity_view_count = 0;
    std::array<double, 3> world_gravity{0.0, 1.0, 0.0};  // unit gravity vector in scene world frame
    bool has_metric_depth = false;
};

// Re-decodes (and undistorts/masks) a view's full-resolution image, optional mask, and optional depth.
void decode_view_full_res(
    MetalContext& ctx,
    const ColmapView& v,
    MetalBuffer& out_img,
    MetalBuffer& out_mask,
    uint32_t& out_valid_pixels,
    bool* out_has_mask = nullptr,
    MetalBuffer* out_depth = nullptr,
    bool* out_has_depth = nullptr);

// Bounded LRU cache for full-resolution training/test images when image_cache_mb > 0.
// Callers building multi-view batches should retain the returned Handle until the batch finishes.
class ViewImageCache {
private:
    struct Entry {
        MetalBuffer img;
        MetalBuffer mask;
        MetalBuffer depth;
        uint32_t valid_pixels = 0;
        bool has_mask = false;
        bool has_depth = false;
        size_t bytes = 0;
    };

public:
    struct Handle {
        const MetalBuffer* img = nullptr;
        const MetalBuffer* mask = nullptr;
        const MetalBuffer* depth = nullptr;
        uint32_t valid_pixels = 0;
        std::shared_ptr<const Entry> pin;  // keeps evicted cache entries alive for the batch
    };

    explicit ViewImageCache(size_t max_bytes = 384ull * 1024ull * 1024ull)
        : max_bytes_(max_bytes) {}

    void set_max_bytes(size_t max_bytes) {
        max_bytes_ = max_bytes;
        evict_if_needed();
    }

    size_t max_bytes() const { return max_bytes_; }
    size_t used_bytes() const { return used_bytes_; }
    size_t entry_count() const { return lru_.size(); }

    void clear() {
        map_.clear();
        lru_.clear();
        used_bytes_ = 0;
    }

    Handle acquire_full_res(MetalContext& ctx, const ColmapView& v);

    void get_full_res(
        MetalContext& ctx,
        const ColmapView& v,
        const MetalBuffer*& out_img,
        const MetalBuffer*& out_mask,
        uint32_t& out_valid_pixels);

private:
    void evict_if_needed();

    size_t max_bytes_ = 384ull * 1024ull * 1024ull;
    size_t used_bytes_ = 0;
    std::list<std::pair<const ColmapView*, std::shared_ptr<Entry>>> lru_;
    std::unordered_map<const ColmapView*, std::list<std::pair<const ColmapView*, std::shared_ptr<Entry>>>::iterator> map_;
};

// Shared COLMAP sparse layout resolver (prefers sparse/0, falls back to sparse/).
bool resolve_colmap_sparse_dir(const std::string& root_dir, std::string& out_sparse_dir, bool& out_is_binary);

// Unified loader: auto-detects COLMAP (binary/text) or Nerfstudio/Instant-NGP transforms.json,
// with optional lens undistortion, binary/alpha mask loading, progressive mips, and low-VRAM mode.
ColmapScene load_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const SceneLoadOptions& opts = {});

// Backward-compatible COLMAP/scene wrapper.
ColmapScene load_colmap_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const std::string& images_dir,
    int resolution_arg,
    bool eval_split);

// Wave 23: EXIF EV100 exposure normalization across training views (and optional plinth_meta.json fallback).
struct ExifExposureResult {
    bool applied = false;
    size_t views_with_ev = 0;
    double ref_ev100 = 0.0;
    float min_gain = 1.0f;
    float max_gain = 1.0f;
};
ExifExposureResult apply_exif_exposure_normalization(ColmapScene& scene);

// Writes InstantGS-compatible config.json, cameras.json, and optional input.ply.
void save_instantgs_metadata(
    const std::string& model_dir,
    const ColmapScene& scene,
    float compact_box_mult,
    bool white_background,
    bool eval_split);

}  // namespace igs_metal
