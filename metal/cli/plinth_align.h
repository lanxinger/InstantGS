#pragma once

#include <cstddef>
#include <string>

namespace igs_metal {

struct PlinthAlignResult {
    bool ok = false;
    bool has_depths = false;
    std::string depth_mode;  // "metric", "pearson", "pearson_disp", or ""
    bool has_gravity = false;
    bool metric_aligned = false;
    double scale = 1.0;
    size_t aligned_views = 0;
    std::string message;
};

// Native C++ / Objective-C++ equivalent of capture_to_splat.py's align_colmap_with_plinth_meta():
// 1. Levels sparse/0 cameras, points3D.{bin,txt}, and points3D.ply so robust mean gravity -> (0, +1, 0).
// 2. Aligns metric scale against Plinth LiDAR .npy depth maps (track-observed POINT3D_ID with z-buffer fallback).
// 3. Writes work_dir/gravity.json for optional --opt_poses SO(3) gravity regularization.
PlinthAlignResult align_colmap_with_plinth_meta(
    const std::string& work_dir,
    const std::string& plinth_meta_path);

}  // namespace igs_metal
