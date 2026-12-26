#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace igs_metal {

struct SfmRefineOptions {
    bool refine_principal_point = true;
    bool per_image_principal_point = false;
    bool pose_retry = true;
    uint32_t max_ba_iters = 15;
    double outlier_reproj_px = 2.5;
    double inlier_thresh_px = 4.0;
    double huber_delta_px = 2.0;
    double max_pp_shift_frac = 0.12;
    const std::atomic<bool>* cancel_flag = nullptr;
    std::function<bool()> should_cancel;
};

struct SfmRefineResult {
    bool ok = false;
    bool modified = false;
    size_t num_cameras = 0;
    size_t num_images = 0;
    size_t num_points = 0;
    size_t retried_cameras = 0;
    size_t recovered_cameras = 0;
    size_t pruned_observations = 0;
    size_t retriangulated_points = 0;
    double mean_reproj_before = 0.0;
    double mean_reproj_after = 0.0;
    double max_pp_shift_px = 0.0;
    std::string message;
};

SfmRefineResult refine_colmap_sparse_model(
    const std::string& sparse_dir,
    const SfmRefineOptions& opts = {});

}  // namespace igs_metal
