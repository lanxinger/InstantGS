#pragma once

#include <cstdint>
#include <vector>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

// Computes exact mean squared distance to the 3 nearest neighbors for each 3D point on GPU.
// Uses 30-bit Hilbert sorting + 2-level AABB pruning (matches instantgs/training/knn.cu).
void compute_knn3_mean_dist2(
    MetalContext& ctx,
    MetalRasterizer& rast,
    const float* xyz,
    uint32_t count,
    std::vector<float>& out_dist2);

}  // namespace igs_metal
