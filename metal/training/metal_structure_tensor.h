#pragma once

#include <cstdint>

#include "metal/runtime/metal_context.h"

namespace igs_metal {

// Computes the 4-scale band-weighted structure-tensor inverse-wavelength frequency map
// sqrt(lambda_max) [height * width] float32 from an RGB CHW [0,1] image.
void compute_structure_tensor_map(
    MetalContext& ctx,
    const MetalBuffer& img_chw,
    uint32_t width, uint32_t height,
    MetalBuffer& out_st_map);

}  // namespace igs_metal
