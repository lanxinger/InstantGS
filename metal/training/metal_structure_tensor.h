#pragma once

#include <cstdint>

#include "metal/runtime/metal_context.h"

namespace igs_metal {

// Computes the 4-scale band-weighted structure-tensor inverse-wavelength frequency map
// sqrt(lambda_max) [height * width] float32 from an RGB CHW [0,1] image.
// When mask_u8 (uint8_t [height * width], 0=ignore) is provided, masked RGB is completely excluded.
void compute_structure_tensor_map(
    MetalContext& ctx,
    const MetalBuffer& img_chw,
    uint32_t width, uint32_t height,
    MetalBuffer& out_st_map,
    const MetalBuffer* mask_u8 = nullptr);

}  // namespace igs_metal
