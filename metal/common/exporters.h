#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace igs_metal {

struct ExportGaussianData {
    uint32_t count = 0;
    uint32_t sh_degree = 3;
    const float* means3D = nullptr;     // [P * 3]
    const float* scales_raw = nullptr;  // [P * 3] log-scale
    const float* rotations = nullptr;   // [P * 4] (w, x, y, z)
    const float* opacities = nullptr;   // [P]     logit opacity
    const float* sh_dc = nullptr;       // [P * 3]
    const float* sh_rest_f = nullptr;   // [P * 3 * 15] channel-major (nullable)
};

struct OwnedGaussianData {
    uint32_t count = 0;
    uint32_t sh_degree = 0;
    std::vector<float> means3D;     // [P * 3]
    std::vector<float> scales_raw;  // [P * 3]
    std::vector<float> rotations;   // [P * 4] (w, x, y, z)
    std::vector<float> opacities;   // [P]
    std::vector<float> sh_dc;       // [P * 3]
    std::vector<float> sh_rest_f;   // [P * 3 * 15]
};

// Exports antimatter15 / web-viewer compatible .splat (32 bytes/Gaussian, importance-sorted).
void export_splat(const std::string& path, const ExportGaussianData& data);

// Exports Niantic Scaniverse SPZ v2 gzip-compressed Gaussian Splat format.
void export_spz(const std::string& path, const ExportGaussianData& data, uint8_t fractional_bits = 12);

// Loads an SPZ v2 file back into InstantGS host float arrays (for round-trip verification & viewing).
void load_spz(const std::string& path, OwnedGaussianData& out);

// Loads an antimatter15 / web-viewer .splat file (32 bytes/Gaussian) into InstantGS host float arrays.
void load_splat(const std::string& path, OwnedGaussianData& out);

}  // namespace igs_metal
