#include "metal/common/exporters.h"
#include "metal/shaders/shader_types.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace igs_metal {
namespace {

constexpr float kShC0 = 0.28209479177387814f;
constexpr float kSpzColorScale = 0.15f;
constexpr uint32_t kSpzMagic = 0x5053474Eu;  // "NGSP" little-endian
constexpr uint32_t kSpzVersion = 2u;

struct SpzHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_points;
    uint8_t sh_degree;
    uint8_t fractional_bits;
    uint8_t flags;
    uint8_t reserved;
};
static_assert(sizeof(SpzHeader) == 16, "SpzHeader must be 16 bytes");

inline float sigmoidf_safe(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float inv_sigmoidf_safe(float p) {
    const float c = std::clamp(p, 1.0f / 510.0f, 1.0f - 1.0f / 510.0f);
    return std::log(c / (1.0f - c));
}

inline uint8_t to_u8(float v) {
    return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
}

inline uint8_t quantize_sh_spz(float x, int bucket_size) {
    const int q = static_cast<int>(std::lround(x * 128.0f + 128.0f));
    const int rounded = ((q + bucket_size / 2) / bucket_size) * bucket_size;
    return static_cast<uint8_t>(std::clamp(rounded, 0, 255));
}

inline int sh_dim_for_degree(uint32_t deg) {
    switch (deg) {
        case 0: return 0;
        case 1: return 3;
        case 2: return 8;
        default: return 15;
    }
}

void ensure_parent_dir(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

void gz_write_all(gzFile gz, const void* ptr, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    size_t remaining = bytes;
    while (remaining > 0) {
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(remaining, 1u << 28));
        const int written = gzwrite(gz, p, chunk);
        if (written <= 0) {
            throw std::runtime_error("gzwrite failed while writing SPZ file");
        }
        p += written;
        remaining -= static_cast<size_t>(written);
    }
}

void gz_read_all(gzFile gz, void* ptr, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(ptr);
    size_t remaining = bytes;
    while (remaining > 0) {
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(remaining, 1u << 28));
        const int got = gzread(gz, p, chunk);
        if (got <= 0) {
            throw std::runtime_error("gzread failed or truncated SPZ file");
        }
        p += got;
        remaining -= static_cast<size_t>(got);
    }
}

}  // namespace

void export_splat(const std::string& path, const ExportGaussianData& data) {
    const uint32_t P = data.count;
    ensure_parent_dir(path);

    // Importance sort (descending opacity * volume) matching antimatter15 / web viewers.
    std::vector<uint32_t> order(P);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<float> importance(P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        const float op = sigmoidf_safe(data.opacities[i]);
        const float log_vol = data.scales_raw[3u * i + 0u]
                            + data.scales_raw[3u * i + 1u]
                            + data.scales_raw[3u * i + 2u];
        importance[i] = op * std::exp(std::min(log_vol, 20.0f));
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return importance[a] > importance[b];
    });

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .splat for writing: " + path);

    struct SplatRecord {
        float pos[3];
        float scale[3];
        uint8_t rgba[4];
        uint8_t rot[4];
    };
    static_assert(sizeof(SplatRecord) == 32, "SplatRecord must be 32 bytes");

    std::vector<SplatRecord> buf(P);
    for (uint32_t k = 0; k < P; ++k) {
        const uint32_t i = order[k];
        auto& r = buf[k];
        r.pos[0] = data.means3D[3u * i + 0u];
        r.pos[1] = data.means3D[3u * i + 1u];
        r.pos[2] = data.means3D[3u * i + 2u];
        r.scale[0] = std::exp(data.scales_raw[3u * i + 0u]);
        r.scale[1] = std::exp(data.scales_raw[3u * i + 1u]);
        r.scale[2] = std::exp(data.scales_raw[3u * i + 2u]);
        r.rgba[0] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 0u]) * 255.0f);
        r.rgba[1] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 1u]) * 255.0f);
        r.rgba[2] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 2u]) * 255.0f);
        r.rgba[3] = to_u8(sigmoidf_safe(data.opacities[i]) * 255.0f);

        const float w = data.rotations[4u * i + 0u];
        const float x = data.rotations[4u * i + 1u];
        const float y = data.rotations[4u * i + 2u];
        const float z = data.rotations[4u * i + 3u];
        const float norm = std::sqrt(w * w + x * x + y * y + z * z);
        const float inv = norm > 0.0f ? 1.0f / norm : 1.0f;
        r.rot[0] = to_u8(w * inv * 128.0f + 128.0f);
        r.rot[1] = to_u8(x * inv * 128.0f + 128.0f);
        r.rot[2] = to_u8(y * inv * 128.0f + 128.0f);
        r.rot[3] = to_u8(z * inv * 128.0f + 128.0f);
    }
    if (P > 0u) {
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(SplatRecord)));
    }
    if (!f) throw std::runtime_error("Failed while writing .splat: " + path);
}

void export_spz(const std::string& path, const ExportGaussianData& data, uint8_t fractional_bits) {
    const uint32_t P = data.count;
    const uint32_t deg = std::min(data.sh_degree, 3u);
    const uint32_t effective_deg = (data.sh_rest_f != nullptr) ? deg : 0u;
    const int sh_dim = sh_dim_for_degree(effective_deg);
    ensure_parent_dir(path);

    SpzHeader hdr{};
    hdr.magic = kSpzMagic;
    hdr.version = kSpzVersion;
    hdr.num_points = P;
    hdr.sh_degree = static_cast<uint8_t>(effective_deg);
    hdr.fractional_bits = fractional_bits;
    hdr.flags = 0u;
    hdr.reserved = 0u;

    const float pos_scale = static_cast<float>(1u << fractional_bits);
    std::vector<uint8_t> positions(size_t(P) * 9u);
    std::vector<uint8_t> alphas(P);
    std::vector<uint8_t> colors(size_t(P) * 3u);
    std::vector<uint8_t> scales(size_t(P) * 3u);
    std::vector<uint8_t> rotations(size_t(P) * 3u);
    std::vector<uint8_t> sh(size_t(P) * size_t(sh_dim) * 3u);

    for (uint32_t i = 0; i < P; ++i) {
        for (int c = 0; c < 3; ++c) {
            const int32_t q = std::clamp(
                static_cast<int32_t>(std::lround(data.means3D[3u * i + c] * pos_scale)),
                -8388608, 8388607);
            const size_t base = size_t(i) * 9u + size_t(c) * 3u;
            positions[base + 0u] = static_cast<uint8_t>(q & 0xFF);
            positions[base + 1u] = static_cast<uint8_t>((q >> 8) & 0xFF);
            positions[base + 2u] = static_cast<uint8_t>((q >> 16) & 0xFF);
        }

        alphas[i] = to_u8(sigmoidf_safe(data.opacities[i]) * 255.0f);

        for (int c = 0; c < 3; ++c) {
            colors[3u * i + c] = to_u8((data.sh_dc[3u * i + c] * kSpzColorScale + 0.5f) * 255.0f);
            scales[3u * i + c] = to_u8((data.scales_raw[3u * i + c] + 10.0f) * 16.0f);
        }

        float w = data.rotations[4u * i + 0u];
        float x = data.rotations[4u * i + 1u];
        float y = data.rotations[4u * i + 2u];
        float z = data.rotations[4u * i + 3u];
        const float norm = std::sqrt(w * w + x * x + y * y + z * z);
        if (norm > 0.0f) {
            const float inv = (w < 0.0f ? -1.0f : 1.0f) / norm;
            x *= inv; y *= inv; z *= inv;
        } else {
            x = y = z = 0.0f;
        }
        rotations[3u * i + 0u] = to_u8(x * 127.5f + 127.5f);
        rotations[3u * i + 1u] = to_u8(y * 127.5f + 127.5f);
        rotations[3u * i + 2u] = to_u8(z * 127.5f + 127.5f);

        if (sh_dim > 0) {
            // InstantGS sh_rest_f is [P, 3, 15]; SPZ stores [P, sh_dim, 3].
            const float* src = data.sh_rest_f + size_t(i) * IGS_SH_REST_VALUES;
            uint8_t* dst = sh.data() + size_t(i) * size_t(sh_dim) * 3u;
            for (int k = 0; k < sh_dim; ++k) {
                const int bucket = (k < 3) ? 8 : 16;  // SPZ v2: 5-bit deg1, 4-bit deg2-3
                dst[3 * k + 0] = quantize_sh_spz(src[0 * IGS_SH_REST_COEFFS + k], bucket);
                dst[3 * k + 1] = quantize_sh_spz(src[1 * IGS_SH_REST_COEFFS + k], bucket);
                dst[3 * k + 2] = quantize_sh_spz(src[2 * IGS_SH_REST_COEFFS + k], bucket);
            }
        }
    }

    gzFile gz = gzopen(path.c_str(), "wb6");
    if (!gz) throw std::runtime_error("Failed to open .spz for writing: " + path);
    try {
        gz_write_all(gz, &hdr, sizeof(hdr));
        if (P > 0u) {
            gz_write_all(gz, positions.data(), positions.size());
            gz_write_all(gz, alphas.data(), alphas.size());
            gz_write_all(gz, colors.data(), colors.size());
            gz_write_all(gz, scales.data(), scales.size());
            gz_write_all(gz, rotations.data(), rotations.size());
            if (!sh.empty()) gz_write_all(gz, sh.data(), sh.size());
        }
    } catch (...) {
        gzclose(gz);
        throw;
    }
    if (gzclose(gz) != Z_OK) {
        throw std::runtime_error("Failed closing .spz file: " + path);
    }
}

void load_spz(const std::string& path, OwnedGaussianData& out) {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Failed to open .spz for reading: " + path);
    SpzHeader hdr{};
    std::vector<uint8_t> positions, alphas, colors, scales, rotations, sh;
    try {
        gz_read_all(gz, &hdr, sizeof(hdr));
        if (hdr.magic != kSpzMagic || hdr.version != kSpzVersion) {
            throw std::runtime_error("Unsupported SPZ header/version in: " + path);
        }
        const uint32_t P = hdr.num_points;
        const int sh_dim = sh_dim_for_degree(hdr.sh_degree);
        positions.resize(size_t(P) * 9u);
        alphas.resize(P);
        colors.resize(size_t(P) * 3u);
        scales.resize(size_t(P) * 3u);
        rotations.resize(size_t(P) * 3u);
        sh.resize(size_t(P) * size_t(sh_dim) * 3u);
        if (P > 0u) {
            gz_read_all(gz, positions.data(), positions.size());
            gz_read_all(gz, alphas.data(), alphas.size());
            gz_read_all(gz, colors.data(), colors.size());
            gz_read_all(gz, scales.data(), scales.size());
            gz_read_all(gz, rotations.data(), rotations.size());
            if (!sh.empty()) gz_read_all(gz, sh.data(), sh.size());
        }
    } catch (...) {
        gzclose(gz);
        throw;
    }
    gzclose(gz);

    const uint32_t P = hdr.num_points;
    const int sh_dim = sh_dim_for_degree(hdr.sh_degree);
    const float inv_pos_scale = 1.0f / static_cast<float>(1u << hdr.fractional_bits);

    out.count = P;
    out.sh_degree = hdr.sh_degree;
    out.means3D.resize(size_t(P) * 3u);
    out.scales_raw.resize(size_t(P) * 3u);
    out.rotations.resize(size_t(P) * 4u);
    out.opacities.resize(P);
    out.sh_dc.resize(size_t(P) * 3u);
    out.sh_rest_f.assign(size_t(P) * IGS_SH_REST_VALUES, 0.0f);

    for (uint32_t i = 0; i < P; ++i) {
        for (int c = 0; c < 3; ++c) {
            const size_t base = size_t(i) * 9u + size_t(c) * 3u;
            int32_t q = int32_t(positions[base + 0u])
                      | (int32_t(positions[base + 1u]) << 8)
                      | (int32_t(positions[base + 2u]) << 16);
            if (q & 0x800000) q |= ~0xFFFFFF;
            out.means3D[3u * i + c] = float(q) * inv_pos_scale;
            out.sh_dc[3u * i + c] = (float(colors[3u * i + c]) / 255.0f - 0.5f) / kSpzColorScale;
            out.scales_raw[3u * i + c] = float(scales[3u * i + c]) / 16.0f - 10.0f;
        }
        out.opacities[i] = inv_sigmoidf_safe(float(alphas[i]) / 255.0f);

        const float rx = float(rotations[3u * i + 0u]) / 127.5f - 1.0f;
        const float ry = float(rotations[3u * i + 1u]) / 127.5f - 1.0f;
        const float rz = float(rotations[3u * i + 2u]) / 127.5f - 1.0f;
        const float rw = std::sqrt(std::max(0.0f, 1.0f - (rx * rx + ry * ry + rz * rz)));
        out.rotations[4u * i + 0u] = rw;
        out.rotations[4u * i + 1u] = rx;
        out.rotations[4u * i + 2u] = ry;
        out.rotations[4u * i + 3u] = rz;

        if (sh_dim > 0) {
            const uint8_t* src = sh.data() + size_t(i) * size_t(sh_dim) * 3u;
            float* dst = out.sh_rest_f.data() + size_t(i) * IGS_SH_REST_VALUES;
            for (int k = 0; k < sh_dim; ++k) {
                dst[0 * IGS_SH_REST_COEFFS + k] = (float(src[3 * k + 0]) - 128.0f) / 128.0f;
                dst[1 * IGS_SH_REST_COEFFS + k] = (float(src[3 * k + 1]) - 128.0f) / 128.0f;
                dst[2 * IGS_SH_REST_COEFFS + k] = (float(src[3 * k + 2]) - 128.0f) / 128.0f;
            }
        }
    }
}

void load_splat(const std::string& path, OwnedGaussianData& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open .splat for reading: " + path);
    const std::streamsize bytes = f.tellg();
    if (bytes < 0 || (bytes % 32) != 0) {
        throw std::runtime_error("Invalid .splat file size (must be multiple of 32 bytes): " + path);
    }
    f.seekg(0, std::ios::beg);

    struct SplatRecord {
        float pos[3];
        float scale[3];
        uint8_t rgba[4];
        uint8_t rot[4];
    };
    static_assert(sizeof(SplatRecord) == 32, "SplatRecord must be 32 bytes");

    const uint32_t P = static_cast<uint32_t>(bytes / 32);
    std::vector<SplatRecord> buf(P);
    if (P > 0u) {
        f.read(reinterpret_cast<char*>(buf.data()), bytes);
        if (!f) throw std::runtime_error("Failed reading .splat file: " + path);
    }

    out.count = P;
    out.sh_degree = 0u;
    out.means3D.resize(size_t(P) * 3u);
    out.scales_raw.resize(size_t(P) * 3u);
    out.rotations.resize(size_t(P) * 4u);
    out.opacities.resize(P);
    out.sh_dc.resize(size_t(P) * 3u);
    out.sh_rest_f.clear();

    for (uint32_t i = 0; i < P; ++i) {
        const auto& r = buf[i];
        for (int c = 0; c < 3; ++c) {
            out.means3D[3u * i + c] = r.pos[c];
            out.scales_raw[3u * i + c] = std::log(std::max(r.scale[c], 1.0e-7f));
            out.sh_dc[3u * i + c] = (static_cast<float>(r.rgba[c]) / 255.0f - 0.5f) / kShC0;
        }
        out.opacities[i] = inv_sigmoidf_safe(static_cast<float>(r.rgba[3]) / 255.0f);

        float qw = (static_cast<float>(r.rot[0]) - 128.0f) / 128.0f;
        float qx = (static_cast<float>(r.rot[1]) - 128.0f) / 128.0f;
        float qy = (static_cast<float>(r.rot[2]) - 128.0f) / 128.0f;
        float qz = (static_cast<float>(r.rot[3]) - 128.0f) / 128.0f;
        const float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm > 0.0f) {
            const float inv = 1.0f / norm;
            qw *= inv; qx *= inv; qy *= inv; qz *= inv;
        } else {
            qw = 1.0f; qx = qy = qz = 0.0f;
        }
        out.rotations[4u * i + 0u] = qw;
        out.rotations[4u * i + 1u] = qx;
        out.rotations[4u * i + 2u] = qy;
        out.rotations[4u * i + 3u] = qz;
    }
}

}  // namespace igs_metal
