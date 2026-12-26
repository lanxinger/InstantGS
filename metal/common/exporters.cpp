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
#include <sstream>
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

namespace {

uint32_t parse_iteration_from_path(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    const std::string prefix = "iteration_";
    if (name.rfind(prefix, 0) == 0 && name.size() > prefix.size()) {
        try {
            size_t consumed = 0;
            const unsigned long val = std::stoul(name.substr(prefix.size()), &consumed);
            if (consumed == name.size() - prefix.size()) return static_cast<uint32_t>(val);
        } catch (...) {}
    }
    return 0u;
}

size_t ply_type_bytes(const std::string& t) {
    if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" || t == "uint32") return 4u;
    if (t == "double" || t == "float64") return 8u;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2u;
    if (t == "char" || t == "int8" || t == "uchar" || t == "uint8") return 1u;
    throw std::runtime_error("Unsupported PLY property type: " + t);
}

float ply_read_as_float(const uint8_t* ptr, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, ptr, 4); return v; }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, ptr, 8); return static_cast<float>(v); }
    if (t == "uchar" || t == "uint8") return static_cast<float>(*ptr);
    if (t == "char" || t == "int8") return static_cast<float>(*reinterpret_cast<const int8_t*>(ptr));
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, ptr, 2); return static_cast<float>(v); }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, ptr, 2); return static_cast<float>(v); }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, ptr, 4); return static_cast<float>(v); }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, ptr, 4); return static_cast<float>(v); }
    return 0.0f;
}

}  // namespace

void load_ply_gaussians(const std::string& path, OwnedGaussianData& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY for reading: " + path);

    std::string line;
    if (!std::getline(f, line) || line.rfind("ply", 0) != 0) {
        throw std::runtime_error("Not a valid PLY file: " + path);
    }
    bool binary_le = false;
    bool has_header_end = false;
    struct PlyProp { std::string name; std::string type; size_t offset; size_t bytes; };
    struct PlyElem { std::string name; uint64_t count = 0; std::vector<PlyProp> props; size_t stride = 0; };
    std::vector<PlyElem> elements;

    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") {
            has_header_end = true;
            break;
        }
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw == "format") {
            std::string fmt;
            iss >> fmt;
            binary_le = (fmt == "binary_little_endian");
            if (!binary_le) throw std::runtime_error("Only binary_little_endian PLY supported: " + path);
        } else if (kw == "element") {
            PlyElem elem;
            iss >> elem.name >> elem.count;
            elements.push_back(std::move(elem));
        } else if (kw == "property" && !elements.empty()) {
            std::string type, name;
            iss >> type >> name;
            if (type == "list") {
                throw std::runtime_error("Unsupported PLY list property in element '" + elements.back().name + "': " + path);
            }
            const size_t b = ply_type_bytes(type);
            auto& cur = elements.back();
            cur.props.push_back({name, type, cur.stride, b});
            cur.stride += b;
        }
    }
    if (!binary_le) throw std::runtime_error("PLY missing binary_little_endian format header: " + path);
    if (!has_header_end) throw std::runtime_error("PLY missing end_header: " + path);

    auto find_elem = [&](const std::string& name) -> const PlyElem* {
        for (const auto& e : elements) if (e.name == name) return &e;
        return nullptr;
    };
    auto find_prop = [&](const PlyElem& e, const std::string& name) -> const PlyProp* {
        for (const auto& p : e.props) if (p.name == name) return &p;
        return nullptr;
    };
    auto is_char_type = [](const std::string& t) { return t == "char" || t == "int8"; };
    auto is_float_type = [](const std::string& t) {
        return t == "float" || t == "float32" || t == "double" || t == "float64";
    };

    const PlyElem* vertex_elem = find_elem("vertex");
    if (!vertex_elem) throw std::runtime_error("PLY missing vertex element: " + path);
    const uint32_t vertex_count = static_cast<uint32_t>(vertex_elem->count);
    if (vertex_elem->count != static_cast<uint64_t>(vertex_count)) {
        throw std::runtime_error("PLY vertex count overflows uint32_t: " + path);
    }

    const PlyProp* px = find_prop(*vertex_elem, "x");
    const PlyProp* py = find_prop(*vertex_elem, "y");
    const PlyProp* pz = find_prop(*vertex_elem, "z");
    const PlyProp* pop = find_prop(*vertex_elem, "opacity");
    const PlyProp* ps[3] = {
        find_prop(*vertex_elem, "scale_0"),
        find_prop(*vertex_elem, "scale_1"),
        find_prop(*vertex_elem, "scale_2"),
    };
    const PlyProp* pr[4] = {
        find_prop(*vertex_elem, "rot_0"),
        find_prop(*vertex_elem, "rot_1"),
        find_prop(*vertex_elem, "rot_2"),
        find_prop(*vertex_elem, "rot_3"),
    };
    const PlyProp* pdc[3] = {
        find_prop(*vertex_elem, "f_dc_0"),
        find_prop(*vertex_elem, "f_dc_1"),
        find_prop(*vertex_elem, "f_dc_2"),
    };
    if (!px || !py || !pz || !pop || !ps[0] || !ps[1] || !ps[2] ||
        !pr[0] || !pr[1] || !pr[2] || !pr[3] || !pdc[0] || !pdc[1] || !pdc[2]) {
        throw std::runtime_error("PLY missing required 3DGS vertex properties: " + path);
    }

    // Discover contiguous f_rest_0..N-1 properties and check type/layout.
    std::vector<const PlyProp*> prest;
    int max_rest_idx = -1;
    for (int k = 0; k < IGS_SH_REST_VALUES; ++k) {
        const PlyProp* pp = find_prop(*vertex_elem, "f_rest_" + std::to_string(k));
        if (pp) {
            if (static_cast<int>(prest.size()) != k) {
                throw std::runtime_error("PLY has non-contiguous f_rest_* properties: " + path);
            }
            prest.push_back(pp);
            max_rest_idx = k;
        }
    }
    const size_t rest_n = prest.size();
    if (rest_n != 0u && rest_n != 9u && rest_n != 24u && rest_n != 45u) {
        throw std::runtime_error(
            "PLY has unsupported f_rest property count (" + std::to_string(rest_n) +
            "; expected 0, 9, 24, or 45): " + path);
    }
    const size_t rest_k = rest_n / 3u;  // 0, 3, 8, or 15 per RGB channel

    bool rest_quantized = false;
    const PlyElem* exp_elem = nullptr;
    std::vector<const PlyProp*> pexp;
    const uint64_t expected_exp_count = (static_cast<uint64_t>(vertex_count) + 31ull) / 32ull;

    if (rest_n > 0u) {
        const bool first_char = is_char_type(prest[0]->type);
        const bool first_float = is_float_type(prest[0]->type);
        if (!first_char && !first_float) {
            throw std::runtime_error(
                "PLY has unsupported f_rest_0 type '" + prest[0]->type + "': " + path);
        }
        for (size_t k = 1; k < rest_n; ++k) {
            if ((first_char && !is_char_type(prest[k]->type)) ||
                (first_float && !is_float_type(prest[k]->type))) {
                throw std::runtime_error("PLY has mixed f_rest_* property types: " + path);
            }
        }
        rest_quantized = first_char;
        if (rest_quantized) {
            exp_elem = find_elem("f_rest_exponent");
            if (!exp_elem) {
                throw std::runtime_error(
                    "Quantized char f_rest_* PLY missing f_rest_exponent element: " + path);
            }
            if (exp_elem->count != expected_exp_count) {
                throw std::runtime_error(
                    "PLY f_rest_exponent count mismatch (expected " +
                    std::to_string(expected_exp_count) + ", got " +
                    std::to_string(exp_elem->count) + "): " + path);
            }
            pexp.reserve(rest_n);
            for (size_t k = 0; k < rest_n; ++k) {
                const PlyProp* ep = find_prop(*exp_elem, "f_rest_" + std::to_string(k));
                if (!ep || !is_char_type(ep->type)) {
                    throw std::runtime_error(
                        "PLY f_rest_exponent missing or non-char property f_rest_" +
                        std::to_string(k) + ": " + path);
                }
                pexp.push_back(ep);
            }
        }
    }

    out.count = vertex_count;
    out.means3D.resize(size_t(vertex_count) * 3u);
    out.scales_raw.resize(size_t(vertex_count) * 3u);
    out.rotations.resize(size_t(vertex_count) * 4u);
    out.opacities.resize(vertex_count);
    out.sh_dc.resize(size_t(vertex_count) * 3u);
    out.sh_rest_f.assign(size_t(vertex_count) * IGS_SH_REST_VALUES, 0.0f);

    std::vector<int8_t> raw_codes;
    std::vector<int8_t> exponents;
    if (rest_quantized) {
        raw_codes.resize(size_t(vertex_count) * rest_n);
        exponents.resize(size_t(expected_exp_count) * rest_n);
    }

    bool any_rest_nonzero = false;
    bool read_exp = false;
    for (const auto& elem : elements) {
        if (&elem == vertex_elem) {
            std::vector<uint8_t> row(elem.stride);
            for (uint32_t i = 0; i < vertex_count; ++i) {
                f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(elem.stride));
                if (!f) throw std::runtime_error("Truncated PLY payload at vertex " + std::to_string(i) + ": " + path);
                out.means3D[3u * i + 0u] = ply_read_as_float(row.data() + px->offset, px->type);
                out.means3D[3u * i + 1u] = ply_read_as_float(row.data() + py->offset, py->type);
                out.means3D[3u * i + 2u] = ply_read_as_float(row.data() + pz->offset, pz->type);
                out.opacities[i] = ply_read_as_float(row.data() + pop->offset, pop->type);
                for (int c = 0; c < 3; ++c) {
                    out.scales_raw[3u * i + c] = ply_read_as_float(row.data() + ps[c]->offset, ps[c]->type);
                    out.sh_dc[3u * i + c] = ply_read_as_float(row.data() + pdc[c]->offset, pdc[c]->type);
                }
                for (int k = 0; k < 4; ++k) {
                    out.rotations[4u * i + k] = ply_read_as_float(row.data() + pr[k]->offset, pr[k]->type);
                }
                if (rest_quantized) {
                    for (size_t k = 0; k < rest_n; ++k) {
                        int8_t code = 0;
                        std::memcpy(&code, row.data() + prest[k]->offset, 1);
                        raw_codes[size_t(i) * rest_n + k] = code;
                    }
                } else if (rest_n > 0u) {
                    for (size_t ch = 0; ch < 3u; ++ch) {
                        for (size_t c = 0; c < rest_k; ++c) {
                            const size_t src_idx = ch * rest_k + c;
                            const float v = ply_read_as_float(row.data() + prest[src_idx]->offset, prest[src_idx]->type);
                            out.sh_rest_f[size_t(i) * IGS_SH_REST_VALUES + ch * IGS_SH_REST_COEFFS + c] = v;
                            if (v != 0.0f) any_rest_nonzero = true;
                        }
                    }
                }
            }
        } else if (exp_elem && &elem == exp_elem) {
            std::vector<uint8_t> row(elem.stride);
            for (uint64_t b = 0; b < elem.count; ++b) {
                f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(elem.stride));
                if (!f) {
                    throw std::runtime_error(
                        "Truncated PLY f_rest_exponent payload at block " + std::to_string(b) + ": " + path);
                }
                for (size_t k = 0; k < rest_n; ++k) {
                    int8_t ex = 0;
                    std::memcpy(&ex, row.data() + pexp[k]->offset, 1);
                    exponents[size_t(b) * rest_n + k] = ex;
                }
            }
            read_exp = true;
        } else {
            const uint64_t skip_bytes = elem.count * static_cast<uint64_t>(elem.stride);
            if (skip_bytes > 0u) {
                f.seekg(static_cast<std::streamoff>(skip_bytes), std::ios::cur);
                if (!f) throw std::runtime_error("Truncated PLY element '" + elem.name + "': " + path);
            }
        }
    }

    if (rest_quantized) {
        if (!read_exp) {
            throw std::runtime_error("PLY failed to read f_rest_exponent element: " + path);
        }
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const size_t blk = static_cast<size_t>(i) / 32u;
            for (size_t ch = 0; ch < 3u; ++ch) {
                for (size_t c = 0; c < rest_k; ++c) {
                    const size_t src_idx = ch * rest_k + c;
                    const float v = std::ldexp(
                        static_cast<float>(raw_codes[size_t(i) * rest_n + src_idx]),
                        static_cast<int>(exponents[blk * rest_n + src_idx]));
                    out.sh_rest_f[size_t(i) * IGS_SH_REST_VALUES + ch * IGS_SH_REST_COEFFS + c] = v;
                    if (v != 0.0f) any_rest_nonzero = true;
                }
            }
        }
    }

    uint32_t sh_deg = 0u;
    if (any_rest_nonzero && max_rest_idx >= 0) {
        if (rest_k == 15u) sh_deg = 3u;
        else if (rest_k == 8u) sh_deg = 2u;
        else if (rest_k == 3u) sh_deg = 1u;
    }
    out.sh_degree = sh_deg;
}

bool resolve_resume_checkpoint(
    const std::string& path_or_dir,
    std::string& out_ply_path,
    std::string& out_optimizer_path,
    uint32_t& out_iteration) {
    out_ply_path.clear();
    out_optimizer_path.clear();
    out_iteration = 0u;
    if (path_or_dir.empty()) return false;
    namespace fs = std::filesystem;
    const fs::path p(path_or_dir);
    if (!fs::exists(p)) return false;

    if (fs::is_regular_file(p)) {
        out_ply_path = p.string();
        out_iteration = parse_iteration_from_path(p.parent_path());
        const fs::path opt = p.parent_path() / "optimizer.bin";
        if (fs::is_regular_file(opt)) out_optimizer_path = opt.string();
        return true;
    }
    if (!fs::is_directory(p)) return false;

    // Check model_dir/point_cloud/iteration_N/point_cloud.ply first.
    const fs::path pc_dir = p / "point_cloud";
    if (fs::is_directory(pc_dir)) {
        uint32_t best_it = 0u;
        fs::path best_dir;
        for (const auto& entry : fs::directory_iterator(pc_dir)) {
            if (!entry.is_directory()) continue;
            const fs::path cand_ply = entry.path() / "point_cloud.ply";
            if (!fs::is_regular_file(cand_ply)) continue;
            const uint32_t it = parse_iteration_from_path(entry.path());
            if (best_dir.empty() || it > best_it) {
                best_it = it;
                best_dir = entry.path();
            }
        }
        if (!best_dir.empty()) {
            out_ply_path = (best_dir / "point_cloud.ply").string();
            out_iteration = best_it;
            const fs::path opt = best_dir / "optimizer.bin";
            if (fs::is_regular_file(opt)) out_optimizer_path = opt.string();
            return true;
        }
    }

    // Direct iteration directory containing point_cloud.ply.
    const fs::path direct_ply = p / "point_cloud.ply";
    if (fs::is_regular_file(direct_ply)) {
        out_ply_path = direct_ply.string();
        out_iteration = parse_iteration_from_path(p);
        const fs::path opt = p / "optimizer.bin";
        if (fs::is_regular_file(opt)) out_optimizer_path = opt.string();
        return true;
    }
    return false;
}

}  // namespace igs_metal
