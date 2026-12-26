#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <compression.h>

#include "metal/cli/colmap_loader.h"
#include "metal/cli/heic_capture.h"
#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace igs_metal {
namespace {

struct RawCamera {
    int model_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<double> params;
};

struct RawImage {
    int image_id = 0;
    double qw = 1, qx = 0, qy = 0, qz = 0;
    double tx = 0, ty = 0, tz = 0;
    int camera_id = 0;
    std::string name;
};

template <typename T>
T read_val(std::ifstream& f) {
    T v{};
    if (!f.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("Unexpected EOF while reading COLMAP binary file");
    }
    return v;
}

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

int camera_model_id_from_name(const std::string& name) {
    if (name == "SIMPLE_PINHOLE") return 0;
    if (name == "PINHOLE") return 1;
    if (name == "SIMPLE_RADIAL") return 2;
    if (name == "RADIAL") return 3;
    if (name == "OPENCV") return 4;
    if (name == "OPENCV_FISHEYE") return 5;
    if (name == "FULL_OPENCV") return 6;
    if (name == "SIMPLE_RADIAL_FISHEYE") return 8;
    if (name == "RADIAL_FISHEYE") return 9;
    throw std::runtime_error("Unsupported camera model: " + name);
}

int camera_model_num_params(int model_id) {
    switch (model_id) {
        case 0: return 3;   // SIMPLE_PINHOLE: f, cx, cy
        case 1: return 4;   // PINHOLE: fx, fy, cx, cy
        case 2: return 4;   // SIMPLE_RADIAL: f, cx, cy, k
        case 3: return 5;   // RADIAL: f, cx, cy, k1, k2
        case 4: return 8;   // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
        case 5: return 8;   // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
        case 6: return 12;  // FULL_OPENCV: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
        case 8: return 4;   // SIMPLE_RADIAL_FISHEYE: f, cx, cy, k1
        case 9: return 5;   // RADIAL_FISHEYE: f, cx, cy, k1, k2
        default: throw std::runtime_error("Unsupported COLMAP camera model id: " + std::to_string(model_id));
    }
}

bool is_fisheye_model(int model_id) {
    return model_id == 5 || model_id == 8 || model_id == 9;
}

bool has_sparse_colmap(const fs::path& root, std::string& out_dir, bool& out_is_binary) {
    const fs::path candidates[] = {root / "sparse" / "0", root / "sparse"};
    for (const auto& d : candidates) {
        if (fs::is_regular_file(d / "images.bin") && fs::is_regular_file(d / "cameras.bin")) {
            out_dir = d.string();
            out_is_binary = true;
            return true;
        }
        if (fs::is_regular_file(d / "images.txt") && fs::is_regular_file(d / "cameras.txt")) {
            out_dir = d.string();
            out_is_binary = false;
            return true;
        }
    }
    return false;
}

std::map<int, RawCamera> read_cameras_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    const uint64_t count = read_val<uint64_t>(f);
    std::map<int, RawCamera> out;
    for (uint64_t i = 0; i < count; ++i) {
        const int cam_id = read_val<int32_t>(f);
        const int model_id = read_val<int32_t>(f);
        const uint64_t w = read_val<uint64_t>(f);
        const uint64_t h = read_val<uint64_t>(f);
        const int n_params = camera_model_num_params(model_id);
        RawCamera c;
        c.model_id = model_id;
        c.width = static_cast<uint32_t>(w);
        c.height = static_cast<uint32_t>(h);
        c.params.resize(static_cast<size_t>(n_params));
        f.read(reinterpret_cast<char*>(c.params.data()), n_params * sizeof(double));
        out.emplace(cam_id, std::move(c));
    }
    return out;
}

std::map<int, RawCamera> read_cameras_txt(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open " + path);
    std::map<int, RawCamera> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int cam_id = 0;
        std::string model_name;
        uint64_t w = 0, h = 0;
        if (!(iss >> cam_id >> model_name >> w >> h)) continue;
        RawCamera c;
        c.model_id = camera_model_id_from_name(model_name);
        c.width = static_cast<uint32_t>(w);
        c.height = static_cast<uint32_t>(h);
        double p = 0.0;
        while (iss >> p) c.params.push_back(p);
        const int expected = camera_model_num_params(c.model_id);
        if (static_cast<int>(c.params.size()) < expected) {
            throw std::runtime_error("Too few params for camera " + std::to_string(cam_id) + " in " + path);
        }
        out.emplace(cam_id, std::move(c));
    }
    return out;
}

std::vector<RawImage> read_images_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    const uint64_t count = read_val<uint64_t>(f);
    std::vector<RawImage> out;
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        RawImage img;
        img.image_id = read_val<int32_t>(f);
        img.qw = read_val<double>(f);
        img.qx = read_val<double>(f);
        img.qy = read_val<double>(f);
        img.qz = read_val<double>(f);
        img.tx = read_val<double>(f);
        img.ty = read_val<double>(f);
        img.tz = read_val<double>(f);
        img.camera_id = read_val<int32_t>(f);
        char ch = 0;
        while (f.get(ch) && ch != '\0') img.name.push_back(ch);
        const uint64_t num_pts2d = read_val<uint64_t>(f);
        f.seekg(static_cast<std::streamoff>(num_pts2d * 24u), std::ios::cur);
        out.push_back(std::move(img));
    }
    return out;
}

std::vector<RawImage> read_images_txt(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open " + path);
    std::vector<RawImage> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        RawImage img;
        if (!(iss >> img.image_id >> img.qw >> img.qx >> img.qy >> img.qz
                  >> img.tx >> img.ty >> img.tz >> img.camera_id)) {
            continue;
        }
        std::getline(iss >> std::ws, img.name);
        while (!img.name.empty() && (img.name.back() == '\r' || img.name.back() == ' ')) {
            img.name.pop_back();
        }
        out.push_back(std::move(img));
        std::string pts_line;
        std::getline(f, pts_line);
    }
    return out;
}

void read_points3d_bin(const std::string& path, std::vector<float>& xyz, std::vector<float>& rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    const uint64_t count = read_val<uint64_t>(f);
    xyz.resize(static_cast<size_t>(count) * 3u);
    rgb.resize(static_cast<size_t>(count) * 3u);
    for (uint64_t i = 0; i < count; ++i) {
        (void)read_val<uint64_t>(f);
        const double x = read_val<double>(f);
        const double y = read_val<double>(f);
        const double z = read_val<double>(f);
        const uint8_t r = read_val<uint8_t>(f);
        const uint8_t g = read_val<uint8_t>(f);
        const uint8_t b = read_val<uint8_t>(f);
        (void)read_val<double>(f);
        const uint64_t track_len = read_val<uint64_t>(f);
        f.seekg(static_cast<std::streamoff>(track_len * 8u), std::ios::cur);
        xyz[3u * i + 0u] = static_cast<float>(x);
        xyz[3u * i + 1u] = static_cast<float>(y);
        xyz[3u * i + 2u] = static_cast<float>(z);
        rgb[3u * i + 0u] = static_cast<float>(r) / 255.0f;
        rgb[3u * i + 1u] = static_cast<float>(g) / 255.0f;
        rgb[3u * i + 2u] = static_cast<float>(b) / 255.0f;
    }
}

void read_points3d_txt(const std::string& path, std::vector<float>& xyz, std::vector<float>& rgb) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open " + path);
    xyz.clear();
    rgb.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint64_t id = 0;
        double x = 0, y = 0, z = 0;
        int r = 0, g = 0, b = 0;
        if (!(iss >> id >> x >> y >> z >> r >> g >> b)) continue;
        xyz.push_back(static_cast<float>(x));
        xyz.push_back(static_cast<float>(y));
        xyz.push_back(static_cast<float>(z));
        rgb.push_back(static_cast<float>(r) / 255.0f);
        rgb.push_back(static_cast<float>(g) / 255.0f);
        rgb.push_back(static_cast<float>(b) / 255.0f);
    }
}

struct PlyProp {
    enum class Kind { Char, UChar, Short, UShort, Int, UInt, Float, Double };
    Kind kind = Kind::Float;
    size_t size = 4;
    size_t offset = 0;
    std::string name;
};

PlyProp::Kind parse_ply_kind(const std::string& t, size_t& out_size) {
    if (t == "char" || t == "int8") { out_size = 1; return PlyProp::Kind::Char; }
    if (t == "uchar" || t == "uint8") { out_size = 1; return PlyProp::Kind::UChar; }
    if (t == "short" || t == "int16") { out_size = 2; return PlyProp::Kind::Short; }
    if (t == "ushort" || t == "uint16") { out_size = 2; return PlyProp::Kind::UShort; }
    if (t == "int" || t == "int32") { out_size = 4; return PlyProp::Kind::Int; }
    if (t == "uint" || t == "uint32") { out_size = 4; return PlyProp::Kind::UInt; }
    if (t == "float" || t == "float32") { out_size = 4; return PlyProp::Kind::Float; }
    if (t == "double" || t == "float64") { out_size = 8; return PlyProp::Kind::Double; }
    throw std::runtime_error("Unsupported PLY vertex property type: " + t);
}

double decode_ply_scalar(const uint8_t* ptr, PlyProp::Kind kind) {
    switch (kind) {
        case PlyProp::Kind::Char: return static_cast<double>(*reinterpret_cast<const int8_t*>(ptr));
        case PlyProp::Kind::UChar: return static_cast<double>(*ptr);
        case PlyProp::Kind::Short: { int16_t v; std::memcpy(&v, ptr, 2); return double(v); }
        case PlyProp::Kind::UShort: { uint16_t v; std::memcpy(&v, ptr, 2); return double(v); }
        case PlyProp::Kind::Int: { int32_t v; std::memcpy(&v, ptr, 4); return double(v); }
        case PlyProp::Kind::UInt: { uint32_t v; std::memcpy(&v, ptr, 4); return double(v); }
        case PlyProp::Kind::Float: { float v; std::memcpy(&v, ptr, 4); return double(v); }
        case PlyProp::Kind::Double: { double v; std::memcpy(&v, ptr, 8); return v; }
    }
    return 0.0;
}

bool is_ply_float(PlyProp::Kind k) {
    return k == PlyProp::Kind::Float || k == PlyProp::Kind::Double;
}

void read_points3d_ply(const std::string& path, std::vector<float>& xyz, std::vector<float>& rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    std::string line;
    size_t count = 0;
    size_t stride = 0;
    bool in_vertex = false;
    bool is_ascii = false;
    bool is_binary_le = false;
    std::vector<PlyProp> props;

    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "format ascii 1.0") {
            is_ascii = true;
        } else if (line == "format binary_little_endian 1.0") {
            is_binary_le = true;
        } else if (line.rfind("format ", 0) == 0) {
            throw std::runtime_error("Unsupported PLY format in " + path + ": " + line);
        } else if (line.rfind("element vertex ", 0) == 0) {
            count = static_cast<size_t>(std::stoull(line.substr(15)));
            in_vertex = true;
        } else if (line.rfind("element ", 0) == 0) {
            in_vertex = false;
        } else if (in_vertex && line.rfind("property ", 0) == 0) {
            std::istringstream iss(line);
            std::string kw, ptype, pname;
            iss >> kw >> ptype >> pname;
            if (ptype == "list") {
                throw std::runtime_error("List properties in PLY vertex element are unsupported: " + path);
            }
            size_t sz = 0;
            PlyProp p;
            p.kind = parse_ply_kind(ptype, sz);
            p.size = sz;
            p.offset = stride;
            p.name = pname;
            stride += sz;
            props.push_back(std::move(p));
        } else if (line == "end_header") {
            break;
        }
    }

    if (!is_ascii && !is_binary_le) {
        throw std::runtime_error("Missing PLY format header in " + path);
    }

    int ix = -1, iy = -1, iz = -1, ir = -1, ig = -1, ib = -1;
    for (int i = 0; i < static_cast<int>(props.size()); ++i) {
        const auto& n = props[i].name;
        if (n == "x") ix = i;
        else if (n == "y") iy = i;
        else if (n == "z") iz = i;
        else if (n == "red" || n == "r") ir = i;
        else if (n == "green" || n == "g") ig = i;
        else if (n == "blue" || n == "b") ib = i;
    }
    if (ix < 0 || iy < 0 || iz < 0) {
        throw std::runtime_error("PLY vertex element missing x/y/z properties in " + path);
    }
    const bool has_rgb = (ir >= 0 && ig >= 0 && ib >= 0);

    xyz.assign(count * 3u, 0.0f);
    rgb.assign(count * 3u, 0.5f);

    if (is_binary_le) {
        std::vector<uint8_t> row(stride);
        for (size_t i = 0; i < count; ++i) {
            if (!f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(stride))) {
                throw std::runtime_error("Unexpected EOF while reading binary PLY: " + path);
            }
            xyz[3u * i + 0u] = static_cast<float>(decode_ply_scalar(row.data() + props[ix].offset, props[ix].kind));
            xyz[3u * i + 1u] = static_cast<float>(decode_ply_scalar(row.data() + props[iy].offset, props[iy].kind));
            xyz[3u * i + 2u] = static_cast<float>(decode_ply_scalar(row.data() + props[iz].offset, props[iz].kind));
            if (has_rgb) {
                auto norm_c = [&](int idx) {
                    const double v = decode_ply_scalar(row.data() + props[idx].offset, props[idx].kind);
                    return is_ply_float(props[idx].kind)
                        ? static_cast<float>(std::clamp(v, 0.0, 1.0))
                        : static_cast<float>(std::clamp(v / 255.0, 0.0, 1.0));
                };
                rgb[3u * i + 0u] = norm_c(ir);
                rgb[3u * i + 1u] = norm_c(ig);
                rgb[3u * i + 2u] = norm_c(ib);
            }
        }
    } else {
        std::vector<double> vals(props.size(), 0.0);
        for (size_t i = 0; i < count; ++i) {
            if (!std::getline(f, line)) {
                throw std::runtime_error("Unexpected EOF while reading ASCII PLY: " + path);
            }
            std::istringstream iss(line);
            for (size_t k = 0; k < props.size(); ++k) {
                if (!(iss >> vals[k])) {
                    throw std::runtime_error("Malformed ASCII PLY vertex row in " + path);
                }
            }
            xyz[3u * i + 0u] = static_cast<float>(vals[ix]);
            xyz[3u * i + 1u] = static_cast<float>(vals[iy]);
            xyz[3u * i + 2u] = static_cast<float>(vals[iz]);
            if (has_rgb) {
                auto norm_c = [&](int idx) {
                    return is_ply_float(props[idx].kind)
                        ? static_cast<float>(std::clamp(vals[idx], 0.0, 1.0))
                        : static_cast<float>(std::clamp(vals[idx] / 255.0, 0.0, 1.0));
                };
                rgb[3u * i + 0u] = norm_c(ir);
                rgb[3u * i + 1u] = norm_c(ig);
                rgb[3u * i + 2u] = norm_c(ib);
            }
        }
    }
}

std::string resolve_file_case_insensitive(const fs::path& folder, const std::string& name, bool allow_stem_fallback) {
    const fs::path exact = folder / name;
    if (fs::is_regular_file(exact)) return exact.string();

    const fs::path target_rel(name);
    const fs::path search_dir = target_rel.has_parent_path() ? (folder / target_rel.parent_path()) : folder;
    const std::string want_lower = to_lower(target_rel.filename().string());
    if (fs::is_directory(search_dir)) {
        for (const auto& entry : fs::directory_iterator(search_dir)) {
            if (!entry.is_regular_file()) continue;
            if (to_lower(entry.path().filename().string()) == want_lower) {
                return entry.path().string();
            }
        }
        if (allow_stem_fallback) {
            const std::string want_stem = to_lower(target_rel.stem().string());
            for (const auto& entry : fs::directory_iterator(search_dir)) {
                if (!entry.is_regular_file()) continue;
                if (to_lower(entry.path().stem().string()) == want_stem) {
                    return entry.path().string();
                }
            }
        }
    }
    return "";
}

std::string resolve_image_path(const fs::path& folder, const std::string& name) {
    const std::string found = resolve_file_case_insensitive(folder, name, true);
    if (found.empty()) throw std::runtime_error("Image file not found: " + (folder / name).string());
    return found;
}

std::string resolve_mask_path(const fs::path& masks_folder, const std::string& raw_name) {
    if (masks_folder.empty() || !fs::is_directory(masks_folder)) return "";
    std::string p = resolve_file_case_insensitive(masks_folder, raw_name, false);
    if (!p.empty()) return p;
    p = resolve_file_case_insensitive(masks_folder, raw_name + ".png", false);
    if (!p.empty()) return p;
    p = resolve_file_case_insensitive(masks_folder, raw_name, true);
    return p;
}

std::string resolve_depth_path(const fs::path& depths_folder, const std::string& raw_name) {
    if (depths_folder.empty() || !fs::is_directory(depths_folder)) return "";
    std::string p = resolve_file_case_insensitive(depths_folder, raw_name, false);
    if (!p.empty()) return p;
    const std::string stem = fs::path(raw_name).stem().string();
    const std::string parent = fs::path(raw_name).parent_path().string();
    const char* exts[] = {".npy", ".pfm", ".png", ".tiff", ".tif"};
    for (const char* ext : exts) {
        const std::string cand = parent.empty() ? (stem + ext) : (parent + "/" + stem + ext);
        p = resolve_file_case_insensitive(depths_folder, cand, false);
        if (!p.empty()) return p;
    }
    return resolve_file_case_insensitive(depths_folder, raw_name, true);
}

std::unordered_map<std::string, std::string> load_manifest_path_map(
    const fs::path& folder,
    const char* manifest_filename,
    const char* map_key) {
    std::unordered_map<std::string, std::string> out;
    if (folder.empty()) return out;
    const fs::path manifest_path = folder / manifest_filename;
    if (!fs::is_regular_file(manifest_path)) return out;
    @autoreleasepool {
        NSData* mdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest_path.c_str()]];
        if (!mdata) return out;
        id mobj = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:nil];
        if (![mobj isKindOfClass:[NSDictionary class]]) return out;
        NSString* ns_key = [NSString stringWithUTF8String:map_key];
        id dm_obj = ((NSDictionary*)mobj)[ns_key];
        if (![dm_obj isKindOfClass:[NSDictionary class]]) return out;
        NSDictionary* dm = (NSDictionary*)dm_obj;
        for (id k in dm) {
            id val = dm[k];
            if (![k isKindOfClass:[NSString class]] || ![val isKindOfClass:[NSString class]]) continue;
            const fs::path rel_p = fs::path([(NSString*)val UTF8String]).lexically_normal();
            const std::string rel_g = rel_p.generic_string();
            if (rel_p.is_absolute() || rel_g.empty() || rel_g == ".." || rel_g.rfind("../", 0) == 0) continue;
            const fs::path full_p = folder / rel_p;
            if (fs::is_regular_file(full_p)) {
                const std::string canon_k = fs::weakly_canonical(fs::path([(NSString*)k UTF8String])).string();
                out[canon_k] = full_p.string();
            }
        }
    }
    return out;
}

std::string resolve_transforms_relative_path(
    const fs::path& root_dir,
    const std::string& raw_file_path,
    const fs::path& folder,
    std::string (*resolver)(const fs::path&, const std::string&)) {
    if (folder.empty()) return "";
    const fs::path fp_path = fs::path(raw_file_path).lexically_normal();
    auto is_escaping = [](const std::string& s) {
        return s.empty() || s == ".." || s.rfind("../", 0) == 0;
    };
    std::string rel_str;
    if (!fp_path.is_absolute()) {
        const std::string g = fp_path.generic_string();
        if (!is_escaping(g)) rel_str = g;
    } else {
        const fs::path root_abs = fs::absolute(root_dir).lexically_normal();
        const fs::path rel_p = fp_path.lexically_relative(root_abs).lexically_normal();
        const std::string g = rel_p.generic_string();
        if (!is_escaping(g)) rel_str = g;
    }
    std::string found;
    if (!rel_str.empty() && rel_str != fp_path.filename().generic_string()) {
        found = resolver(folder, rel_str);
    } else if (rel_str.empty()) {
        const std::string parent_name = fp_path.parent_path().filename().string();
        if (!parent_name.empty() && parent_name != "." && parent_name != "..") {
            found = resolver(folder, parent_name + "/" + fp_path.filename().string());
        }
    }
    if (found.empty()) {
        found = resolver(folder, fp_path.filename().string());
    }
    return found;
}

uint16_t bswap16(uint16_t v) { return static_cast<uint16_t>((v >> 8) | (v << 8)); }
uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
}
uint64_t bswap64(uint64_t v) {
    return ((v & 0x00000000000000FFull) << 56) | ((v & 0x000000000000FF00ull) << 40) |
           ((v & 0x0000000000FF0000ull) << 24) | ((v & 0x00000000FF000000ull) << 8)  |
           ((v & 0x000000FF00000000ull) >> 8)  | ((v & 0x0000FF0000000000ull) >> 24) |
           ((v & 0x00FF000000000000ull) >> 40) | ((v & 0xFF00000000000000ull) >> 56);
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float sanitize_depth(float v) {
    return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
}

float int_depth_to_meters(float raw_val, float override_scale, float json_unit_scale, float json_depth_scale) {
    if (override_scale > 0.0f) return raw_val / override_scale;
    if (json_unit_scale > 0.0f) return raw_val * json_unit_scale;
    if (json_depth_scale > 0.0f) return raw_val / json_depth_scale;
    return raw_val / 1000.0f;  // Default mm -> m (Polycam/ARKit/Nerfstudio).
}

void decode_depth_npy(
    const std::string& path,
    float override_scale, float json_unit_scale, float json_depth_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open depth .npy: " + path);
    char magic[6] = {};
    if (!f.read(magic, 6) || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid .npy magic in: " + path);
    }
    uint8_t ver[2] = {};
    if (!f.read(reinterpret_cast<char*>(ver), 2)) throw std::runtime_error("Truncated .npy header: " + path);
    uint32_t hdr_len = 0u;
    if (ver[0] == 1) {
        uint16_t l16 = 0;
        if (!f.read(reinterpret_cast<char*>(&l16), 2)) throw std::runtime_error("Truncated .npy v1 header: " + path);
        hdr_len = l16;
    } else if (ver[0] == 2) {
        if (!f.read(reinterpret_cast<char*>(&hdr_len), 4)) throw std::runtime_error("Truncated .npy v2 header: " + path);
    } else {
        throw std::runtime_error("Unsupported .npy version in: " + path);
    }
    std::string hdr(hdr_len, '\0');
    if (!f.read(hdr.data(), hdr_len)) throw std::runtime_error("Truncated .npy header dict: " + path);

    if (hdr.find("'fortran_order': True") != std::string::npos ||
        hdr.find("'fortran_order':True") != std::string::npos) {
        throw std::runtime_error("Fortran-order .npy depth maps are unsupported: " + path);
    }
    auto descr_pos = hdr.find("'descr'");
    if (descr_pos == std::string::npos) throw std::runtime_error("Missing descr in .npy header: " + path);
    auto q1 = hdr.find('\'', descr_pos + 7);
    auto q2 = (q1 != std::string::npos) ? hdr.find('\'', q1 + 1) : std::string::npos;
    if (q1 == std::string::npos || q2 == std::string::npos) throw std::runtime_error("Malformed descr in .npy: " + path);
    const std::string descr = hdr.substr(q1 + 1, q2 - q1 - 1);

    auto sh_pos = hdr.find("'shape'");
    auto lp = (sh_pos != std::string::npos) ? hdr.find('(', sh_pos) : std::string::npos;
    auto rp = (lp != std::string::npos) ? hdr.find(')', lp) : std::string::npos;
    if (lp == std::string::npos || rp == std::string::npos) throw std::runtime_error("Missing shape in .npy: " + path);
    std::vector<size_t> dims;
    {
        std::string ss = hdr.substr(lp + 1, rp - lp - 1);
        for (char& ch : ss) if (ch == ',') ch = ' ';
        std::istringstream iss(ss);
        size_t d = 0;
        while (iss >> d) dims.push_back(d);
    }
    if (!((dims.size() == 2) || (dims.size() == 3 && dims[2] == 1))) {
        throw std::runtime_error("Expected 2D depth shape (H, W) or (H, W, 1) in .npy: " + path);
    }
    out_h = static_cast<uint32_t>(dims[0]);
    out_w = static_cast<uint32_t>(dims[1]);
    const size_t n = size_t(out_w) * out_h;
    out_f32.assign(n, 0.0f);

    const bool big_endian = (!descr.empty() && descr[0] == '>');
    const std::string kind = (descr.size() >= 3) ? descr.substr(1) : descr;
    if (kind == "f4") {
        std::vector<uint32_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n * 4u)) throw std::runtime_error("Truncated .npy f4 data: " + path);
        const float div = (override_scale > 0.0f) ? override_scale : 1.0f;
        for (size_t i = 0; i < n; ++i) {
            uint32_t b = big_endian ? bswap32(raw[i]) : raw[i];
            float v = 0.0f; std::memcpy(&v, &b, 4);
            out_f32[i] = sanitize_depth(v / div);
        }
    } else if (kind == "f2") {
        std::vector<uint16_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n * 2u)) throw std::runtime_error("Truncated .npy f2 data: " + path);
        const float div = (override_scale > 0.0f) ? override_scale : 1.0f;
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = big_endian ? bswap16(raw[i]) : raw[i];
            out_f32[i] = sanitize_depth(fp16_bits_to_f32(b) / div);
        }
    } else if (kind == "f8") {
        std::vector<uint64_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n * 8u)) throw std::runtime_error("Truncated .npy f8 data: " + path);
        const double div = (override_scale > 0.0f) ? double(override_scale) : 1.0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t b = big_endian ? bswap64(raw[i]) : raw[i];
            double v = 0.0; std::memcpy(&v, &b, 8);
            out_f32[i] = sanitize_depth(static_cast<float>(v / div));
        }
    } else if (kind == "u2") {
        std::vector<uint16_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n * 2u)) throw std::runtime_error("Truncated .npy u2 data: " + path);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = big_endian ? bswap16(raw[i]) : raw[i];
            out_f32[i] = sanitize_depth(int_depth_to_meters(float(b), override_scale, json_unit_scale, json_depth_scale));
        }
    } else if (kind == "i2") {
        std::vector<uint16_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n * 2u)) throw std::runtime_error("Truncated .npy i2 data: " + path);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = big_endian ? bswap16(raw[i]) : raw[i];
            int16_t sv = 0; std::memcpy(&sv, &b, 2);
            out_f32[i] = (sv > 0) ? sanitize_depth(int_depth_to_meters(float(sv), override_scale, json_unit_scale, json_depth_scale)) : 0.0f;
        }
    } else if (kind == "u1") {
        std::vector<uint8_t> raw(n);
        if (!f.read(reinterpret_cast<char*>(raw.data()), n)) throw std::runtime_error("Truncated .npy u1 data: " + path);
        const float div = (override_scale > 0.0f) ? override_scale : 255.0f;
        for (size_t i = 0; i < n; ++i) out_f32[i] = sanitize_depth(float(raw[i]) / div);
    } else {
        throw std::runtime_error("Unsupported .npy depth dtype '" + descr + "' in: " + path);
    }
}

void decode_depth_pfm(
    const std::string& path, float override_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open depth .pfm: " + path);
    std::string magic;
    if (!(f >> magic) || magic != "Pf") {
        throw std::runtime_error("Expected grayscale PFM ('Pf') in: " + path);
    }
    int w = 0, h = 0;
    float scale = 0.0f;
    if (!(f >> w >> h >> scale) || w <= 0 || h <= 0) {
        throw std::runtime_error("Invalid PFM header in: " + path);
    }
    char ws = 0;
    f.get(ws);
    const bool big_endian = (scale > 0.0f);
    const float abs_scale = std::fabs(scale);
    const float factor = (override_scale > 0.0f) ? (1.0f / override_scale) : (abs_scale > 0.0f ? abs_scale : 1.0f);
    out_w = static_cast<uint32_t>(w);
    out_h = static_cast<uint32_t>(h);
    const size_t n = size_t(out_w) * out_h;
    std::vector<uint32_t> raw(n);
    if (!f.read(reinterpret_cast<char*>(raw.data()), n * 4u)) {
        throw std::runtime_error("Truncated PFM pixel data in: " + path);
    }
    out_f32.assign(n, 0.0f);
    for (uint32_t y = 0; y < out_h; ++y) {
        const size_t src_row = size_t(out_h - 1u - y) * out_w;
        const size_t dst_row = size_t(y) * out_w;
        for (uint32_t x = 0; x < out_w; ++x) {
            uint32_t b = big_endian ? bswap32(raw[src_row + x]) : raw[src_row + x];
            float v = 0.0f; std::memcpy(&v, &b, 4);
            out_f32[dst_row + x] = sanitize_depth(v * factor);
        }
    }
}

void decode_depth_imageio_raw(
    const std::string& path,
    float override_scale, float json_unit_scale, float json_depth_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) throw std::runtime_error("ImageIO failed to open depth map: " + path);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("ImageIO failed to decode depth map: " + path);

        const size_t W = CGImageGetWidth(img);
        const size_t H = CGImageGetHeight(img);
        const size_t bpc = CGImageGetBitsPerComponent(img);
        const size_t bpp = CGImageGetBitsPerPixel(img);
        const size_t bpr = CGImageGetBytesPerRow(img);
        const CGBitmapInfo bi = CGImageGetBitmapInfo(img);
        const bool is_float = (bi & kCGBitmapFloatComponents) != 0;
        const CGBitmapInfo order = bi & kCGBitmapByteOrderMask;
        const bool be16 = (order == kCGBitmapByteOrder16Big) ||
                          (order == kCGBitmapByteOrderDefault && !is_float && bpc == 16);
        const bool be32 = (order == kCGBitmapByteOrder32Big);
        const size_t pix_bytes = bpp / 8u;

        CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(img));
        CGImageRelease(img);
        if (!data) throw std::runtime_error("Failed to access raw depth pixels: " + path);
        const uint8_t* ptr = CFDataGetBytePtr(data);
        const size_t data_len = static_cast<size_t>(CFDataGetLength(data));

        out_w = static_cast<uint32_t>(W);
        out_h = static_cast<uint32_t>(H);
        out_f32.assign(W * H, 0.0f);

        for (size_t y = 0; y < H; ++y) {
            const size_t row_off = y * bpr;
            if (row_off + W * pix_bytes > data_len) {
                CFRelease(data);
                throw std::runtime_error("Truncated raw depth buffer in: " + path);
            }
            for (size_t x = 0; x < W; ++x) {
                const uint8_t* p = ptr + row_off + x * pix_bytes;
                float val = 0.0f;
                if (bpc == 32 && is_float) {
                    uint32_t b = 0; std::memcpy(&b, p, 4);
                    if (be32) b = bswap32(b);
                    std::memcpy(&val, &b, 4);
                    val = (override_scale > 0.0f) ? (val / override_scale) : val;
                } else if (bpc == 16 && !is_float) {
                    uint16_t b = 0; std::memcpy(&b, p, 2);
                    if (be16) b = bswap16(b);
                    val = int_depth_to_meters(float(b), override_scale, json_unit_scale, json_depth_scale);
                } else if (bpc == 8 && !is_float) {
                    const float div = (override_scale > 0.0f) ? override_scale : 255.0f;
                    val = float(p[0]) / div;
                } else {
                    CFRelease(data);
                    throw std::runtime_error("Unsupported depth image format (bpc=" + std::to_string(bpc) + "): " + path);
                }
                out_f32[y * W + x] = sanitize_depth(val);
            }
        }
        CFRelease(data);
    }
}

void decode_depth_lzfse_f32(
    const std::string& path,
    uint32_t expected_w, uint32_t expected_h,
    float override_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32) {
    if (expected_w == 0u || expected_h == 0u) {
        throw std::runtime_error("Record3D LZFSE depth missing dimensions for: " + path);
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open LZFSE depth file: " + path);
    std::vector<uint8_t> comp((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (comp.empty()) throw std::runtime_error("Empty LZFSE depth file: " + path);

    const size_t n = size_t(expected_w) * expected_h;
    const size_t expected_bytes = n * sizeof(float);
    std::vector<uint8_t> raw(expected_bytes);
    const size_t decoded = compression_decode_buffer(
        raw.data(), raw.size(), comp.data(), comp.size(), nullptr, COMPRESSION_LZFSE);
    if (decoded != expected_bytes) {
        throw std::runtime_error("LZFSE depth decode size mismatch (" + std::to_string(decoded) +
                                 " vs " + std::to_string(expected_bytes) + ") in: " + path);
    }
    out_w = expected_w;
    out_h = expected_h;
    out_f32.resize(n);
    const float* fp = reinterpret_cast<const float*>(raw.data());
    const float inv_scale = (override_scale > 0.0f) ? (1.0f / override_scale) : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        out_f32[i] = sanitize_depth(fp[i] * inv_scale);
    }
}

void decode_depth_bin_f32(
    const std::string& path,
    const std::string& conf_path,
    uint32_t expected_w, uint32_t expected_h,
    float override_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32) {
    if (expected_w == 0u || expected_h == 0u) {
        throw std::runtime_error("ARQuickScan .bin depth missing dimensions for: " + path);
    }
    const size_t n = size_t(expected_w) * expected_h;
    const size_t expected_bytes = n * sizeof(float);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .bin depth file: " + path);
    std::vector<float> raw(n);
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expected_bytes))) {
        throw std::runtime_error("Truncated .bin depth file: " + path);
    }
    std::vector<uint8_t> conf;
    bool has_conf = false;
    if (!conf_path.empty() && fs::is_regular_file(conf_path)) {
        std::ifstream cf(conf_path, std::ios::binary);
        conf.resize(n);
        if (cf && cf.read(reinterpret_cast<char*>(conf.data()), static_cast<std::streamsize>(n))) {
            has_conf = true;
        } else {
            conf.clear();
        }
    }
    uint8_t min_conf = 2u;
    if (has_conf) {
        size_t valid_any = 0, valid_hi = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isfinite(raw[i]) && raw[i] >= 0.05f && raw[i] <= 10.0f) {
                ++valid_any;
                if (conf[i] >= 2u) ++valid_hi;
            }
        }
        // Fallback to conf >= 1 if < 5% of valid pixels are high confidence.
        if (valid_any > 0u && double(valid_hi) < 0.05 * double(valid_any)) {
            min_conf = 1u;
        }
    }
    out_w = expected_w;
    out_h = expected_h;
    out_f32.resize(n);
    const float inv_scale = (override_scale > 0.0f) ? (1.0f / override_scale) : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        float v = raw[i];
        if (!std::isfinite(v) || v < 0.05f || v > 10.0f || (has_conf && conf[i] < min_conf)) {
            out_f32[i] = 0.0f;
        } else {
            out_f32[i] = sanitize_depth(v * inv_scale);
        }
    }
}

void decode_depth_raw_f32(
    const std::string& path,
    float override_scale, float json_unit_scale, float json_depth_scale,
    uint32_t& out_w, uint32_t& out_h, std::vector<float>& out_f32,
    uint32_t raw_depth_w = 0u, uint32_t raw_depth_h = 0u,
    const std::string& depth_conf_path = "") {
    const std::string ext = to_lower(fs::path(path).extension().string());
    if (ext == ".depth") {
        decode_depth_lzfse_f32(path, raw_depth_w, raw_depth_h, override_scale, out_w, out_h, out_f32);
    } else if (ext == ".bin") {
        decode_depth_bin_f32(path, depth_conf_path, raw_depth_w, raw_depth_h, override_scale, out_w, out_h, out_f32);
    } else if (ext == ".heic" || ext == ".heif") {
        if (!extract_heic_depth_f32(path, /*apply_exif_orientation=*/false, out_w, out_h, out_f32)) {
            throw std::runtime_error("Failed to extract embedded HEIC depth from: " + path);
        }
        if (override_scale > 0.0f) {
            const float inv = 1.0f / override_scale;
            for (float& v : out_f32) v = sanitize_depth(v * inv);
        }
    } else if (ext == ".npy") {
        decode_depth_npy(path, override_scale, json_unit_scale, json_depth_scale, out_w, out_h, out_f32);
    } else if (ext == ".pfm") {
        decode_depth_pfm(path, override_scale, out_w, out_h, out_f32);
    } else {
        decode_depth_imageio_raw(path, override_scale, json_unit_scale, json_depth_scale, out_w, out_h, out_f32);
    }
}

void resample_depth_f32(
    const float* src, uint32_t sw, uint32_t sh,
    uint32_t dw, uint32_t dh,
    std::vector<float>& dst) {
    dst.assign(size_t(dw) * dh, 0.0f);
    if (sw == dw && sh == dh) {
        std::memcpy(dst.data(), src, size_t(dw) * dh * sizeof(float));
        return;
    }
    const double scale_x = double(sw) / double(dw);
    const double scale_y = double(sh) / double(dh);
    for (uint32_t dy = 0; dy < dh; ++dy) {
        const double sy0 = double(dy) * scale_y;
        const double sy1 = double(dy + 1u) * scale_y;
        const uint32_t y0 = static_cast<uint32_t>(std::clamp(std::floor(sy0), 0.0, double(sh - 1u)));
        const uint32_t y1 = static_cast<uint32_t>(std::clamp(std::floor(std::max(sy0, sy1 - 1.0e-12)), 0.0, double(sh - 1u)));
        const uint32_t ny = static_cast<uint32_t>(std::clamp(std::lround((double(dy) + 0.5) * scale_y - 0.5), 0l, long(sh - 1u)));
        for (uint32_t dx = 0; dx < dw; ++dx) {
            const double sx0 = double(dx) * scale_x;
            const double sx1 = double(dx + 1u) * scale_x;
            const uint32_t x0 = static_cast<uint32_t>(std::clamp(std::floor(sx0), 0.0, double(sw - 1u)));
            const uint32_t x1 = static_cast<uint32_t>(std::clamp(std::floor(std::max(sx0, sx1 - 1.0e-12)), 0.0, double(sw - 1u)));
            const uint32_t nx = static_cast<uint32_t>(std::clamp(std::lround((double(dx) + 0.5) * scale_x - 0.5), 0l, long(sw - 1u)));

            bool all_valid = true;
            float min_d = std::numeric_limits<float>::max();
            float max_d = 0.0f;
            double sum_w = 0.0, sum_d = 0.0;
            for (uint32_t sy = y0; sy <= y1; ++sy) {
                const double wy = (dw <= sw || dh <= sh)
                    ? std::max(0.0, std::min(sy1, double(sy + 1u)) - std::max(sy0, double(sy)))
                    : 1.0;
                if (wy <= 0.0) continue;
                for (uint32_t sx = x0; sx <= x1; ++sx) {
                    const double wx = (dw <= sw || dh <= sh)
                        ? std::max(0.0, std::min(sx1, double(sx + 1u)) - std::max(sx0, double(sx)))
                        : 1.0;
                    const double w = wx * wy;
                    if (w <= 0.0) continue;
                    const float d = src[size_t(sy) * sw + sx];
                    if (!(d > 0.0f)) { all_valid = false; break; }
                    min_d = std::min(min_d, d);
                    max_d = std::max(max_d, d);
                    sum_w += w;
                    sum_d += w * double(d);
                }
                if (!all_valid) break;
            }
            if (all_valid && sum_w > 0.0 && max_d <= 1.15f * min_d) {
                dst[size_t(dy) * dw + dx] = static_cast<float>(sum_d / sum_w);
            } else {
                const float nd = src[size_t(ny) * sw + nx];
                dst[size_t(dy) * dw + dx] = (nd > 0.0f) ? nd : 0.0f;
            }
        }
    }
}

void distort_normalized(int model_id, const std::array<double, 8>& d, double x, double y, double& xd, double& yd);

void undistort_depth_f32(
    const float* src, uint32_t W, uint32_t H,
    int model_id, double fx, double fy, double cx, double cy,
    const std::array<double, 8>& dist_params,
    std::vector<float>& out_f32) {
    out_f32.assign(size_t(W) * H, 0.0f);
    const double out_cx = 0.5 * double(W - 1u);
    const double out_cy = 0.5 * double(H - 1u);
    for (uint32_t v = 0; v < H; ++v) {
        const double y = (double(v) - out_cy) / fy;
        for (uint32_t u = 0; u < W; ++u) {
            const double x = (double(u) - out_cx) / fx;
            double xd = 0.0, yd = 0.0;
            distort_normalized(model_id, dist_params, x, y, xd, yd);
            const double us = fx * xd + cx;
            const double vs = fy * yd + cy;
            if (!(us >= 0.0 && us <= double(W - 1u) && vs >= 0.0 && vs <= double(H - 1u))) continue;
            const int x0 = static_cast<int>(std::floor(us));
            const int y0 = static_cast<int>(std::floor(vs));
            const int x1 = std::min(x0 + 1, int(W - 1u));
            const int y1 = std::min(y0 + 1, int(H - 1u));
            const float d00 = src[size_t(y0) * W + x0];
            const float d01 = src[size_t(y0) * W + x1];
            const float d10 = src[size_t(y1) * W + x0];
            const float d11 = src[size_t(y1) * W + x1];
            if (!(d00 > 0.0f && d01 > 0.0f && d10 > 0.0f && d11 > 0.0f)) continue;
            const float min_d = std::min({d00, d01, d10, d11});
            const float max_d = std::max({d00, d01, d10, d11});
            if (max_d > 1.15f * min_d) continue;
            const double wx = us - double(x0);
            const double wy = vs - double(y0);
            const double val = (1.0 - wx) * (1.0 - wy) * d00 + wx * (1.0 - wy) * d01
                             + (1.0 - wx) * wy * d10 + wx * wy * d11;
            out_f32[size_t(v) * W + u] = static_cast<float>(val);
        }
    }
}

void downsample_2x_depth(
    const float* src, uint32_t sw, uint32_t sh,
    MetalContext& ctx, MetalBuffer& dst_buf, uint32_t dw, uint32_t dh) {
    const size_t d_plane = size_t(dw) * dh;
    dst_buf.resize(ctx.mtl_device(), d_plane * sizeof(float));
    float* dst = dst_buf.data_as<float>();
    bool src_any = false;
    uint32_t dst_valid = 0u;
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t sy0 = std::min(sh - 1u, y * 2u);
        const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
        for (uint32_t x = 0; x < dw; ++x) {
            const uint32_t sx0 = std::min(sw - 1u, x * 2u);
            const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
            const float d[4] = {
                src[size_t(sy0) * sw + sx0], src[size_t(sy0) * sw + sx1],
                src[size_t(sy1) * sw + sx0], src[size_t(sy1) * sw + sx1],
            };
            bool all_ok = true;
            float min_d = std::numeric_limits<float>::max(), max_d = 0.0f, sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                if (d[k] > 0.0f) {
                    src_any = true;
                    min_d = std::min(min_d, d[k]);
                    max_d = std::max(max_d, d[k]);
                    sum += d[k];
                } else {
                    all_ok = false;
                }
            }
            if (all_ok && max_d <= 1.15f * min_d) {
                dst[size_t(y) * dw + x] = 0.25f * sum;
                ++dst_valid;
            } else {
                dst[size_t(y) * dw + x] = 0.0f;
            }
        }
    }
    if (dst_valid == 0u && src_any) {
        for (uint32_t y = 0; y < dh; ++y) {
            const uint32_t sy0 = std::min(sh - 1u, y * 2u);
            const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
            for (uint32_t x = 0; x < dw; ++x) {
                const uint32_t sx0 = std::min(sw - 1u, x * 2u);
                const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
                const float d[4] = {
                    src[size_t(sy0) * sw + sx0], src[size_t(sy0) * sw + sx1],
                    src[size_t(sy1) * sw + sx0], src[size_t(sy1) * sw + sx1],
                };
                float chosen = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    if (d[k] > 0.0f) { chosen = d[k]; break; }
                }
                dst[size_t(y) * dw + x] = chosen;
            }
        }
    }
}

struct GpuImagePrepScratch {
    MetalBuffer dummy;
    MetalBuffer rgba;
    MetalBuffer ext_mask;
    MetalBuffer tmp_chw;
    MetalBuffer tmp_mask;
    MetalBuffer tmp_depth;
    MetalBuffer counters;  // 4 x uint32

    void ensure_base(void* dev) {
        if (!dummy.valid()) dummy.resize(dev, 16u);
        if (!counters.valid()) counters.resize(dev, 16u);
    }
};

static inline void reset_counters(MetalBuffer& counters) {
    std::memset(counters.data(), 0, 16u);
}

static inline void fill_undistort_uniforms(
    ImageUndistortUniforms& u,
    uint32_t W, uint32_t H,
    int model_id, uint32_t flags,
    double fx, double fy, double cx, double cy,
    const std::array<double, 8>& dist_params) {
    std::memset(&u, 0, sizeof(u));
    u.width = W;
    u.height = H;
    u.model_id = model_id;
    u.flags = flags;
    u.fx = static_cast<float>(fx);
    u.fy = static_cast<float>(fy);
    u.cx = static_cast<float>(cx);
    u.cy = static_cast<float>(cy);
    u.out_cx = static_cast<float>(0.5 * double(W - 1u));
    u.out_cy = static_cast<float>(0.5 * double(H - 1u));
    for (int i = 0; i < 8; ++i) u.d[i] = static_cast<float>(dist_params[i]);
}

static bool gpu_image_prep_available(MetalContext& ctx, bool use_gpu) {
    return use_gpu && ctx.mtl_library() != nullptr && ctx.mtl_device() != nullptr;
}

static void gpu_undistort_depth_f32(
    MetalContext& ctx,
    const float* src, uint32_t W, uint32_t H,
    int model_id, double fx, double fy, double cx, double cy,
    const std::array<double, 8>& dist_params,
    const uint8_t* final_mask_u8,
    MetalBuffer& out_depth) {
    GpuImagePrepScratch sc;
    void* dev = ctx.mtl_device();
    sc.ensure_base(dev);
    const size_t plane = size_t(W) * H;
    sc.tmp_depth.upload(dev, src, plane * sizeof(float));
    uint32_t flags = 0u;
    BufferBinding mask_bind = sc.dummy.binding();
    if (final_mask_u8 != nullptr) {
        sc.ext_mask.upload(dev, final_mask_u8, plane);
        mask_bind = sc.ext_mask.binding();
        flags |= 2u;
    }
    out_depth.resize(dev, plane * sizeof(float));
    ImageUndistortUniforms u{};
    fill_undistort_uniforms(u, W, H, model_id, flags, fx, fy, cx, cy, dist_params);
    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(
        enc, "image_prep_undistort_depth",
        {sc.tmp_depth.binding(), mask_bind, out_depth.binding()},
        {{&u, sizeof(u)}},
        W, H, 1u, 16u, 16u, 1u);
    ctx.end_compute_encoder(enc);
    ctx.commit_and_wait(cb);
}

static void gpu_downsample_2x_depth(
    MetalContext& ctx,
    const MetalBuffer& src_buf, uint32_t sw, uint32_t sh,
    MetalBuffer& dst_buf, uint32_t dw, uint32_t dh) {
    GpuImagePrepScratch sc;
    void* dev = ctx.mtl_device();
    sc.ensure_base(dev);
    dst_buf.resize(dev, size_t(dw) * dh * sizeof(float));
    reset_counters(sc.counters);
    ImageDownsampleUniforms u{};
    u.sw = sw; u.sh = sh; u.dw = dw; u.dh = dh; u.flags = 0u;
    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(
        enc, "image_prep_downsample_2x_depth",
        {src_buf.binding(), dst_buf.binding(), sc.counters.binding()},
        {{&u, sizeof(u)}},
        dw, dh, 1u, 16u, 16u, 1u);
    ctx.end_compute_encoder(enc);
    ctx.commit_and_wait(cb);
    const uint32_t* cnt = sc.counters.data_as<uint32_t>();
    if (cnt[0] == 0u && cnt[1] > 0u) {
        u.flags = 2u;
        void* cb2 = ctx.begin_command_buffer();
        void* enc2 = ctx.begin_compute_encoder(cb2);
        ctx.encode_compute(
            enc2, "image_prep_downsample_2x_depth",
            {src_buf.binding(), dst_buf.binding(), sc.counters.binding()},
            {{&u, sizeof(u)}},
            dw, dh, 1u, 16u, 16u, 1u);
        ctx.end_compute_encoder(enc2);
        ctx.commit_and_wait(cb2);
    }
}

static void gpu_downsample_2x_rgb_mask(
    MetalContext& ctx,
    const MetalBuffer& src_chw, const MetalBuffer* src_mask,
    uint32_t sw, uint32_t sh, uint32_t src_valid,
    MetalBuffer& dst_chw, uint32_t& dw, uint32_t& dh,
    MetalBuffer* dst_mask, uint32_t* out_valid) {
    GpuImagePrepScratch sc;
    void* dev = ctx.mtl_device();
    sc.ensure_base(dev);
    dw = std::max(1u, sw / 2u);
    dh = std::max(1u, sh / 2u);
    const size_t d_plane = size_t(dw) * dh;
    dst_chw.resize(dev, d_plane * 3u);
    const bool has_mask = (src_mask != nullptr && dst_mask != nullptr);
    if (has_mask) dst_mask->resize(dev, d_plane);
    reset_counters(sc.counters);
    ImageDownsampleUniforms u{};
    u.sw = sw; u.sh = sh; u.dw = dw; u.dh = dh; u.flags = has_mask ? 1u : 0u;
    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(
        enc, "image_prep_downsample_2x_rgb_mask",
        {src_chw.binding(), has_mask ? src_mask->binding() : sc.dummy.binding(),
         dst_chw.binding(), has_mask ? dst_mask->binding() : sc.dummy.binding(),
         sc.counters.binding()},
        {{&u, sizeof(u)}},
        dw, dh, 1u, 16u, 16u, 1u);
    ctx.end_compute_encoder(enc);
    ctx.commit_and_wait(cb);
    uint32_t valid = sc.counters.data_as<uint32_t>()[0];
    if (has_mask && valid == 0u && src_valid > 0u) {
        reset_counters(sc.counters);
        u.flags = 3u;
        void* cb2 = ctx.begin_command_buffer();
        void* enc2 = ctx.begin_compute_encoder(cb2);
        ctx.encode_compute(
            enc2, "image_prep_downsample_2x_rgb_mask",
            {src_chw.binding(), src_mask->binding(),
             dst_chw.binding(), dst_mask->binding(),
             sc.counters.binding()},
            {{&u, sizeof(u)}},
            dw, dh, 1u, 16u, 16u, 1u);
        ctx.end_compute_encoder(enc2);
        ctx.commit_and_wait(cb2);
        valid = sc.counters.data_as<uint32_t>()[0];
    }
    if (out_valid) *out_valid = has_mask ? valid : static_cast<uint32_t>(d_plane);
}

static void gpu_undistort_image_and_mask(
    MetalContext& ctx,
    const MetalBuffer& src_chw,
    const MetalBuffer* src_mask,
    uint32_t W, uint32_t H,
    int model_id,
    double fx, double fy, double cx, double cy,
    const std::array<double, 8>& dist_params,
    MetalBuffer& out_img,
    MetalBuffer& out_mask,
    bool& out_has_mask,
    uint32_t& out_valid_pixels) {
    GpuImagePrepScratch sc;
    void* dev = ctx.mtl_device();
    sc.ensure_base(dev);
    const size_t plane = size_t(W) * H;
    out_img.resize(dev, plane * 3u);
    out_mask.resize(dev, plane);
    reset_counters(sc.counters);
    const bool has_src_mask = (src_mask != nullptr && src_mask->valid());
    ImageUndistortUniforms u{};
    fill_undistort_uniforms(u, W, H, model_id, has_src_mask ? 1u : 0u, fx, fy, cx, cy, dist_params);
    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(
        enc, "image_prep_undistort_rgb_mask",
        {src_chw.binding(), has_src_mask ? src_mask->binding() : sc.dummy.binding(),
         out_img.binding(), out_mask.binding(), sc.counters.binding()},
        {{&u, sizeof(u)}},
        W, H, 1u, 16u, 16u, 1u);
    ctx.end_compute_encoder(enc);
    ctx.commit_and_wait(cb);
    const uint32_t* cnt = sc.counters.data_as<uint32_t>();
    const uint32_t valid = cnt[0];
    const uint32_t oob = cnt[1];
    if (has_src_mask || oob > 0u) {
        out_has_mask = true;
        out_valid_pixels = valid;
    } else {
        out_mask = MetalBuffer{};
        out_has_mask = false;
        out_valid_pixels = static_cast<uint32_t>(plane);
    }
}

void decode_and_align_depth(
    MetalContext& ctx,
    const std::string& depth_path,
    float override_scale, float json_unit_scale, float json_depth_scale,
    uint32_t W, uint32_t H,
    bool needs_undistort, int model_id,
    uint32_t raw_w, uint32_t raw_h,
    double raw_fx, double raw_fy, double raw_cx, double raw_cy,
    const std::array<double, 8>& dist_params,
    const uint8_t* final_mask_u8,
    MetalBuffer& out_depth,
    bool& out_has_depth,
    uint32_t raw_depth_w = 0u,
    uint32_t raw_depth_h = 0u,
    const std::string& depth_conf_path = "",
    bool use_gpu = true) {
    if (depth_path.empty()) {
        out_depth = MetalBuffer{};
        out_has_depth = false;
        return;
    }
    uint32_t dw_raw = 0u, dh_raw = 0u;
    std::vector<float> raw_d, res_d, final_d;
    decode_depth_raw_f32(depth_path, override_scale, json_unit_scale, json_depth_scale,
                         dw_raw, dh_raw, raw_d, raw_depth_w, raw_depth_h, depth_conf_path);
    resample_depth_f32(raw_d.data(), dw_raw, dh_raw, W, H, res_d);
    if (needs_undistort) {
        const double sx = double(W) / double(std::max(1u, raw_w));
        const double sy = double(H) / double(std::max(1u, raw_h));
        if (gpu_image_prep_available(ctx, use_gpu) && W > 0u && H > 0u) {
            gpu_undistort_depth_f32(ctx, res_d.data(), W, H, model_id,
                                    raw_fx * sx, raw_fy * sy, raw_cx * sx, raw_cy * sy,
                                    dist_params, final_mask_u8, out_depth);
            out_has_depth = true;
            return;
        }
        undistort_depth_f32(res_d.data(), W, H, model_id,
                            raw_fx * sx, raw_fy * sy, raw_cx * sx, raw_cy * sy,
                            dist_params, final_d);
    } else {
        final_d = std::move(res_d);
    }
    const size_t plane = size_t(W) * H;
    if (final_mask_u8 != nullptr) {
        for (size_t i = 0; i < plane; ++i) {
            if (final_mask_u8[i] == 0u) final_d[i] = 0.0f;
        }
    }
    out_depth.upload(ctx.mtl_device(), final_d.data(), plane * sizeof(float));
    out_has_depth = true;
}

void downsample_2x_box_chw(
    const uint8_t* src, uint32_t sw, uint32_t sh,
    MetalContext& ctx, MetalBuffer& dst_buf, uint32_t& dw, uint32_t& dh) {
    dw = std::max(1u, sw / 2u);
    dh = std::max(1u, sh / 2u);
    const size_t s_plane = static_cast<size_t>(sw) * sh;
    const size_t d_plane = static_cast<size_t>(dw) * dh;
    dst_buf.resize(ctx.mtl_device(), d_plane * 3u);
    uint8_t* dst = dst_buf.data_as<uint8_t>();
    for (uint32_t c = 0; c < 3u; ++c) {
        const uint8_t* sc = src + c * s_plane;
        uint8_t* dc = dst + c * d_plane;
        for (uint32_t y = 0; y < dh; ++y) {
            const uint32_t sy0 = std::min(sh - 1u, y * 2u);
            const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
            for (uint32_t x = 0; x < dw; ++x) {
                const uint32_t sx0 = std::min(sw - 1u, x * 2u);
                const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
                const uint32_t sum = uint32_t(sc[sy0 * sw + sx0]) + uint32_t(sc[sy0 * sw + sx1])
                                   + uint32_t(sc[sy1 * sw + sx0]) + uint32_t(sc[sy1 * sw + sx1]);
                dc[y * dw + x] = static_cast<uint8_t>((sum + 2u) >> 2u);
            }
        }
    }
}

void downsample_2x_box_chw_masked(
    const uint8_t* src, const uint8_t* src_mask, uint32_t sw, uint32_t sh,
    MetalContext& ctx, MetalBuffer& dst_buf, uint32_t& dw, uint32_t& dh) {
    dw = std::max(1u, sw / 2u);
    dh = std::max(1u, sh / 2u);
    const size_t s_plane = static_cast<size_t>(sw) * sh;
    const size_t d_plane = static_cast<size_t>(dw) * dh;
    dst_buf.resize(ctx.mtl_device(), d_plane * 3u);
    uint8_t* dst = dst_buf.data_as<uint8_t>();
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t sy0 = std::min(sh - 1u, y * 2u);
        const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
        for (uint32_t x = 0; x < dw; ++x) {
            const uint32_t sx0 = std::min(sw - 1u, x * 2u);
            const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
            const size_t idx[4] = {
                size_t(sy0) * sw + sx0, size_t(sy0) * sw + sx1,
                size_t(sy1) * sw + sx0, size_t(sy1) * sw + sx1,
            };
            uint32_t valid_cnt = 0u;
            for (int k = 0; k < 4; ++k) {
                if (src_mask[idx[k]] != 0u) ++valid_cnt;
            }
            const size_t dp = size_t(y) * dw + x;
            for (uint32_t c = 0; c < 3u; ++c) {
                if (valid_cnt == 0u) {
                    dst[c * d_plane + dp] = 0u;
                    continue;
                }
                const uint8_t* sc = src + c * s_plane;
                uint32_t sum = 0u;
                for (int k = 0; k < 4; ++k) {
                    if (src_mask[idx[k]] != 0u) sum += uint32_t(sc[idx[k]]);
                }
                dst[c * d_plane + dp] = static_cast<uint8_t>((sum + (valid_cnt >> 1u)) / valid_cnt);
            }
        }
    }
}

void downsample_2x_mask(
    const uint8_t* src, uint32_t sw, uint32_t sh, uint32_t src_valid,
    MetalContext& ctx, MetalBuffer& dst_buf, uint32_t dw, uint32_t dh, uint32_t& out_valid) {
    const size_t d_plane = static_cast<size_t>(dw) * dh;
    dst_buf.resize(ctx.mtl_device(), d_plane);
    uint8_t* dst = dst_buf.data_as<uint8_t>();
    uint32_t valid = 0u;
    // Conservative erosion: 255 iff all 4 children are 255.
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t sy0 = std::min(sh - 1u, y * 2u);
        const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
        for (uint32_t x = 0; x < dw; ++x) {
            const uint32_t sx0 = std::min(sw - 1u, x * 2u);
            const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
            const bool ok = (src[sy0 * sw + sx0] != 0u) && (src[sy0 * sw + sx1] != 0u) &&
                            (src[sy1 * sw + sx0] != 0u) && (src[sy1 * sw + sx1] != 0u);
            dst[y * dw + x] = ok ? 255u : 0u;
            if (ok) ++valid;
        }
    }
    // Fallback to dilation (any child valid) only if conservative erosion wiped out a non-empty mask.
    if (valid == 0u && src_valid > 0u) {
        for (uint32_t y = 0; y < dh; ++y) {
            const uint32_t sy0 = std::min(sh - 1u, y * 2u);
            const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
            for (uint32_t x = 0; x < dw; ++x) {
                const uint32_t sx0 = std::min(sw - 1u, x * 2u);
                const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
                const bool ok = (src[sy0 * sw + sx0] != 0u) || (src[sy0 * sw + sx1] != 0u) ||
                                (src[sy1 * sw + sx0] != 0u) || (src[sy1 * sw + sx1] != 0u);
                dst[y * dw + x] = ok ? 255u : 0u;
                if (ok) ++valid;
            }
        }
    }
    out_valid = valid;
}

void decode_external_mask_u8(const std::string& path, uint32_t target_w, uint32_t target_h, std::vector<uint8_t>& out_gray) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) throw std::runtime_error("ImageIO failed to open mask: " + path);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("ImageIO failed to decode mask: " + path);

        out_gray.assign(static_cast<size_t>(target_w) * target_h, 0u);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGContextRef gc = CGBitmapContextCreate(
            out_gray.data(), target_w, target_h, 8, target_w, cs,
            static_cast<CGBitmapInfo>(kCGImageAlphaNone));
        CGColorSpaceRelease(cs);
        if (!gc) {
            CGImageRelease(img);
            throw std::runtime_error("Failed to create grayscale CGContext for mask: " + path);
        }
        CGContextSetInterpolationQuality(gc, kCGInterpolationHigh);
        CGContextDrawImage(gc, CGRectMake(0, 0, target_w, target_h), img);
        CGContextRelease(gc);
        CGImageRelease(img);
    }
}

void distort_normalized(int model_id, const std::array<double, 8>& d, double x, double y, double& xd, double& yd) {
    const double k1 = d[0], k2 = d[1], p1 = d[2], p2 = d[3];
    const double k3 = d[4], k4 = d[5], k5 = d[6], k6 = d[7];
    if (model_id == 2) {
        const double r2 = x * x + y * y;
        const double rad = 1.0 + k1 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 3) {
        const double r2 = x * x + y * y;
        const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 4) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double rad = 1.0 + k1 * r2 + k2 * r4;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (model_id == 6) {
        // FULL_OPENCV: rational radial model (k1..k6) + tangential (p1, p2).
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
        if (std::fabs(denom) < 1.0e-6) {
            xd = 1.0e9;
            yd = 1.0e9;
            return;
        }
        const double rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (model_id == 5 || model_id == 8 || model_id == 9) {
        // Equidistant fisheye: OPENCV_FISHEYE (5: k1..k4), SIMPLE_RADIAL_FISHEYE (8: k1), RADIAL_FISHEYE (9: k1,k2).
        const double r = std::sqrt(x * x + y * y);
        if (r < 1.0e-8) {
            xd = x;
            yd = y;
        } else {
            const double th = std::atan(r);
            const double th2 = th * th;
            const double th4 = th2 * th2;
            double poly = 1.0 + k1 * th2;
            if (model_id == 9) {
                poly += k2 * th4;
            } else if (model_id == 5) {
                const double th6 = th4 * th2;
                const double th8 = th4 * th4;
                poly += k2 * th4 + p1 * th6 + p2 * th8;
            }
            const double s = (th * poly) / r;
            xd = x * s;
            yd = y * s;
        }
    } else {
        xd = x;
        yd = y;
    }
}

void undistort_image_and_mask(
    const uint8_t* src_rgb_chw,
    const uint8_t* src_mask,  // nullable
    uint32_t W, uint32_t H,
    int model_id,
    double fx, double fy, double cx, double cy,
    const std::array<double, 8>& dist_params,
    MetalContext& ctx,
    MetalBuffer& out_img,
    MetalBuffer& out_mask,
    bool& out_has_mask,
    uint32_t& out_valid_pixels) {
    const size_t plane = static_cast<size_t>(W) * H;
    out_img.resize(ctx.mtl_device(), plane * 3u);
    uint8_t* dst = out_img.data_as<uint8_t>();

    std::vector<uint8_t> tmp_mask(plane, 0u);
    const double out_cx = 0.5 * double(W - 1u);
    const double out_cy = 0.5 * double(H - 1u);
    size_t oob_count = 0;
    uint32_t valid = 0u;

    for (uint32_t v = 0; v < H; ++v) {
        const double y = (double(v) - out_cy) / fy;
        for (uint32_t u = 0; u < W; ++u) {
            const double x = (double(u) - out_cx) / fx;
            double xd = 0.0, yd = 0.0;
            distort_normalized(model_id, dist_params, x, y, xd, yd);
            const double us = fx * xd + cx;
            const double vs = fy * yd + cy;
            const size_t p = size_t(v) * W + u;
            if (!(us >= 0.0 && us <= double(W - 1u) && vs >= 0.0 && vs <= double(H - 1u))) {
                dst[p] = 0u;
                dst[plane + p] = 0u;
                dst[2u * plane + p] = 0u;
                tmp_mask[p] = 0u;
                ++oob_count;
                continue;
            }
            const int x0 = static_cast<int>(std::floor(us));
            const int y0 = static_cast<int>(std::floor(vs));
            const int x1 = std::min(x0 + 1, int(W - 1u));
            const int y1 = std::min(y0 + 1, int(H - 1u));
            const double wx = us - double(x0);
            const double wy = vs - double(y0);
            const double w00 = (1.0 - wx) * (1.0 - wy);
            const double w01 = wx * (1.0 - wy);
            const double w10 = (1.0 - wx) * wy;
            const double w11 = wx * wy;
            const size_t i00 = size_t(y0) * W + x0;
            const size_t i01 = size_t(y0) * W + x1;
            const size_t i10 = size_t(y1) * W + x0;
            const size_t i11 = size_t(y1) * W + x1;

            for (size_t c = 0; c < 3u; ++c) {
                const uint8_t* sc = src_rgb_chw + c * plane;
                const double val = w00 * sc[i00] + w01 * sc[i01] + w10 * sc[i10] + w11 * sc[i11];
                dst[c * plane + p] = static_cast<uint8_t>(std::clamp(std::lround(val), 0l, 255l));
            }
            bool ok = true;
            if (src_mask) {
                ok = (src_mask[i00] != 0u) && (src_mask[i01] != 0u) &&
                     (src_mask[i10] != 0u) && (src_mask[i11] != 0u);
            }
            tmp_mask[p] = ok ? 255u : 0u;
            if (ok) ++valid;
        }
    }

    if (src_mask != nullptr || oob_count > 0u) {
        out_mask.resize(ctx.mtl_device(), plane);
        std::memcpy(out_mask.data(), tmp_mask.data(), plane);
        out_has_mask = true;
        out_valid_pixels = valid;
    } else {
        out_mask = MetalBuffer{};
        out_has_mask = false;
        out_valid_pixels = static_cast<uint32_t>(plane);
    }
}

void compute_target_dims(uint32_t raw_w, uint32_t raw_h, int resolution_arg, bool keep_native,
                         uint32_t& req_w, uint32_t& req_h) {
    req_w = raw_w;
    req_h = raw_h;
    if (keep_native) return;
    if (resolution_arg == 2 || resolution_arg == 4 || resolution_arg == 8) {
        req_w = std::max(1u, raw_w / static_cast<uint32_t>(resolution_arg));
        req_h = std::max(1u, raw_h / static_cast<uint32_t>(resolution_arg));
    } else if (resolution_arg > 1) {
        const double scale = double(raw_w) / double(resolution_arg);
        req_w = static_cast<uint32_t>(resolution_arg);
        req_h = std::max(1u, static_cast<uint32_t>(std::lround(double(raw_h) / scale)));
    } else if (resolution_arg == -1 && req_w > 1600u) {
        const double scale = double(req_w) / 1600.0;
        req_w = 1600u;
        req_h = std::max(1u, static_cast<uint32_t>(std::lround(double(req_h) / scale)));
    }
}

bool has_nonzero_distortion(const std::array<double, 8>& d) {
    for (double v : d) {
        if (std::fabs(v) > 1.0e-5) return true;
    }
    return false;
}

bool has_offcenter_principal_point(uint32_t raw_w, uint32_t raw_h, double raw_cx, double raw_cy) {
    return std::fabs(raw_cx - 0.5 * double(std::max(1u, raw_w) - 1u)) > 1.0 ||
           std::fabs(raw_cy - 0.5 * double(std::max(1u, raw_h) - 1u)) > 1.0;
}

void resample_rgb_and_mask_masked(
    const uint8_t* src_rgb_chw,
    const uint8_t* src_mask,
    uint32_t sw, uint32_t sh,
    uint32_t dw, uint32_t dh,
    std::vector<uint8_t>& out_rgb_chw,
    std::vector<uint8_t>& out_mask) {
    const size_t s_plane = static_cast<size_t>(sw) * sh;
    const size_t d_plane = static_cast<size_t>(dw) * dh;
    out_rgb_chw.assign(d_plane * 3u, 0u);
    out_mask.assign(d_plane, 0u);

    uint32_t src_valid = 0u;
    for (size_t i = 0; i < s_plane; ++i) {
        if (src_mask[i] != 0u) ++src_valid;
    }

    const bool area_x = (dw <= sw);
    const bool area_y = (dh <= sh);
    const double scale_x = double(sw) / double(dw);
    const double scale_y = double(sh) / double(dh);

    auto compute_taps = [](uint32_t d, uint32_t s_len, double scale, bool use_area,
                           uint32_t& i0, uint32_t& i1, double& w_lin0, double& w_lin1,
                           double& s0, double& s1) {
        if (use_area) {
            s0 = double(d) * scale;
            s1 = double(d + 1u) * scale;
            i0 = static_cast<uint32_t>(std::clamp(std::floor(s0), 0.0, double(s_len - 1u)));
            i1 = static_cast<uint32_t>(std::clamp(std::floor(std::max(s0, s1 - 1.0e-12)), 0.0, double(s_len - 1u)));
            w_lin0 = w_lin1 = 0.0;
        } else {
            const double center = (double(d) + 0.5) * scale - 0.5;
            const double clamped = std::clamp(center, 0.0, double(s_len - 1u));
            i0 = static_cast<uint32_t>(std::floor(clamped));
            i1 = std::min(i0 + 1u, s_len - 1u);
            w_lin1 = clamped - double(i0);
            w_lin0 = 1.0 - w_lin1;
            s0 = s1 = 0.0;
        }
    };

    std::vector<float> valid_frac(d_plane, 0.0f);
    uint32_t dst_valid = 0u;

    for (uint32_t dy = 0; dy < dh; ++dy) {
        uint32_t y0 = 0, y1 = 0;
        double wy_lin0 = 0.0, wy_lin1 = 0.0, sy0 = 0.0, sy1 = 0.0;
        compute_taps(dy, sh, scale_y, area_y, y0, y1, wy_lin0, wy_lin1, sy0, sy1);
        for (uint32_t dx = 0; dx < dw; ++dx) {
            uint32_t x0 = 0, x1 = 0;
            double wx_lin0 = 0.0, wx_lin1 = 0.0, sx0 = 0.0, sx1 = 0.0;
            compute_taps(dx, sw, scale_x, area_x, x0, x1, wx_lin0, wx_lin1, sx0, sx1);

            double total_w = 0.0;
            double valid_w = 0.0;
            double sum_c[3] = {0.0, 0.0, 0.0};

            for (uint32_t sy = y0; sy <= y1; ++sy) {
                const double wy = area_y
                    ? std::max(0.0, std::min(sy1, double(sy + 1u)) - std::max(sy0, double(sy)))
                    : ((sy == y0) ? wy_lin0 : wy_lin1);
                if (wy <= 0.0) continue;
                const size_t row = size_t(sy) * sw;
                for (uint32_t sx = x0; sx <= x1; ++sx) {
                    const double wx = area_x
                        ? std::max(0.0, std::min(sx1, double(sx + 1u)) - std::max(sx0, double(sx)))
                        : ((sx == x0) ? wx_lin0 : wx_lin1);
                    const double w = wx * wy;
                    if (w <= 0.0) continue;
                    total_w += w;
                    const size_t sp = row + sx;
                    if (src_mask[sp] != 0u) {
                        valid_w += w;
                        sum_c[0] += w * double(src_rgb_chw[sp]);
                        sum_c[1] += w * double(src_rgb_chw[s_plane + sp]);
                        sum_c[2] += w * double(src_rgb_chw[2u * s_plane + sp]);
                    }
                }
            }

            const size_t dp = size_t(dy) * dw + dx;
            if (valid_w > 0.0) {
                const double inv_w = 1.0 / valid_w;
                for (uint32_t c = 0; c < 3u; ++c) {
                    out_rgb_chw[c * d_plane + dp] = static_cast<uint8_t>(std::clamp(std::lround(sum_c[c] * inv_w), 0l, 255l));
                }
                const double frac = (total_w > 0.0) ? (valid_w / total_w) : 0.0;
                valid_frac[dp] = static_cast<float>(frac);
                if (frac > 0.5) {
                    out_mask[dp] = 255u;
                    ++dst_valid;
                }
            }
        }
    }

    // Preserve non-empty thin masks if majority thresholding wiped every pixel.
    if (dst_valid == 0u && src_valid > 0u) {
        for (size_t dp = 0; dp < d_plane; ++dp) {
            if (valid_frac[dp] > 0.0f) out_mask[dp] = 255u;
        }
    }
}

void build_view_mips_and_maybe_release(
    MetalContext& ctx,
    ColmapView& tv,
    bool build_mips,
    size_t image_cache_mb,
    bool use_gpu = true) {
    if (build_mips) {
        if (gpu_image_prep_available(ctx, use_gpu) && tv.width > 0u && tv.height > 0u) {
            if (tv.has_mask) {
                gpu_downsample_2x_rgb_mask(ctx, tv.image_chw, &tv.mask_chw,
                                           tv.width, tv.height, tv.valid_pixels,
                                           tv.image_chw_half, tv.width_half, tv.height_half,
                                           &tv.mask_chw_half, &tv.valid_pixels_half);
                gpu_downsample_2x_rgb_mask(ctx, tv.image_chw_half, &tv.mask_chw_half,
                                           tv.width_half, tv.height_half, tv.valid_pixels_half,
                                           tv.image_chw_quarter, tv.width_quarter, tv.height_quarter,
                                           &tv.mask_chw_quarter, &tv.valid_pixels_quarter);
            } else {
                gpu_downsample_2x_rgb_mask(ctx, tv.image_chw, nullptr,
                                           tv.width, tv.height, tv.width * tv.height,
                                           tv.image_chw_half, tv.width_half, tv.height_half,
                                           nullptr, &tv.valid_pixels_half);
                gpu_downsample_2x_rgb_mask(ctx, tv.image_chw_half, nullptr,
                                           tv.width_half, tv.height_half, tv.valid_pixels_half,
                                           tv.image_chw_quarter, tv.width_quarter, tv.height_quarter,
                                           nullptr, &tv.valid_pixels_quarter);
            }
            if (tv.has_depth) {
                gpu_downsample_2x_depth(ctx, tv.depth_f32, tv.width, tv.height,
                                        tv.depth_f32_half, tv.width_half, tv.height_half);
                gpu_downsample_2x_depth(ctx, tv.depth_f32_half, tv.width_half, tv.height_half,
                                        tv.depth_f32_quarter, tv.width_quarter, tv.height_quarter);
            }
        } else {
            if (tv.has_mask) {
                downsample_2x_box_chw_masked(tv.image_chw.data_as<uint8_t>(), tv.mask_chw.data_as<uint8_t>(),
                                             tv.width, tv.height,
                                             ctx, tv.image_chw_half, tv.width_half, tv.height_half);
                downsample_2x_mask(tv.mask_chw.data_as<uint8_t>(), tv.width, tv.height, tv.valid_pixels,
                                   ctx, tv.mask_chw_half, tv.width_half, tv.height_half, tv.valid_pixels_half);
                downsample_2x_box_chw_masked(tv.image_chw_half.data_as<uint8_t>(), tv.mask_chw_half.data_as<uint8_t>(),
                                             tv.width_half, tv.height_half,
                                             ctx, tv.image_chw_quarter, tv.width_quarter, tv.height_quarter);
                downsample_2x_mask(tv.mask_chw_half.data_as<uint8_t>(), tv.width_half, tv.height_half, tv.valid_pixels_half,
                                   ctx, tv.mask_chw_quarter, tv.width_quarter, tv.height_quarter, tv.valid_pixels_quarter);
            } else {
                downsample_2x_box_chw(tv.image_chw.data_as<uint8_t>(), tv.width, tv.height,
                                      ctx, tv.image_chw_half, tv.width_half, tv.height_half);
                downsample_2x_box_chw(tv.image_chw_half.data_as<uint8_t>(), tv.width_half, tv.height_half,
                                      ctx, tv.image_chw_quarter, tv.width_quarter, tv.height_quarter);
                tv.valid_pixels_half = tv.width_half * tv.height_half;
                tv.valid_pixels_quarter = tv.width_quarter * tv.height_quarter;
            }
            if (tv.has_depth) {
                downsample_2x_depth(tv.depth_f32.data_as<float>(), tv.width, tv.height,
                                    ctx, tv.depth_f32_half, tv.width_half, tv.height_half);
                downsample_2x_depth(tv.depth_f32_half.data_as<float>(), tv.width_half, tv.height_half,
                                    ctx, tv.depth_f32_quarter, tv.width_quarter, tv.height_quarter);
            }
        }
    }
    if (image_cache_mb > 0) {
        tv.image_chw = MetalBuffer{};
        tv.mask_chw = MetalBuffer{};
        tv.depth_f32 = MetalBuffer{};
    }
}

void finalize_scene_extent(
    ColmapScene& scene,
    std::vector<ColmapView>&& train_in,
    std::vector<ColmapView>&& test_in) {
    scene.train_views = std::move(train_in);
    scene.test_views = std::move(test_in);

    if (!scene.train_views.empty()) {
        double mean[3] = {0, 0, 0};
        for (const auto& v : scene.train_views) {
            for (int k = 0; k < 3; ++k) mean[k] += v.position[k];
        }
        for (int k = 0; k < 3; ++k) mean[k] /= double(scene.train_views.size());
        double max_d = 0.0;
        for (const auto& v : scene.train_views) {
            const double dx = v.position[0] - mean[0];
            const double dy = v.position[1] - mean[1];
            const double dz = v.position[2] - mean[2];
            max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        scene.cameras_extent = (max_d > 0.0) ? (1.1 * max_d) : 1.0;
    }
}

void decode_raw_view(
    MetalContext& ctx,
    const std::string& image_path,
    const std::string& mask_path,
    uint32_t req_w, uint32_t req_h,
    bool keep_native_size,
    bool use_alpha_mask,
    bool invert_mask,
    bool needs_undistort,
    int dist_model_id,
    uint32_t raw_w, uint32_t raw_h,
    double raw_fx, double raw_fy, double raw_cx, double raw_cy,
    const std::array<double, 8>& dist_params,
    uint32_t& out_w, uint32_t& out_h,
    MetalBuffer& out_img,
    MetalBuffer& out_mask,
    bool& out_has_mask,
    uint32_t& out_valid_pixels,
    bool use_gpu = true) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:image_path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) throw std::runtime_error("ImageIO failed to open: " + image_path);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("ImageIO failed to decode: " + image_path);

        const uint32_t img_w = static_cast<uint32_t>(CGImageGetWidth(img));
        const uint32_t img_h = static_cast<uint32_t>(CGImageGetHeight(img));
        uint32_t W = keep_native_size ? img_w : req_w;
        uint32_t H = keep_native_size ? img_h : req_h;
        if (!keep_native_size && (W > img_w || H > img_h)) {
            if (W >= img_w && H >= img_h) {
                W = img_w;
                H = img_h;
            } else {
                const double s = std::min(double(img_w) / double(std::max(1u, W)),
                                          double(img_h) / double(std::max(1u, H)));
                W = std::max(1u, std::min(img_w, static_cast<uint32_t>(std::lround(double(W) * s))));
                H = std::max(1u, std::min(img_h, static_cast<uint32_t>(std::lround(double(H) * s))));
            }
        }
        out_w = W;
        out_h = H;

        // Decode at native resolution before resizing whenever any mask (external or alpha)
        // is combined with resampling, so ignored pixels never bleed into valid RGB targets.
        const bool mask_before_resize = (!mask_path.empty() || use_alpha_mask) && (img_w != W || img_h != H);
        const uint32_t dec_w = mask_before_resize ? img_w : W;
        const uint32_t dec_h = mask_before_resize ? img_h : H;

        std::vector<uint8_t> rgba(static_cast<size_t>(dec_w) * dec_h * 4u, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        const CGBitmapInfo alpha_info = use_alpha_mask
            ? static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)
            : static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast);
        CGContextRef gc = CGBitmapContextCreate(
            rgba.data(), dec_w, dec_h, 8, static_cast<size_t>(dec_w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | alpha_info);
        CGColorSpaceRelease(cs);
        if (!gc) {
            CGImageRelease(img);
            throw std::runtime_error("Failed to create CGContext for: " + image_path);
        }
        CGContextSetInterpolationQuality(gc, kCGInterpolationHigh);
        CGContextDrawImage(gc, CGRectMake(0, 0, dec_w, dec_h), img);
        CGContextRelease(gc);
        CGImageRelease(img);

        const size_t dec_plane = static_cast<size_t>(dec_w) * dec_h;
        const bool has_input_mask = (use_alpha_mask || !mask_path.empty());
        const bool can_gpu = gpu_image_prep_available(ctx, use_gpu) && W > 0u && H > 0u;

        // Fast Metal 4.1 path when no arbitrary CPU area-resample is needed before undistortion.
        if (can_gpu && !mask_before_resize) {
            GpuImagePrepScratch sc;
            void* dev = ctx.mtl_device();
            sc.ensure_base(dev);
            sc.rgba.upload(dev, rgba.data(), dec_plane * 4u);
            uint32_t flags = 0u;
            if (use_alpha_mask) flags |= 1u;
            if (!mask_path.empty()) {
                std::vector<uint8_t> ext_gray;
                decode_external_mask_u8(mask_path, dec_w, dec_h, ext_gray);
                sc.ext_mask.upload(dev, ext_gray.data(), dec_plane);
                flags |= 2u;
            }
            if (has_input_mask && invert_mask) flags |= 4u;
            if (has_input_mask) flags |= 8u;

            MetalBuffer& target_chw = needs_undistort ? sc.tmp_chw : out_img;
            MetalBuffer& target_mask = needs_undistort ? sc.tmp_mask : out_mask;
            target_chw.resize(dev, dec_plane * 3u);
            if (has_input_mask) target_mask.resize(dev, dec_plane);
            reset_counters(sc.counters);

            ImagePrepRGBAUniforms pu{};
            pu.width = W; pu.height = H; pu.flags = flags;

            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            ctx.encode_compute(
                enc, "image_prep_rgba_to_chw_mask",
                {sc.rgba.binding(),
                 (!mask_path.empty()) ? sc.ext_mask.binding() : sc.dummy.binding(),
                 target_chw.binding(),
                 has_input_mask ? target_mask.binding() : sc.dummy.binding(),
                 sc.counters.binding()},
                {{&pu, sizeof(pu)}},
                W, H, 1u, 16u, 16u, 1u);
            if (!needs_undistort) {
                ctx.end_compute_encoder(enc);
                ctx.commit_and_wait(cb);
                if (has_input_mask) {
                    out_has_mask = true;
                    out_valid_pixels = sc.counters.data_as<uint32_t>()[0];
                } else {
                    out_mask = MetalBuffer{};
                    out_has_mask = false;
                    out_valid_pixels = static_cast<uint32_t>(dec_plane);
                }
                return;
            }
            const double sx = double(W) / double(std::max(1u, raw_w));
            const double sy = double(H) / double(std::max(1u, raw_h));
            out_img.resize(dev, dec_plane * 3u);
            out_mask.resize(dev, dec_plane);
            std::memset(sc.counters.data(), 0, 16u);
            ImageUndistortUniforms uu{};
            fill_undistort_uniforms(uu, W, H, dist_model_id, has_input_mask ? 1u : 0u,
                                    raw_fx * sx, raw_fy * sy, raw_cx * sx, raw_cy * sy, dist_params);
            // Reset counters on GPU before undistort via inline blit or wait; simpler: commit pass 1, reset, pass 2.
            ctx.end_compute_encoder(enc);
            ctx.commit_and_wait(cb);
            reset_counters(sc.counters);
            void* cb2 = ctx.begin_command_buffer();
            void* enc2 = ctx.begin_compute_encoder(cb2);
            ctx.encode_compute(
                enc2, "image_prep_undistort_rgb_mask",
                {target_chw.binding(),
                 has_input_mask ? target_mask.binding() : sc.dummy.binding(),
                 out_img.binding(), out_mask.binding(), sc.counters.binding()},
                {{&uu, sizeof(uu)}},
                W, H, 1u, 16u, 16u, 1u);
            ctx.end_compute_encoder(enc2);
            ctx.commit_and_wait(cb2);
            const uint32_t* cnt = sc.counters.data_as<uint32_t>();
            if (has_input_mask || cnt[1] > 0u) {
                out_has_mask = true;
                out_valid_pixels = cnt[0];
            } else {
                out_mask = MetalBuffer{};
                out_has_mask = false;
                out_valid_pixels = static_cast<uint32_t>(dec_plane);
            }
            return;
        }

        std::vector<uint8_t> dec_rgb_chw(dec_plane * 3u, 0u);
        std::vector<uint8_t> dec_mask_u8;
        if (has_input_mask) {
            dec_mask_u8.assign(dec_plane, 255u);
        }

        if (use_alpha_mask) {
            for (size_t i = 0; i < dec_plane; ++i) {
                const uint32_t a = rgba[4u * i + 3u];
                uint32_t r = rgba[4u * i + 0u];
                uint32_t g = rgba[4u * i + 1u];
                uint32_t b = rgba[4u * i + 2u];
                if (a == 0u) {
                    r = g = b = 0u;
                } else if (a < 255u) {
                    r = std::min(255u, (r * 255u + (a >> 1u)) / a);
                    g = std::min(255u, (g * 255u + (a >> 1u)) / a);
                    b = std::min(255u, (b * 255u + (a >> 1u)) / a);
                }
                dec_rgb_chw[i] = static_cast<uint8_t>(r);
                dec_rgb_chw[dec_plane + i] = static_cast<uint8_t>(g);
                dec_rgb_chw[2u * dec_plane + i] = static_cast<uint8_t>(b);
                dec_mask_u8[i] = (a > 127u) ? 255u : 0u;
            }
        } else {
            for (size_t i = 0; i < dec_plane; ++i) {
                dec_rgb_chw[i] = rgba[4u * i + 0u];
                dec_rgb_chw[dec_plane + i] = rgba[4u * i + 1u];
                dec_rgb_chw[2u * dec_plane + i] = rgba[4u * i + 2u];
            }
        }

        if (!mask_path.empty()) {
            std::vector<uint8_t> ext_gray;
            decode_external_mask_u8(mask_path, dec_w, dec_h, ext_gray);
            for (size_t i = 0; i < dec_plane; ++i) {
                const bool ok = (ext_gray[i] > 127u);
                dec_mask_u8[i] = (dec_mask_u8[i] != 0u && ok) ? 255u : 0u;
            }
        }

        if (has_input_mask && invert_mask) {
            for (size_t i = 0; i < dec_plane; ++i) dec_mask_u8[i] = (dec_mask_u8[i] != 0u) ? 0u : 255u;
        }

        const size_t plane = static_cast<size_t>(W) * H;
        std::vector<uint8_t> rgb_chw;
        std::vector<uint8_t> mask_u8;
        if (mask_before_resize) {
            resample_rgb_and_mask_masked(dec_rgb_chw.data(), dec_mask_u8.data(),
                                         dec_w, dec_h, W, H, rgb_chw, mask_u8);
        } else {
            rgb_chw = std::move(dec_rgb_chw);
            mask_u8 = std::move(dec_mask_u8);
        }

        if (needs_undistort) {
            const double sx = double(W) / double(std::max(1u, raw_w));
            const double sy = double(H) / double(std::max(1u, raw_h));
            if (can_gpu) {
                MetalBuffer src_c, src_m;
                src_c.upload(ctx.mtl_device(), rgb_chw.data(), plane * 3u);
                if (has_input_mask) src_m.upload(ctx.mtl_device(), mask_u8.data(), plane);
                gpu_undistort_image_and_mask(
                    ctx, src_c, has_input_mask ? &src_m : nullptr,
                    W, H, dist_model_id,
                    raw_fx * sx, raw_fy * sy, raw_cx * sx, raw_cy * sy,
                    dist_params, out_img, out_mask, out_has_mask, out_valid_pixels);
                return;
            }
            undistort_image_and_mask(
                rgb_chw.data(),
                has_input_mask ? mask_u8.data() : nullptr,
                W, H, dist_model_id,
                raw_fx * sx, raw_fy * sy, raw_cx * sx, raw_cy * sy,
                dist_params, ctx, out_img, out_mask, out_has_mask, out_valid_pixels);
            return;
        }

        out_img.resize(ctx.mtl_device(), plane * 3u);
        std::memcpy(out_img.data(), rgb_chw.data(), plane * 3u);
        if (has_input_mask) {
            out_mask.resize(ctx.mtl_device(), plane);
            std::memcpy(out_mask.data(), mask_u8.data(), plane);
            uint32_t valid = 0u;
            for (size_t i = 0; i < plane; ++i) {
                if (mask_u8[i] != 0u) ++valid;
            }
            out_has_mask = true;
            out_valid_pixels = valid;
        } else {
            out_mask = MetalBuffer{};
            out_has_mask = false;
            out_valid_pixels = static_cast<uint32_t>(plane);
        }
    }
}

void write_viewmatrix_from_Rwc_t(const double Rwc[3][3], const double twc[3], ColmapView& v) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) v.rotation[r * 3 + c] = Rwc[c][r];
        v.position[r] = -(Rwc[0][r] * twc[0] + Rwc[1][r] * twc[1] + Rwc[2][r] * twc[2]);
    }
    double w2c[4][4] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) w2c[r][c] = Rwc[r][c];
        w2c[r][3] = twc[r];
    }
    w2c[3][3] = 1.0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            v.camera.viewmatrix[r * 4 + c] = static_cast<float>(w2c[c][r]);
    v.camera.campos[0] = static_cast<float>(v.position[0]);
    v.camera.campos[1] = static_cast<float>(v.position[1]);
    v.camera.campos[2] = static_cast<float>(v.position[2]);
    v.camera.tan_fovx = static_cast<float>(double(v.width) / (2.0 * v.fx));
    v.camera.tan_fovy = static_cast<float>(double(v.height) / (2.0 * v.fy));
}

fs::path resolve_masks_dir(const fs::path& root, const SceneLoadOptions& opts) {
    if (opts.masks_dir == "none") return {};
    if (!opts.masks_dir.empty()) {
        const fs::path rel = root / opts.masks_dir;
        if (fs::is_directory(rel)) return rel;
        const fs::path abs(opts.masks_dir);
        if (fs::is_directory(abs)) return abs;
        throw std::runtime_error("Masks directory not found: " + opts.masks_dir);
    }
    const fs::path auto_dir = root / "masks";
    return fs::is_directory(auto_dir) ? auto_dir : fs::path{};
}

fs::path resolve_depths_dir(const fs::path& root, const SceneLoadOptions& opts) {
    if (opts.depths_dir == "none") return {};
    if (!opts.depths_dir.empty()) {
        const fs::path rel = root / opts.depths_dir;
        if (fs::is_directory(rel)) return rel;
        const fs::path abs(opts.depths_dir);
        if (fs::is_directory(abs)) return abs;
        throw std::runtime_error("Depths directory not found: " + opts.depths_dir);
    }
    const fs::path auto_dir = root / "depths";
    return fs::is_directory(auto_dir) ? auto_dir : fs::path{};
}

bool load_gravity_map(
    const fs::path& root,
    std::unordered_map<std::string, std::array<double, 3>>& out_by_name,
    std::array<double, 3>& out_world_g) {
    out_by_name.clear();
    out_world_g = {0.0, 1.0, 0.0};
    const fs::path gpath = root / "gravity.json";
    if (!fs::is_regular_file(gpath)) return false;
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:gpath.c_str()]];
        if (!data) return false;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![obj isKindOfClass:[NSDictionary class]]) return false;
        NSDictionary* root_dict = (NSDictionary*)obj;
        id wg = root_dict[@"world_gravity"];
        if ([wg isKindOfClass:[NSArray class]] && [wg count] >= 3) {
            double gx = [wg[0] doubleValue], gy = [wg[1] doubleValue], gz = [wg[2] doubleValue];
            double n = std::sqrt(gx * gx + gy * gy + gz * gz);
            if (std::isfinite(n) && n > 1.0e-6) {
                out_world_g = {gx / n, gy / n, gz / n};
            }
        }
        id views = root_dict[@"views"];
        if ([views isKindOfClass:[NSDictionary class]]) {
            for (id k in (NSDictionary*)views) {
                if (![k isKindOfClass:[NSString class]]) continue;
                id vec = views[k];
                if (![vec isKindOfClass:[NSArray class]] || [vec count] < 3) continue;
                double gx = [vec[0] doubleValue], gy = [vec[1] doubleValue], gz = [vec[2] doubleValue];
                double n = std::sqrt(gx * gx + gy * gy + gz * gz);
                if (!std::isfinite(n) || n < 1.0e-6) continue;
                const std::string key = [(NSString*)k UTF8String];
                const std::array<double, 3> g{gx / n, gy / n, gz / n};
                out_by_name[key] = g;
                out_by_name[to_lower(key)] = g;
                const std::string stem = fs::path(key).stem().string();
                if (!stem.empty()) {
                    out_by_name.emplace(stem, g);
                    out_by_name.emplace(to_lower(stem), g);
                }
            }
        }
        return !out_by_name.empty();
    }
}

void estimate_or_validate_world_gravity(ColmapScene& scene) {
    if (scene.gravity_view_count == 0u) return;
    std::vector<std::array<double, 3>> gws;
    auto gather = [&](const std::vector<ColmapView>& views) {
        for (const auto& v : views) {
            if (!v.has_gravity) continue;
            const auto& Rc = v.rotation;  // row-major camera-to-world
            const auto& gc = v.gravity_cam;
            double gx = Rc[0] * gc[0] + Rc[1] * gc[1] + Rc[2] * gc[2];
            double gy = Rc[3] * gc[0] + Rc[4] * gc[1] + Rc[5] * gc[2];
            double gz = Rc[6] * gc[0] + Rc[7] * gc[1] + Rc[8] * gc[2];
            const double n = std::sqrt(gx * gx + gy * gy + gz * gz);
            if (std::isfinite(n) && n > 1.0e-6) {
                gws.push_back({gx / n, gy / n, gz / n});
            }
        }
    };
    gather(scene.train_views);
    gather(scene.test_views);
    if (gws.empty()) {
        scene.gravity_view_count = 0u;
        return;
    }
    auto mean_unit = [](const std::vector<std::array<double, 3>>& vecs) -> std::array<double, 3> {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (const auto& g : vecs) { sx += g[0]; sy += g[1]; sz += g[2]; }
        const double n = std::sqrt(sx * sx + sy * sy + sz * sz);
        return (n > 1.0e-9) ? std::array<double, 3>{sx / n, sy / n, sz / n}
                            : std::array<double, 3>{0.0, 1.0, 0.0};
    };
    auto g_mean = mean_unit(gws);
    if (gws.size() >= 3u) {
        const double cos25 = std::cos(25.0 * M_PI / 180.0);
        std::vector<std::array<double, 3>> inliers;
        for (const auto& g : gws) {
            if (g[0] * g_mean[0] + g[1] * g_mean[1] + g[2] * g_mean[2] >= cos25) {
                inliers.push_back(g);
            }
        }
        if (inliers.size() >= 2u) g_mean = mean_unit(inliers);
    }
    double ang_sum = 0.0;
    size_t consistent = 0u;
    for (const auto& g : gws) {
        const double d = std::clamp(g[0] * g_mean[0] + g[1] * g_mean[1] + g[2] * g_mean[2], -1.0, 1.0);
        const double ang = std::acos(d) * (180.0 / M_PI);
        ang_sum += ang;
        if (ang <= 15.0) ++consistent;
    }
    if ((ang_sum / double(gws.size())) <= 15.0 && consistent >= 1u) {
        scene.world_gravity = g_mean;
    } else {
        std::fprintf(stderr,
                     "colmap_loader: warning: inconsistent embedded gravity vectors (mean residual %.1f deg); disabling gravity prior.\n",
                     ang_sum / double(gws.size()));
        for (auto& v : scene.train_views) v.has_gravity = false;
        for (auto& v : scene.test_views) v.has_gravity = false;
        scene.gravity_view_count = 0u;
    }
}

void populate_view_heic_and_gravity(
    ColmapView& v,
    ColmapScene& scene,
    const SceneLoadOptions& opts,
    const std::unordered_map<std::string, std::array<double, 3>>& gravity_map) {
    const std::string img_ext = to_lower(fs::path(v.image_path).extension().string());
    const bool is_heic = (img_ext == ".heic" || img_ext == ".heif");
    bool probed = false;
    HeicCaptureMeta hmeta{};
    if (v.depth_path.empty() && opts.depths_dir != "none" && is_heic) {
        hmeta = probe_heic_capture(v.image_path);
        probed = true;
        if (hmeta.has_depth) {
            v.depth_path = v.image_path;
            v.depth_is_metric = hmeta.depth_is_metric;
        }
    }
    if (!gravity_map.empty()) {
        auto it = gravity_map.find(v.name);
        if (it == gravity_map.end()) it = gravity_map.find(to_lower(v.name));
        if (it == gravity_map.end()) it = gravity_map.find(v.stem);
        if (it == gravity_map.end()) it = gravity_map.find(to_lower(v.stem));
        if (it != gravity_map.end()) {
            v.has_gravity = true;
            v.gravity_cam = it->second;
            ++scene.gravity_view_count;
            return;
        }
    }
    if (is_heic || fs::is_regular_file(fs::path(v.image_path).parent_path() / (v.stem + "_gravity.TXT")) ||
        fs::is_regular_file(fs::path(v.image_path).parent_path() / (v.stem + "_gravity.txt"))) {
        if (!probed) hmeta = probe_heic_capture(v.image_path);
        if (hmeta.has_gravity) {
            v.has_gravity = true;
            // decode_raw_view() decodes unrotated raw raster pixels; match raw sensor gravity when unrotated.
            v.gravity_cam = (hmeta.exif_orientation != 1)
                ? device_gravity_to_opencv_camera(hmeta.gravity_dev, 1)
                : hmeta.gravity_cam;
            ++scene.gravity_view_count;
        }
    }
}

ColmapScene load_colmap_impl(
    MetalContext& ctx,
    const std::string& source_path,
    const std::string& sparse,
    bool is_binary,
    const SceneLoadOptions& opts) {
    const auto raw_cams = is_binary
        ? read_cameras_bin(sparse + "/cameras.bin")
        : read_cameras_txt(sparse + "/cameras.txt");
    auto raw_imgs = is_binary
        ? read_images_bin(sparse + "/images.bin")
        : read_images_txt(sparse + "/images.txt");

    std::sort(raw_imgs.begin(), raw_imgs.end(), [](const RawImage& a, const RawImage& b) {
        return fs::path(a.name).stem().string() < fs::path(b.name).stem().string();
    });

    fs::path root(source_path);
    fs::path img_folder = root / opts.images_dir;
    bool using_pre_downscaled = false;
    if (opts.images_dir == "images" && (opts.resolution == 2 || opts.resolution == 4 || opts.resolution == 8)) {
        const fs::path pre = root / ("images_" + std::to_string(opts.resolution));
        if (fs::is_directory(pre)) {
            img_folder = pre;
            using_pre_downscaled = true;
        }
    }
    const fs::path masks_folder = resolve_masks_dir(root, opts);
    const fs::path depths_folder = resolve_depths_dir(root, opts);
    const auto manifest_mask_map = (opts.masks_dir != "none")
        ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
        : std::unordered_map<std::string, std::string>{};

    ColmapScene scene;
    scene.dataset_type = "COLMAP";
    std::unordered_map<std::string, std::array<double, 3>> gravity_map;
    const bool has_gravity_json = load_gravity_map(root, gravity_map, scene.world_gravity);
    const fs::path p3d_bin = fs::path(sparse) / "points3D.bin";
    const fs::path p3d_txt = fs::path(sparse) / "points3D.txt";
    const fs::path p3d_ply = fs::path(sparse) / "points3D.ply";
    if (fs::is_regular_file(p3d_bin)) {
        read_points3d_bin(p3d_bin.string(), scene.points_xyz, scene.points_rgb);
    } else if (fs::is_regular_file(p3d_txt)) {
        read_points3d_txt(p3d_txt.string(), scene.points_xyz, scene.points_rgb);
    } else if (fs::is_regular_file(p3d_ply)) {
        read_points3d_ply(p3d_ply.string(), scene.points_xyz, scene.points_rgb);
    } else {
        throw std::runtime_error("Could not find points3D.{bin,txt,ply} under " + sparse);
    }

    bool warned_distortion = false;
    std::set<std::string> seen_stems;
    std::vector<ColmapView> train_views;
    std::vector<ColmapView> test_views;
    train_views.reserve(raw_imgs.size());

    for (size_t i = 0; i < raw_imgs.size(); ++i) {
        @autoreleasepool {
            const auto& im = raw_imgs[i];
            auto cit = raw_cams.find(im.camera_id);
            if (cit == raw_cams.end()) throw std::runtime_error("Missing camera_id in cameras file");
            const RawCamera& rc = cit->second;

            const bool two_focal = (rc.model_id == 1 || rc.model_id == 4 || rc.model_id == 5 || rc.model_id == 6);
            const double raw_fx = rc.params[0];
            const double raw_fy = two_focal ? rc.params[1] : rc.params[0];
            const double raw_cx = two_focal ? rc.params[2] : rc.params[1];
            const double raw_cy = two_focal ? rc.params[3] : rc.params[2];
            std::array<double, 8> dp{0, 0, 0, 0, 0, 0, 0, 0};
            if ((rc.model_id == 2 || rc.model_id == 8) && rc.params.size() >= 4) {
                dp[0] = rc.params[3];
            } else if ((rc.model_id == 3 || rc.model_id == 9) && rc.params.size() >= 5) {
                dp[0] = rc.params[3]; dp[1] = rc.params[4];
            } else if ((rc.model_id == 4 || rc.model_id == 5) && rc.params.size() >= 8) {
                dp[0] = rc.params[4]; dp[1] = rc.params[5]; dp[2] = rc.params[6]; dp[3] = rc.params[7];
            } else if (rc.model_id == 6 && rc.params.size() >= 12) {
                for (int k = 0; k < 8; ++k) dp[k] = rc.params[4 + k];
            }

            const bool needs_remap = is_fisheye_model(rc.model_id) || has_nonzero_distortion(dp) ||
                                     (!opts.native_principal_point && has_offcenter_principal_point(rc.width, rc.height, raw_cx, raw_cy));
            const bool do_undistort = opts.undistort && needs_remap;
            if (!opts.undistort && needs_remap && !warned_distortion) {
                std::fprintf(stderr,
                             "colmap_loader: note: ignoring lens distortion/fisheye/principal-point offset (--no_undistort) for model id %d\n",
                             rc.model_id);
                warned_distortion = true;
            }

            uint32_t req_w = rc.width, req_h = rc.height;
            compute_target_dims(rc.width, rc.height, opts.resolution, using_pre_downscaled, req_w, req_h);

            const double qn = std::sqrt(im.qw * im.qw + im.qx * im.qx + im.qy * im.qy + im.qz * im.qz);
            const double qw = im.qw / qn, qx = im.qx / qn, qy = im.qy / qn, qz = im.qz / qn;
            const double Rwc[3][3] = {
                {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz),     2 * (qz * qx + qw * qy)},
                {2 * (qx * qy + qw * qz),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)},
                {2 * (qz * qx - qw * qy),     2 * (qy * qz + qw * qx),     1 - 2 * (qx * qx + qy * qy)},
            };
            const double twc[3] = {im.tx, im.ty, im.tz};

            ColmapView v;
            v.id = static_cast<int>(i);
            v.name = im.name;
            v.stem = fs::path(im.name).stem().string();
            if (!seen_stems.insert(v.stem).second) {
                throw std::runtime_error("Duplicate image stem in COLMAP scene: " + v.stem);
            }
            v.image_path = resolve_image_path(img_folder, im.name);
            if (opts.masks_dir != "none") {
                const std::string canon_img = fs::weakly_canonical(v.image_path).string();
                auto mit = manifest_mask_map.find(canon_img);
                if (mit != manifest_mask_map.end()) v.mask_path = mit->second;
                else v.mask_path = resolve_mask_path(masks_folder, im.name);
            }
            v.depth_path = resolve_depth_path(depths_folder, im.name);
            populate_view_heic_and_gravity(v, scene, opts, gravity_map);
            v.depth_scale = opts.depth_scale;
            v.dist_model_id = rc.model_id;
            v.needs_undistort = do_undistort;
            v.use_alpha_mask = opts.alpha_masks;
            v.invert_mask = opts.invert_masks;
            v.keep_native_size = using_pre_downscaled;
            v.gpu_image_prep = opts.gpu_image_prep;
            v.raw_width = rc.width;
            v.raw_height = rc.height;
            v.raw_fx = raw_fx;
            v.raw_fy = raw_fy;
            v.raw_cx = raw_cx;
            v.raw_cy = raw_cy;
            v.dist_params = dp;

            decode_raw_view(ctx, v.image_path, v.mask_path, req_w, req_h,
                            v.keep_native_size, v.use_alpha_mask, v.invert_mask,
                            v.needs_undistort, v.dist_model_id,
                            v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                            v.width, v.height, v.image_chw, v.mask_chw, v.has_mask, v.valid_pixels,
                            v.gpu_image_prep);
            if (!v.depth_path.empty()) {
                decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                       v.width, v.height, v.needs_undistort, v.dist_model_id,
                                       v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                       v.has_mask ? v.mask_chw.data_as<uint8_t>() : nullptr,
                                       v.depth_f32, v.has_depth, 0u, 0u, "", v.gpu_image_prep);
            }
            if (v.has_mask) ++scene.masked_view_count;
            if (v.has_depth) {
                ++scene.depth_view_count;
                if (v.depth_is_metric) scene.has_metric_depth = true;
            }
            if (v.needs_undistort) ++scene.undistorted_view_count;

            v.fx = raw_fx * (double(v.width) / double(rc.width));
            v.fy = raw_fy * (double(v.height) / double(rc.height));
            write_viewmatrix_from_Rwc_t(Rwc, twc, v);
            if (!v.needs_undistort && opts.native_principal_point && rc.width > 0u && rc.height > 0u) {
                v.camera.cx_offset_frac = static_cast<float>((raw_cx - 0.5 * double(rc.width - 1u)) / double(rc.width));
                v.camera.cy_offset_frac = static_cast<float>((raw_cy - 0.5 * double(rc.height - 1u)) / double(rc.height));
            }

            const bool is_test = opts.eval_split && (i % 8u == 0u);
            build_view_mips_and_maybe_release(ctx, v, !is_test, opts.image_cache_mb, v.gpu_image_prep);
            if (is_test) test_views.push_back(std::move(v));
            else train_views.push_back(std::move(v));
        }
    }

    finalize_scene_extent(scene, std::move(train_views), std::move(test_views));
    if (!has_gravity_json && scene.gravity_view_count > 0u) {
        estimate_or_validate_world_gravity(scene);
    }
    return scene;
}

double json_num(NSDictionary* d, NSString* key, double fallback, bool* found = nullptr) {
    id obj = d[key];
    if ([obj isKindOfClass:[NSNumber class]]) {
        if (found) *found = true;
        return [obj doubleValue];
    }
    if (found) *found = false;
    return fallback;
}

std::string json_str(NSDictionary* d, NSString* key) {
    id obj = d[key];
    if ([obj isKindOfClass:[NSString class]]) return std::string([obj UTF8String]);
    return "";
}

int parse_transforms_camera_model(const std::string& model_str, const std::array<double, 8>& dp) {
    if (model_str == "OPENCV_FISHEYE" || model_str == "FISHEYE") return 5;
    if (model_str == "SIMPLE_RADIAL_FISHEYE") return 8;
    if (model_str == "RADIAL_FISHEYE") return 9;
    if (model_str == "FULL_OPENCV") return 6;
    if (model_str == "OPENCV") return 4;
    if (model_str == "RADIAL") return 3;
    if (model_str == "SIMPLE_RADIAL") return 2;
    if (model_str == "SIMPLE_PINHOLE") return 0;
    if (std::fabs(dp[4]) > 1.0e-5 || std::fabs(dp[5]) > 1.0e-5 ||
        std::fabs(dp[6]) > 1.0e-5 || std::fabs(dp[7]) > 1.0e-5) {
        return 6;
    }
    if (has_nonzero_distortion(dp)) return 4;
    return 1;
}

enum class ViewSplitMode { AllTrain, AllTest, EvalEvery8 };

void append_views_from_transforms_json(
    MetalContext& ctx,
    const fs::path& json_path,
    const fs::path& masks_folder,
    const fs::path& depths_folder,
    const SceneLoadOptions& opts,
    ViewSplitMode split_mode,
    std::string& out_ply_file,
    std::vector<ColmapView>& out_train_views,
    std::vector<ColmapView>& out_test_views,
    std::set<std::string>& seen_paths,
    std::set<std::string>& used_stems,
    size_t& masked_count,
    size_t& depth_count,
    size_t& undistorted_count,
    bool& warned_distortion,
    bool& out_has_metric_depth) {
    @autoreleasepool {
        NSString* nspath = [NSString stringWithUTF8String:json_path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:nspath];
        if (!data) throw std::runtime_error("Failed to read transforms JSON: " + json_path.string());
        NSError* err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            std::string msg = err ? [err.localizedDescription UTF8String] : "expected JSON object";
            throw std::runtime_error("Invalid transforms JSON (" + json_path.string() + "): " + msg);
        }
        NSDictionary* root_dict = (NSDictionary*)obj;
        const fs::path root_dir = json_path.parent_path();

        const auto manifest_depth_map = (opts.depths_dir != "none")
            ? load_manifest_path_map(depths_folder, ".da3_cache_manifest.json", "depth_map")
            : std::unordered_map<std::string, std::string>{};
        const auto manifest_mask_map = (opts.masks_dir != "none")
            ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
            : std::unordered_map<std::string, std::string>{};

        if (out_ply_file.empty()) {
            const std::string pf = json_str(root_dict, @"ply_file_path");
            if (!pf.empty()) out_ply_file = (root_dir / pf).string();
        }

        const double g_w = json_num(root_dict, @"w", 0.0);
        const double g_h = json_num(root_dict, @"h", 0.0);
        bool has_g_flx = false, has_g_fly = false, has_g_cax = false, has_g_cay = false;
        bool has_g_cx = false, has_g_cy = false;
        const double g_flx = json_num(root_dict, @"fl_x", 0.0, &has_g_flx);
        const double g_fly = json_num(root_dict, @"fl_y", 0.0, &has_g_fly);
        const double g_cax = json_num(root_dict, @"camera_angle_x", 0.0, &has_g_cax);
        const double g_cay = json_num(root_dict, @"camera_angle_y", 0.0, &has_g_cay);
        const double g_cx = json_num(root_dict, @"cx", 0.0, &has_g_cx);
        const double g_cy = json_num(root_dict, @"cy", 0.0, &has_g_cy);
        const std::string g_model = json_str(root_dict, @"camera_model");
        const double g_k1 = json_num(root_dict, @"k1", 0.0);
        const double g_k2 = json_num(root_dict, @"k2", 0.0);
        const double g_p1 = json_num(root_dict, @"p1", 0.0);
        const double g_p2 = json_num(root_dict, @"p2", 0.0);
        const double g_k3 = json_num(root_dict, @"k3", 0.0);
        const double g_k4 = json_num(root_dict, @"k4", 0.0);
        const double g_k5 = json_num(root_dict, @"k5", 0.0);
        const double g_k6 = json_num(root_dict, @"k6", 0.0);
        const double g_depth_unit_scale = json_num(root_dict, @"depth_unit_scale_factor", 0.0);
        const double g_depth_scale = json_num(root_dict, @"depth_scale", 0.0);

        id frames_obj = root_dict[@"frames"];
        if (![frames_obj isKindOfClass:[NSArray class]]) {
            throw std::runtime_error("transforms JSON missing 'frames' array: " + json_path.string());
        }
        NSArray* frames = (NSArray*)frames_obj;

        struct ParsedFrame {
            std::string file_path;
            std::string mask_path;
            std::string depth_path;
            std::string stem;
            NSDictionary* dict;
        };
        std::vector<ParsedFrame> sorted_frames;
        sorted_frames.reserve([frames count]);
        for (id item in frames) {
            if (![item isKindOfClass:[NSDictionary class]]) {
                throw std::runtime_error("Invalid frame entry in " + json_path.string());
            }
            NSDictionary* fd = (NSDictionary*)item;
            std::string fp = json_str(fd, @"file_path");
            if (fp.empty()) throw std::runtime_error("Frame missing 'file_path' in " + json_path.string());
            ParsedFrame pf{};
            pf.file_path = fp;
            pf.mask_path = json_str(fd, @"mask_path");
            pf.depth_path = json_str(fd, @"depth_file_path");
            if (pf.depth_path.empty()) pf.depth_path = json_str(fd, @"depth_path");
            pf.stem = fs::path(fp).stem().string();
            pf.dict = fd;
            sorted_frames.push_back(std::move(pf));
        }
        std::sort(sorted_frames.begin(), sorted_frames.end(), [](const ParsedFrame& a, const ParsedFrame& b) {
            return a.stem < b.stem;
        });

        for (size_t frame_idx = 0; frame_idx < sorted_frames.size(); ++frame_idx) {
            @autoreleasepool {
                const auto& pf = sorted_frames[frame_idx];
                NSDictionary* fd = pf.dict;
                const std::string resolved_img = resolve_image_path(root_dir, pf.file_path);
                uint32_t raw_w = static_cast<uint32_t>(json_num(fd, @"w", g_w));
                uint32_t raw_h = static_cast<uint32_t>(json_num(fd, @"h", g_h));
                if (raw_w == 0u || raw_h == 0u) {
                    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:resolved_img.c_str()]];
                    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
                    if (!src) throw std::runtime_error("ImageIO failed to probe: " + resolved_img);
                    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
                    CFRelease(src);
                    if (!img) throw std::runtime_error("ImageIO failed to decode: " + resolved_img);
                    raw_w = static_cast<uint32_t>(CGImageGetWidth(img));
                    raw_h = static_cast<uint32_t>(CGImageGetHeight(img));
                    CGImageRelease(img);
                }

                bool has_flx = false, has_fly = false, has_cax = false, has_cay = false;
                bool has_cx = false, has_cy = false;
                double fx = json_num(fd, @"fl_x", g_flx, &has_flx);
                if (!has_flx && has_g_flx) has_flx = true;
                double fy = json_num(fd, @"fl_y", g_fly, &has_fly);
                if (!has_fly && has_g_fly) has_fly = true;
                double cax = json_num(fd, @"camera_angle_x", g_cax, &has_cax);
                if (!has_cax && has_g_cax) has_cax = true;
                double cay = json_num(fd, @"camera_angle_y", g_cay, &has_cay);
                if (!has_cay && has_g_cay) has_cay = true;
                if (!has_flx) {
                    if (has_cax && cax > 1.0e-5) fx = 0.5 * double(raw_w) / std::tan(0.5 * cax);
                    else throw std::runtime_error("Frame missing fl_x and camera_angle_x in " + json_path.string());
                }
                if (!has_fly) {
                    if (has_cay && cay > 1.0e-5) fy = 0.5 * double(raw_h) / std::tan(0.5 * cay);
                    else fy = fx;
                }
                double cx = json_num(fd, @"cx", g_cx, &has_cx);
                if (!has_cx && !has_g_cx) cx = 0.5 * double(raw_w);
                double cy = json_num(fd, @"cy", g_cy, &has_cy);
                if (!has_cy && !has_g_cy) cy = 0.5 * double(raw_h);

                std::string f_model = json_str(fd, @"camera_model");
                if (f_model.empty()) f_model = g_model;
                const bool is_fisheye = (f_model == "OPENCV_FISHEYE" || f_model == "FISHEYE" ||
                                         f_model == "SIMPLE_RADIAL_FISHEYE" || f_model == "RADIAL_FISHEYE");
                std::array<double, 8> dp{
                    json_num(fd, @"k1", g_k1),
                    json_num(fd, @"k2", g_k2),
                    is_fisheye ? json_num(fd, @"k3", g_k3) : json_num(fd, @"p1", g_p1),
                    is_fisheye ? json_num(fd, @"k4", g_k4) : json_num(fd, @"p2", g_p2),
                    is_fisheye ? 0.0 : json_num(fd, @"k3", g_k3),
                    is_fisheye ? 0.0 : json_num(fd, @"k4", g_k4),
                    is_fisheye ? 0.0 : json_num(fd, @"k5", g_k5),
                    is_fisheye ? 0.0 : json_num(fd, @"k6", g_k6),
                };
                const int model_id = parse_transforms_camera_model(f_model, dp);
                if (model_id == 0 || model_id == 1) {
                    dp = {0, 0, 0, 0, 0, 0, 0, 0};
                } else if (model_id == 2 || model_id == 8) {
                    for (int k = 1; k < 8; ++k) dp[k] = 0.0;
                } else if (model_id == 3 || model_id == 9) {
                    for (int k = 2; k < 8; ++k) dp[k] = 0.0;
                } else if (model_id == 4 || model_id == 5) {
                    for (int k = 4; k < 8; ++k) dp[k] = 0.0;
                }
                const bool needs_remap = is_fisheye_model(model_id) || has_nonzero_distortion(dp) ||
                                         (!opts.native_principal_point && has_offcenter_principal_point(raw_w, raw_h, cx, cy));
                const bool do_undistort = opts.undistort && needs_remap;
                if (!opts.undistort && needs_remap && !warned_distortion) {
                    std::fprintf(stderr,
                                 "colmap_loader: note: ignoring lens distortion/fisheye/principal-point offset (--no_undistort) for transforms.json\n");
                    warned_distortion = true;
                }

                id tm_obj = fd[@"transform_matrix"];
                if (![tm_obj isKindOfClass:[NSArray class]] || [tm_obj count] < 4) {
                    throw std::runtime_error("Frame missing 4x4 transform_matrix in " + json_path.string());
                }
                double c2w[4][4] = {};
                for (int r = 0; r < 4; ++r) {
                    id row_obj = tm_obj[r];
                    if (![row_obj isKindOfClass:[NSArray class]] || [row_obj count] < 4) {
                        throw std::runtime_error("Invalid transform_matrix row in " + json_path.string());
                    }
                    for (int c = 0; c < 4; ++c) {
                        c2w[r][c] = [row_obj[c] doubleValue];
                        if (!std::isfinite(c2w[r][c])) {
                            throw std::runtime_error("Non-finite transform_matrix entry in " + json_path.string());
                        }
                    }
                }

                // Convert OpenGL/NeRF c2w to OpenCV/COLMAP w2c by negating columns 1 (up) and 2 (back).
                double R_c2w[3][3] = {
                    {c2w[0][0], -c2w[0][1], -c2w[0][2]},
                    {c2w[1][0], -c2w[1][1], -c2w[1][2]},
                    {c2w[2][0], -c2w[2][1], -c2w[2][2]},
                };
                const double pos[3] = {c2w[0][3], c2w[1][3], c2w[2][3]};
                double Rwc[3][3] = {};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        Rwc[r][c] = R_c2w[c][r];
                const double twc[3] = {
                    -(Rwc[0][0] * pos[0] + Rwc[0][1] * pos[1] + Rwc[0][2] * pos[2]),
                    -(Rwc[1][0] * pos[0] + Rwc[1][1] * pos[1] + Rwc[1][2] * pos[2]),
                    -(Rwc[2][0] * pos[0] + Rwc[2][1] * pos[1] + Rwc[2][2] * pos[2]),
                };

                uint32_t req_w = raw_w, req_h = raw_h;
                compute_target_dims(raw_w, raw_h, opts.resolution, false, req_w, req_h);

                const std::string canon_img = fs::weakly_canonical(resolved_img).string();
                std::string mask_full;
                if (opts.masks_dir != "none") {
                    if (!opts.masks_dir.empty()) {
                        // Explicit --masks override (e.g. BiRefNet _birefnet_masks) takes precedence over JSON mask_path.
                        auto mit = manifest_mask_map.find(canon_img);
                        if (mit != manifest_mask_map.end()) {
                            mask_full = mit->second;
                        } else {
                            mask_full = resolve_transforms_relative_path(root_dir, pf.file_path, masks_folder, resolve_mask_path);
                        }
                    } else if (!pf.mask_path.empty()) {
                        const fs::path mp = root_dir / pf.mask_path;
                        if (fs::is_regular_file(mp)) mask_full = mp.string();
                        else if (fs::is_regular_file(pf.mask_path)) mask_full = pf.mask_path;
                        else throw std::runtime_error("Mask file listed in transforms.json not found: " + pf.mask_path);
                    } else {
                        auto mit = manifest_mask_map.find(canon_img);
                        if (mit != manifest_mask_map.end()) {
                            mask_full = mit->second;
                        } else {
                            mask_full = resolve_transforms_relative_path(root_dir, pf.file_path, masks_folder, resolve_mask_path);
                        }
                    }
                }

                std::string depth_full;
                bool heic_depth_is_metric = false;
                if (opts.depths_dir != "none") {
                    if (!pf.depth_path.empty()) {
                        const fs::path dp_rel = root_dir / pf.depth_path;
                        if (fs::is_regular_file(dp_rel)) depth_full = dp_rel.string();
                        else if (fs::is_regular_file(pf.depth_path)) depth_full = pf.depth_path;
                        else throw std::runtime_error("Depth file listed in transforms.json not found: " + pf.depth_path);
                    } else {
                        auto mit = manifest_depth_map.find(canon_img);
                        if (mit != manifest_depth_map.end()) {
                            depth_full = mit->second;
                        }
                    }
                    if (depth_full.empty()) {
                        depth_full = resolve_transforms_relative_path(root_dir, pf.file_path, depths_folder, resolve_depth_path);
                    }
                    // Attach embedded HEIC depth BEFORE building training mipmaps and releasing full-res buffers.
                    if (depth_full.empty()) {
                        const std::string ext = to_lower(fs::path(resolved_img).extension().string());
                        if (ext == ".heic" || ext == ".heif") {
                            const auto hmeta = probe_heic_capture(resolved_img);
                            if (hmeta.has_depth) {
                                depth_full = resolved_img;
                                heic_depth_is_metric = hmeta.depth_is_metric;
                            }
                        }
                    }
                }

                if (!seen_paths.insert(canon_img).second) {
                    throw std::runtime_error("Duplicate image path in transforms.json: " + resolved_img);
                }
                ColmapView v;
                v.id = static_cast<int>(frame_idx);
                v.name = fs::path(pf.file_path).filename().string();
                std::string stem_candidate = pf.stem;
                if (!used_stems.insert(stem_candidate).second) {
                    const std::string parent_tag = fs::path(pf.file_path).parent_path().filename().string();
                    if (!parent_tag.empty()) stem_candidate = parent_tag + "_" + pf.stem;
                    uint32_t suffix = 1u;
                    while (!used_stems.insert(stem_candidate).second) {
                        stem_candidate = pf.stem + "_" + std::to_string(suffix++);
                    }
                }
                v.stem = stem_candidate;
                v.image_path = resolved_img;
                v.mask_path = mask_full;
                v.depth_path = depth_full;
                v.depth_is_metric = heic_depth_is_metric;
                v.depth_scale = opts.depth_scale;
                v.json_depth_unit_scale = static_cast<float>(json_num(fd, @"depth_unit_scale_factor", g_depth_unit_scale));
                v.json_depth_scale = static_cast<float>(json_num(fd, @"depth_scale", g_depth_scale));
                v.dist_model_id = model_id;
                v.needs_undistort = do_undistort;
                v.use_alpha_mask = opts.alpha_masks;
                v.invert_mask = opts.invert_masks;
                v.keep_native_size = false;
                v.gpu_image_prep = opts.gpu_image_prep;
                v.raw_width = raw_w;
                v.raw_height = raw_h;
                v.raw_fx = fx;
                v.raw_fy = fy;
                v.raw_cx = cx;
                v.raw_cy = cy;
                v.dist_params = dp;

                decode_raw_view(ctx, v.image_path, v.mask_path, req_w, req_h,
                                v.keep_native_size, v.use_alpha_mask, v.invert_mask,
                                v.needs_undistort, v.dist_model_id,
                                v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                v.width, v.height, v.image_chw, v.mask_chw, v.has_mask, v.valid_pixels,
                                v.gpu_image_prep);
                if (!v.depth_path.empty()) {
                    decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                           v.width, v.height, v.needs_undistort, v.dist_model_id,
                                           v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                           v.has_mask ? v.mask_chw.data_as<uint8_t>() : nullptr,
                                           v.depth_f32, v.has_depth, 0u, 0u, "", v.gpu_image_prep);
                }
                if (v.has_mask) ++masked_count;
                if (v.has_depth) {
                    ++depth_count;
                    if (v.depth_is_metric) out_has_metric_depth = true;
                }
                if (v.needs_undistort) ++undistorted_count;

                v.fx = fx * (double(v.width) / double(raw_w));
                v.fy = fy * (double(v.height) / double(raw_h));
                write_viewmatrix_from_Rwc_t(Rwc, twc, v);
                if (!v.needs_undistort && opts.native_principal_point && raw_w > 0u && raw_h > 0u) {
                    v.camera.cx_offset_frac = static_cast<float>((cx - 0.5 * double(raw_w - 1u)) / double(raw_w));
                    v.camera.cy_offset_frac = static_cast<float>((cy - 0.5 * double(raw_h - 1u)) / double(raw_h));
                }

                const bool is_test = (split_mode == ViewSplitMode::AllTest) ||
                                     (split_mode == ViewSplitMode::EvalEvery8 && (frame_idx % 8u == 0u));
                build_view_mips_and_maybe_release(ctx, v, !is_test, opts.image_cache_mb, v.gpu_image_prep);
                if (is_test) out_test_views.push_back(std::move(v));
                else out_train_views.push_back(std::move(v));
            }
        }
    }
}

ColmapScene load_transforms_impl(
    MetalContext& ctx,
    const fs::path& source_or_json,
    const SceneLoadOptions& opts) {
    fs::path root = fs::is_directory(source_or_json) ? source_or_json : source_or_json.parent_path();
    fs::path train_json;
    fs::path test_json;
    bool paired_split = false;

    if (fs::is_regular_file(source_or_json)) {
        train_json = source_or_json;
    } else if (fs::is_regular_file(root / "transforms_train.json")) {
        train_json = root / "transforms_train.json";
        if (opts.eval_split && fs::is_regular_file(root / "transforms_test.json")) {
            test_json = root / "transforms_test.json";
            paired_split = true;
        }
    } else {
        train_json = root / "transforms.json";
    }

    const fs::path masks_folder = resolve_masks_dir(root, opts);
    const fs::path depths_folder = resolve_depths_dir(root, opts);
    const auto manifest_mask_map = (opts.masks_dir != "none")
        ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
        : std::unordered_map<std::string, std::string>{};
    ColmapScene scene;
    scene.dataset_type = "transforms.json";
    std::unordered_map<std::string, std::array<double, 3>> gravity_map;
    const bool has_gravity_json = load_gravity_map(root, gravity_map, scene.world_gravity);
    std::string ply_file;
    std::set<std::string> seen_paths;
    std::set<std::string> used_stems;
    bool warned_distortion = false;
    std::vector<ColmapView> train_views, test_views;

    if (paired_split) {
        append_views_from_transforms_json(ctx, train_json, masks_folder, depths_folder, opts, ViewSplitMode::AllTrain,
                                          ply_file, train_views, test_views,
                                          seen_paths, used_stems, scene.masked_view_count,
                                          scene.depth_view_count, scene.undistorted_view_count, warned_distortion,
                                          scene.has_metric_depth);
        append_views_from_transforms_json(ctx, test_json, masks_folder, depths_folder, opts, ViewSplitMode::AllTest,
                                          ply_file, train_views, test_views,
                                          seen_paths, used_stems, scene.masked_view_count,
                                          scene.depth_view_count, scene.undistorted_view_count, warned_distortion,
                                          scene.has_metric_depth);
    } else {
        append_views_from_transforms_json(ctx, train_json, masks_folder, depths_folder, opts,
                                          opts.eval_split ? ViewSplitMode::EvalEvery8 : ViewSplitMode::AllTrain,
                                          ply_file, train_views, test_views,
                                          seen_paths, used_stems, scene.masked_view_count,
                                          scene.depth_view_count, scene.undistorted_view_count, warned_distortion,
                                          scene.has_metric_depth);
    }

    finalize_scene_extent(scene, std::move(train_views), std::move(test_views));
    auto attach_tf_gravity = [&](ColmapView& v) {
        if (!gravity_map.empty()) {
            auto it = gravity_map.find(v.name);
            if (it == gravity_map.end()) it = gravity_map.find(to_lower(v.name));
            if (it == gravity_map.end()) it = gravity_map.find(v.stem);
            if (it == gravity_map.end()) it = gravity_map.find(to_lower(v.stem));
            if (it != gravity_map.end()) {
                v.has_gravity = true;
                v.gravity_cam = it->second;
                ++scene.gravity_view_count;
            }
        } else {
            const std::string ext = to_lower(fs::path(v.image_path).extension().string());
            if (ext == ".heic" || ext == ".heif") {
                const auto hmeta = probe_heic_capture(v.image_path);
                if (hmeta.has_gravity) {
                    v.has_gravity = true;
                    v.gravity_cam = (hmeta.exif_orientation != 1)
                        ? device_gravity_to_opencv_camera(hmeta.gravity_dev, 1)
                        : hmeta.gravity_cam;
                    ++scene.gravity_view_count;
                }
            }
        }
    };
    for (auto& v : scene.train_views) attach_tf_gravity(v);
    for (auto& v : scene.test_views) attach_tf_gravity(v);
    if (!has_gravity_json && scene.gravity_view_count > 0u) {
        estimate_or_validate_world_gravity(scene);
    }

    if (!ply_file.empty() && fs::is_regular_file(ply_file)) {
        read_points3d_ply(ply_file, scene.points_xyz, scene.points_rgb);
    } else if (fs::is_regular_file(root / "points3D.ply")) {
        read_points3d_ply((root / "points3D.ply").string(), scene.points_xyz, scene.points_rgb);
    } else {
        // Deterministic 10,000-point random init around camera centroid within 0.5 * cameras_extent.
        constexpr size_t kInitPts = 10000;
        double mean[3] = {0, 0, 0};
        if (!scene.train_views.empty()) {
            for (const auto& v : scene.train_views) {
                for (int k = 0; k < 3; ++k) mean[k] += v.position[k];
            }
            for (int k = 0; k < 3; ++k) mean[k] /= double(scene.train_views.size());
        }
        const float radius = static_cast<float>(0.5 * scene.cameras_extent);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-radius, radius);
        scene.points_xyz.resize(kInitPts * 3u);
        scene.points_rgb.assign(kInitPts * 3u, 0.5f);
        for (size_t i = 0; i < kInitPts; ++i) {
            scene.points_xyz[3u * i + 0u] = static_cast<float>(mean[0]) + dist(rng);
            scene.points_xyz[3u * i + 1u] = static_cast<float>(mean[1]) + dist(rng);
            scene.points_xyz[3u * i + 2u] = static_cast<float>(mean[2]) + dist(rng);
        }
    }
    return scene;
}

void init_points_from_depth_or_random(ColmapScene& scene, size_t target_pts = 16000) {
    // Unproject valid metric sensor depth from loaded views (preferring full-res, else half/quarter) when available.
    std::vector<float> xyz, rgb;
    if (scene.depth_view_count > 0 && !scene.train_views.empty()) {
        const size_t per_view = std::max<size_t>(64, target_pts / scene.train_views.size());
        for (const auto& v : scene.train_views) {
            if (!v.has_depth) continue;
            const float* dptr = nullptr;
            const uint8_t* cptr = nullptr;
            uint32_t w = 0, h = 0;
            if (v.depth_f32.valid() && v.image_chw.valid()) {
                dptr = v.depth_f32.data_as<float>();
                cptr = v.image_chw.data_as<uint8_t>();
                w = v.width; h = v.height;
            } else if (v.depth_f32_half.valid() && v.image_chw_half.valid()) {
                dptr = v.depth_f32_half.data_as<float>();
                cptr = v.image_chw_half.data_as<uint8_t>();
                w = v.width_half; h = v.height_half;
            } else if (v.depth_f32_quarter.valid() && v.image_chw_quarter.valid()) {
                dptr = v.depth_f32_quarter.data_as<float>();
                cptr = v.image_chw_quarter.data_as<uint8_t>();
                w = v.width_quarter; h = v.height_quarter;
            }
            if (!dptr || !cptr || w == 0 || h == 0) continue;
            const double fx = double(w) / (2.0 * double(v.camera.tan_fovx));
            const double fy = double(h) / (2.0 * double(v.camera.tan_fovy));
            const double cx = static_cast<double>(camera_cx_px(v.camera, w));
            const double cy = static_cast<double>(camera_cy_px(v.camera, h));
            const size_t plane = size_t(w) * h;
            const uint32_t step = std::max(1u, static_cast<uint32_t>(std::sqrt(double(plane) / double(per_view))));
            // C2W rotation is v.rotation (row-major), camera center is v.position.
            const auto& Rc = v.rotation;
            const auto& pos = v.position;
            for (uint32_t y = step / 2u; y < h; y += step) {
                for (uint32_t x = step / 2u; x < w; x += step) {
                    const size_t idx = size_t(y) * w + x;
                    const float z = dptr[idx];
                    if (!(z > 0.05f && z < 50.0f)) continue;
                    const double xc = (double(x) - cx) / fx * double(z);
                    const double yc = (double(y) - cy) / fy * double(z);
                    const double zc = double(z);
                    xyz.push_back(static_cast<float>(Rc[0] * xc + Rc[1] * yc + Rc[2] * zc + pos[0]));
                    xyz.push_back(static_cast<float>(Rc[3] * xc + Rc[4] * yc + Rc[5] * zc + pos[1]));
                    xyz.push_back(static_cast<float>(Rc[6] * xc + Rc[7] * yc + Rc[8] * zc + pos[2]));
                    rgb.push_back(float(cptr[idx]) / 255.0f);
                    rgb.push_back(float(cptr[plane + idx]) / 255.0f);
                    rgb.push_back(float(cptr[2u * plane + idx]) / 255.0f);
                }
            }
        }
    }
    if (xyz.size() >= 300u) {
        scene.points_xyz = std::move(xyz);
        scene.points_rgb = std::move(rgb);
        return;
    }
    constexpr size_t kInitPts = 10000;
    double mean[3] = {0, 0, 0};
    if (!scene.train_views.empty()) {
        for (const auto& v : scene.train_views) {
            for (int k = 0; k < 3; ++k) mean[k] += v.position[k];
        }
        for (int k = 0; k < 3; ++k) mean[k] /= double(scene.train_views.size());
    }
    const float radius = static_cast<float>(0.5 * scene.cameras_extent);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-radius, radius);
    scene.points_xyz.resize(kInitPts * 3u);
    scene.points_rgb.assign(kInitPts * 3u, 0.5f);
    for (size_t i = 0; i < kInitPts; ++i) {
        scene.points_xyz[3u * i + 0u] = static_cast<float>(mean[0]) + dist(rng);
        scene.points_xyz[3u * i + 1u] = static_cast<float>(mean[1]) + dist(rng);
        scene.points_xyz[3u * i + 2u] = static_cast<float>(mean[2]) + dist(rng);
    }
}

bool has_polycam_keyframes(const fs::path& root, fs::path& out_img_dir, fs::path& out_cam_dir, fs::path& out_dep_dir) {
    const fs::path kf = root / "keyframes";
    if (!fs::is_directory(kf)) return false;
    if (fs::is_directory(kf / "corrected_images") && fs::is_directory(kf / "corrected_cameras")) {
        out_img_dir = kf / "corrected_images";
        out_cam_dir = kf / "corrected_cameras";
    } else if (fs::is_directory(kf / "images") && fs::is_directory(kf / "cameras")) {
        out_img_dir = kf / "images";
        out_cam_dir = kf / "cameras";
    } else {
        return false;
    }
    out_dep_dir = fs::is_directory(kf / "depth") ? (kf / "depth") : fs::path{};
    return true;
}

ColmapScene load_polycam_keyframes_impl(
    MetalContext& ctx,
    const fs::path& root,
    const SceneLoadOptions& opts) {
    fs::path img_dir, cam_dir, dep_dir;
    if (!has_polycam_keyframes(root, img_dir, cam_dir, dep_dir)) {
        throw std::runtime_error("Invalid Polycam keyframes layout at: " + root.string());
    }
    const fs::path masks_folder = resolve_masks_dir(root, opts);
    const fs::path explicit_depths = (!opts.depths_dir.empty()) ? resolve_depths_dir(root, opts) : dep_dir;
    const auto manifest_mask_map = (opts.masks_dir != "none")
        ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
        : std::unordered_map<std::string, std::string>{};

    std::vector<fs::path> cam_files;
    for (const auto& e : fs::directory_iterator(cam_dir)) {
        if (e.is_regular_file() && to_lower(e.path().extension().string()) == ".json") {
            cam_files.push_back(e.path());
        }
    }
    std::sort(cam_files.begin(), cam_files.end());
    if (cam_files.empty()) {
        throw std::runtime_error("No camera JSON files found in Polycam keyframes: " + cam_dir.string());
    }

    ColmapScene scene;
    scene.dataset_type = "Polycam";
    std::vector<ColmapView> train_views, test_views;

    for (size_t i = 0; i < cam_files.size(); ++i) {
        @autoreleasepool {
            const fs::path& cf = cam_files[i];
            const std::string stem = cf.stem().string();
            fs::path img_path;
            for (const char* ext : {".jpg", ".jpeg", ".png"}) {
                fs::path cand = img_dir / (stem + ext);
                if (fs::is_regular_file(cand)) { img_path = cand; break; }
            }
            if (img_path.empty()) continue;

            NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:cf.c_str()]];
            if (!data) continue;
            id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![obj isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary* d = (NSDictionary*)obj;

            const uint32_t raw_w = static_cast<uint32_t>(json_num(d, @"width", 0.0));
            const uint32_t raw_h = static_cast<uint32_t>(json_num(d, @"height", 0.0));
            const double fx = json_num(d, @"fx", 0.0);
            const double fy = json_num(d, @"fy", fx);
            const double cx = json_num(d, @"cx", 0.5 * double(raw_w));
            const double cy = json_num(d, @"cy", 0.5 * double(raw_h));
            if (raw_w == 0u || raw_h == 0u || !(fx > 1.0) || !(fy > 1.0)) continue;

            // Polycam t_00..t_23 is OpenGL camera-to-world [R | pos] (right +X, up +Y, back +Z).
            const double c2w[3][4] = {
                {json_num(d, @"t_00", 1.0), json_num(d, @"t_01", 0.0), json_num(d, @"t_02", 0.0), json_num(d, @"t_03", 0.0)},
                {json_num(d, @"t_10", 0.0), json_num(d, @"t_11", 1.0), json_num(d, @"t_12", 0.0), json_num(d, @"t_13", 0.0)},
                {json_num(d, @"t_20", 0.0), json_num(d, @"t_21", 0.0), json_num(d, @"t_22", 1.0), json_num(d, @"t_23", 0.0)},
            };
            const double R_c2w[3][3] = {
                {c2w[0][0], -c2w[0][1], -c2w[0][2]},
                {c2w[1][0], -c2w[1][1], -c2w[1][2]},
                {c2w[2][0], -c2w[2][1], -c2w[2][2]},
            };
            const double pos[3] = {c2w[0][3], c2w[1][3], c2w[2][3]};
            double Rwc[3][3] = {};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    Rwc[r][c] = R_c2w[c][r];
            const double twc[3] = {
                -(Rwc[0][0] * pos[0] + Rwc[0][1] * pos[1] + Rwc[0][2] * pos[2]),
                -(Rwc[1][0] * pos[0] + Rwc[1][1] * pos[1] + Rwc[1][2] * pos[2]),
                -(Rwc[2][0] * pos[0] + Rwc[2][1] * pos[1] + Rwc[2][2] * pos[2]),
            };

            uint32_t req_w = raw_w, req_h = raw_h;
            compute_target_dims(raw_w, raw_h, opts.resolution, false, req_w, req_h);
            const bool needs_remap = !opts.native_principal_point && has_offcenter_principal_point(raw_w, raw_h, cx, cy);
            const bool do_undistort = opts.undistort && needs_remap;

            ColmapView v;
            v.id = static_cast<int>(train_views.size() + test_views.size());
            v.name = img_path.filename().string();
            v.stem = stem;
            v.image_path = img_path.string();
            if (opts.masks_dir != "none") {
                const std::string canon_img = fs::weakly_canonical(v.image_path).string();
                auto mit = manifest_mask_map.find(canon_img);
                if (mit != manifest_mask_map.end()) v.mask_path = mit->second;
                else v.mask_path = resolve_mask_path(masks_folder, v.name);
            }
            if (!explicit_depths.empty()) {
                v.depth_path = resolve_depth_path(explicit_depths, v.name);
            }
            v.depth_scale = opts.depth_scale;
            v.json_depth_unit_scale = 0.001f;  // Polycam uint16 PNG depth is millimeters.
            v.dist_model_id = 1;
            v.needs_undistort = do_undistort;
            v.use_alpha_mask = opts.alpha_masks;
            v.invert_mask = opts.invert_masks;
            v.gpu_image_prep = opts.gpu_image_prep;
            v.raw_width = raw_w;
            v.raw_height = raw_h;
            v.raw_fx = fx;
            v.raw_fy = fy;
            v.raw_cx = cx;
            v.raw_cy = cy;

            decode_raw_view(ctx, v.image_path, v.mask_path, req_w, req_h,
                            false, v.use_alpha_mask, v.invert_mask,
                            v.needs_undistort, v.dist_model_id,
                            v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                            v.width, v.height, v.image_chw, v.mask_chw, v.has_mask, v.valid_pixels,
                            v.gpu_image_prep);
            if (!v.depth_path.empty()) {
                decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                       v.width, v.height, v.needs_undistort, v.dist_model_id,
                                       v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                       v.has_mask ? v.mask_chw.data_as<uint8_t>() : nullptr,
                                       v.depth_f32, v.has_depth, 0u, 0u, "", v.gpu_image_prep);
            }
            if (v.has_mask) ++scene.masked_view_count;
            if (v.has_depth) {
                ++scene.depth_view_count;
                if (v.depth_is_metric) scene.has_metric_depth = true;
            }
            if (v.needs_undistort) ++scene.undistorted_view_count;

            v.fx = fx * (double(v.width) / double(raw_w));
            v.fy = fy * (double(v.height) / double(raw_h));
            write_viewmatrix_from_Rwc_t(Rwc, twc, v);
            if (!v.needs_undistort && opts.native_principal_point && raw_w > 0u && raw_h > 0u) {
                v.camera.cx_offset_frac = static_cast<float>((cx - 0.5 * double(raw_w - 1u)) / double(raw_w));
                v.camera.cy_offset_frac = static_cast<float>((cy - 0.5 * double(raw_h - 1u)) / double(raw_h));
            }

            const bool is_test = opts.eval_split && (v.id % 8 == 0);
            build_view_mips_and_maybe_release(ctx, v, !is_test, opts.image_cache_mb, v.gpu_image_prep);
            if (is_test) test_views.push_back(std::move(v));
            else train_views.push_back(std::move(v));
        }
    }

    if (train_views.empty()) {
        throw std::runtime_error("No usable RGB+camera pairs found in Polycam capture: " + root.string());
    }
    finalize_scene_extent(scene, std::move(train_views), std::move(test_views));
    if (fs::is_regular_file(root / "points3D.ply")) {
        read_points3d_ply((root / "points3D.ply").string(), scene.points_xyz, scene.points_rgb);
    } else {
        init_points_from_depth_or_random(scene);
    }
    return scene;
}

ColmapScene load_record3d_impl(
    MetalContext& ctx,
    const fs::path& root,
    const SceneLoadOptions& opts) {
    const fs::path meta_path = root / "metadata";
    const fs::path rgbd_dir = root / "rgbd";
    if (!fs::is_regular_file(meta_path) || !fs::is_directory(rgbd_dir)) {
        throw std::runtime_error("Invalid Record3D layout (expected metadata + rgbd/): " + root.string());
    }
    const fs::path masks_folder = resolve_masks_dir(root, opts);
    const fs::path explicit_depths = (!opts.depths_dir.empty()) ? resolve_depths_dir(root, opts) : fs::path{};
    const auto manifest_mask_map = (opts.masks_dir != "none")
        ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
        : std::unordered_map<std::string, std::string>{};

    ColmapScene scene;
    scene.dataset_type = "Record3D";
    std::vector<ColmapView> train_views, test_views;

    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:meta_path.c_str()]];
        if (!data) throw std::runtime_error("Failed to read Record3D metadata: " + meta_path.string());
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            throw std::runtime_error("Invalid Record3D metadata JSON: " + meta_path.string());
        }
        NSDictionary* meta = (NSDictionary*)obj;
        const uint32_t raw_w = static_cast<uint32_t>(json_num(meta, @"w", 0.0));
        const uint32_t raw_h = static_cast<uint32_t>(json_num(meta, @"h", 0.0));
        const uint32_t dw = static_cast<uint32_t>(json_num(meta, @"dw", double(raw_w)));
        const uint32_t dh = static_cast<uint32_t>(json_num(meta, @"dh", double(raw_h)));

        id k_obj = meta[@"K"];
        if (![k_obj isKindOfClass:[NSArray class]] || [k_obj count] < 9) {
            throw std::runtime_error("Record3D metadata missing 3x3 column-major K matrix");
        }
        NSArray* k_arr = (NSArray*)k_obj;
        const double fx = [k_arr[0] doubleValue];
        const double fy = [k_arr[4] doubleValue];
        const double cx = [k_arr[6] doubleValue];
        const double cy = [k_arr[7] doubleValue];
        if (raw_w == 0u || raw_h == 0u || !(fx > 1.0) || !(fy > 1.0)) {
            throw std::runtime_error("Record3D metadata has invalid image size or intrinsics");
        }

        id poses_obj = meta[@"poses"];
        if (![poses_obj isKindOfClass:[NSArray class]] || [poses_obj count] == 0) {
            throw std::runtime_error("Record3D metadata missing 'poses' array");
        }
        NSArray* poses = (NSArray*)poses_obj;

        uint32_t req_w = raw_w, req_h = raw_h;
        compute_target_dims(raw_w, raw_h, opts.resolution, false, req_w, req_h);
        const bool needs_remap = !opts.native_principal_point && has_offcenter_principal_point(raw_w, raw_h, cx, cy);
        const bool do_undistort = opts.undistort && needs_remap;

        for (NSUInteger i = 0; i < [poses count]; ++i) {
            @autoreleasepool {
                fs::path img_path;
                const std::string idx_str = std::to_string(i);
                for (const char* ext : {".jpg", ".jpeg", ".png"}) {
                    fs::path cand = rgbd_dir / (idx_str + ext);
                    if (fs::is_regular_file(cand)) { img_path = cand; break; }
                }
                if (img_path.empty()) continue;

                id p_obj = poses[i];
                if (![p_obj isKindOfClass:[NSArray class]] || [p_obj count] < 7) continue;
                NSArray* p = (NSArray*)p_obj;
                double qx = [p[0] doubleValue], qy = [p[1] doubleValue];
                double qz = [p[2] doubleValue], qw = [p[3] doubleValue];
                const double pos[3] = {[p[4] doubleValue], [p[5] doubleValue], [p[6] doubleValue]};
                const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
                if (qn > 1.0e-12) { qx /= qn; qy /= qn; qz /= qn; qw /= qn; }
                else { qx = qy = qz = 0.0; qw = 1.0; }

                // OpenGL c2w rotation from (qx, qy, qz, qw), then negate columns 1 & 2 for OpenCV c2w.
                const double R_gl[3][3] = {
                    {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)},
                    {2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)},
                    {2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)},
                };
                const double R_c2w[3][3] = {
                    {R_gl[0][0], -R_gl[0][1], -R_gl[0][2]},
                    {R_gl[1][0], -R_gl[1][1], -R_gl[1][2]},
                    {R_gl[2][0], -R_gl[2][1], -R_gl[2][2]},
                };
                double Rwc[3][3] = {};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        Rwc[r][c] = R_c2w[c][r];
                const double twc[3] = {
                    -(Rwc[0][0] * pos[0] + Rwc[0][1] * pos[1] + Rwc[0][2] * pos[2]),
                    -(Rwc[1][0] * pos[0] + Rwc[1][1] * pos[1] + Rwc[1][2] * pos[2]),
                    -(Rwc[2][0] * pos[0] + Rwc[2][1] * pos[1] + Rwc[2][2] * pos[2]),
                };

                ColmapView v;
                v.id = static_cast<int>(train_views.size() + test_views.size());
                v.name = img_path.filename().string();
                v.stem = idx_str;
                v.image_path = img_path.string();
                if (opts.masks_dir != "none") {
                    const std::string canon_img = fs::weakly_canonical(v.image_path).string();
                    auto mit = manifest_mask_map.find(canon_img);
                    if (mit != manifest_mask_map.end()) v.mask_path = mit->second;
                    else v.mask_path = resolve_mask_path(masks_folder, v.name);
                }
                if (opts.depths_dir != "none") {
                    if (!explicit_depths.empty()) {
                        fs::path dep_cand = explicit_depths / (idx_str + ".depth");
                        if (fs::is_regular_file(dep_cand)) {
                            v.depth_path = dep_cand.string();
                        } else {
                            v.depth_path = resolve_depth_path(explicit_depths, v.name);
                        }
                        if (to_lower(fs::path(v.depth_path).extension().string()) == ".depth") {
                            v.raw_depth_w = dw;
                            v.raw_depth_h = dh;
                        }
                    } else {
                        fs::path dep_cand = rgbd_dir / (idx_str + ".depth");
                        if (fs::is_regular_file(dep_cand)) {
                            v.depth_path = dep_cand.string();
                            v.raw_depth_w = dw;
                            v.raw_depth_h = dh;
                        }
                    }
                }
                v.depth_scale = opts.depth_scale;
                v.dist_model_id = 1;
                v.needs_undistort = do_undistort;
                v.use_alpha_mask = opts.alpha_masks;
                v.invert_mask = opts.invert_masks;
                v.gpu_image_prep = opts.gpu_image_prep;
                v.raw_width = raw_w;
                v.raw_height = raw_h;
                v.raw_fx = fx;
                v.raw_fy = fy;
                v.raw_cx = cx;
                v.raw_cy = cy;

                decode_raw_view(ctx, v.image_path, v.mask_path, req_w, req_h,
                                false, v.use_alpha_mask, v.invert_mask,
                                v.needs_undistort, v.dist_model_id,
                                v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                v.width, v.height, v.image_chw, v.mask_chw, v.has_mask, v.valid_pixels,
                                v.gpu_image_prep);
                if (!v.depth_path.empty()) {
                    decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                           v.width, v.height, v.needs_undistort, v.dist_model_id,
                                           v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                           v.has_mask ? v.mask_chw.data_as<uint8_t>() : nullptr,
                                           v.depth_f32, v.has_depth, v.raw_depth_w, v.raw_depth_h, "", v.gpu_image_prep);
                }
                if (v.has_mask) ++scene.masked_view_count;
                if (v.has_depth) ++scene.depth_view_count;
                if (v.needs_undistort) ++scene.undistorted_view_count;

                v.fx = fx * (double(v.width) / double(raw_w));
                v.fy = fy * (double(v.height) / double(raw_h));
                write_viewmatrix_from_Rwc_t(Rwc, twc, v);
                if (!v.needs_undistort && opts.native_principal_point && raw_w > 0u && raw_h > 0u) {
                    v.camera.cx_offset_frac = static_cast<float>((cx - 0.5 * double(raw_w - 1u)) / double(raw_w));
                    v.camera.cy_offset_frac = static_cast<float>((cy - 0.5 * double(raw_h - 1u)) / double(raw_h));
                }

                const bool is_test = opts.eval_split && (v.id % 8 == 0);
                build_view_mips_and_maybe_release(ctx, v, !is_test, opts.image_cache_mb, v.gpu_image_prep);
                if (is_test) test_views.push_back(std::move(v));
                else train_views.push_back(std::move(v));
            }
        }
    }

    if (train_views.empty()) {
        throw std::runtime_error("No usable RGB frames found in Record3D export: " + root.string());
    }
    finalize_scene_extent(scene, std::move(train_views), std::move(test_views));
    init_points_from_depth_or_random(scene);
    return scene;
}

ColmapScene load_arquickscan_impl(
    MetalContext& ctx,
    const fs::path& root_or_json,
    const SceneLoadOptions& opts) {
    const fs::path root = fs::is_directory(root_or_json) ? root_or_json : root_or_json.parent_path();
    const fs::path manifest_path = fs::is_regular_file(root_or_json) ? root_or_json : (root / "ARQuickScan.json");
    if (!fs::is_regular_file(manifest_path)) {
        throw std::runtime_error("ARQuickScan.json not found at: " + manifest_path.string());
    }
    const fs::path masks_folder = resolve_masks_dir(root, opts);
    const fs::path explicit_depths = (!opts.depths_dir.empty()) ? resolve_depths_dir(root, opts) : fs::path{};
    const auto manifest_mask_map = (opts.masks_dir != "none")
        ? load_manifest_path_map(masks_folder, ".birefnet_cache_manifest.json", "mask_map")
        : std::unordered_map<std::string, std::string>{};

    ColmapScene scene;
    scene.dataset_type = "PlinthQuickScan";
    // ARKit world +Y is up, so gravity is (0, -1, 0) in ARKit world coordinates.
    scene.world_gravity = {0.0, -1.0, 0.0};
    std::vector<ColmapView> train_views, test_views;

    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest_path.c_str()]];
        if (!data) throw std::runtime_error("Failed to read ARQuickScan.json: " + manifest_path.string());
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            throw std::runtime_error("Invalid ARQuickScan.json: " + manifest_path.string());
        }
        NSDictionary* manifest = (NSDictionary*)obj;
        id frames_obj = manifest[@"frames"];
        if (![frames_obj isKindOfClass:[NSArray class]] || [frames_obj count] == 0) {
            throw std::runtime_error("ARQuickScan.json missing non-empty 'frames' array");
        }
        NSArray* frames = (NSArray*)frames_obj;

        for (NSUInteger i = 0; i < [frames count]; ++i) {
            @autoreleasepool {
                id f_obj = frames[i];
                if (![f_obj isKindOfClass:[NSDictionary class]]) continue;
                NSDictionary* fd = (NSDictionary*)f_obj;

                const std::string img_name = json_str(fd, @"imageFilename");
                if (img_name.empty()) continue;
                const fs::path img_path = root / img_name;
                if (!fs::is_regular_file(img_path)) continue;

                const uint32_t raw_w = static_cast<uint32_t>(json_num(fd, @"imageWidth", 0.0));
                const uint32_t raw_h = static_cast<uint32_t>(json_num(fd, @"imageHeight", 0.0));
                const uint32_t dw = static_cast<uint32_t>(json_num(fd, @"depthWidth", 0.0));
                const uint32_t dh = static_cast<uint32_t>(json_num(fd, @"depthHeight", 0.0));

                id k_obj = fd[@"intrinsics"];
                id t_obj = fd[@"cameraTransform"];
                if (![k_obj isKindOfClass:[NSArray class]] || [k_obj count] < 9 ||
                    ![t_obj isKindOfClass:[NSArray class]] || [t_obj count] < 16) {
                    continue;
                }
                NSArray* k_arr = (NSArray*)k_obj;
                NSArray* t_arr = (NSArray*)t_obj;
                // Column-major 3x3 intrinsics.
                const double fx = [k_arr[0] doubleValue];
                const double fy = [k_arr[4] doubleValue];
                const double cx = [k_arr[6] doubleValue];
                const double cy = [k_arr[7] doubleValue];
                if (raw_w == 0u || raw_h == 0u || !(fx > 1.0) || !(fy > 1.0)) continue;

                // Column-major 4x4 ARKit camera-to-world (OpenGL convention).
                double R_gl[3][3] = {};
                for (int c = 0; c < 3; ++c) {
                    for (int r = 0; r < 3; ++r) {
                        R_gl[r][c] = [t_arr[c * 4 + r] doubleValue];
                    }
                }
                const double pos[3] = {
                    [t_arr[12] doubleValue],
                    [t_arr[13] doubleValue],
                    [t_arr[14] doubleValue],
                };
                // Negate columns 1 (up) and 2 (back) to convert OpenGL c2w -> OpenCV c2w.
                const double R_c2w[3][3] = {
                    {R_gl[0][0], -R_gl[0][1], -R_gl[0][2]},
                    {R_gl[1][0], -R_gl[1][1], -R_gl[1][2]},
                    {R_gl[2][0], -R_gl[2][1], -R_gl[2][2]},
                };
                double Rwc[3][3] = {};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        Rwc[r][c] = R_c2w[c][r];
                const double twc[3] = {
                    -(Rwc[0][0] * pos[0] + Rwc[0][1] * pos[1] + Rwc[0][2] * pos[2]),
                    -(Rwc[1][0] * pos[0] + Rwc[1][1] * pos[1] + Rwc[1][2] * pos[2]),
                    -(Rwc[2][0] * pos[0] + Rwc[2][1] * pos[1] + Rwc[2][2] * pos[2]),
                };

                uint32_t req_w = raw_w, req_h = raw_h;
                compute_target_dims(raw_w, raw_h, opts.resolution, false, req_w, req_h);
                const bool needs_remap = !opts.native_principal_point && has_offcenter_principal_point(raw_w, raw_h, cx, cy);
                const bool do_undistort = opts.undistort && needs_remap;

                ColmapView v;
                v.id = static_cast<int>(train_views.size() + test_views.size());
                v.name = img_name;
                v.stem = fs::path(img_name).stem().string();
                v.image_path = img_path.string();
                if (opts.masks_dir != "none") {
                    const std::string canon_img = fs::weakly_canonical(v.image_path).string();
                    auto mit = manifest_mask_map.find(canon_img);
                    if (mit != manifest_mask_map.end()) v.mask_path = mit->second;
                    else v.mask_path = resolve_mask_path(masks_folder, v.name);
                }
                if (opts.depths_dir != "none") {
                    if (!explicit_depths.empty()) {
                        v.depth_path = resolve_depth_path(explicit_depths, v.name);
                    } else {
                        const std::string sm_dep = json_str(fd, @"smoothedDepthFilename");
                        const std::string sm_conf = json_str(fd, @"smoothedConfidenceFilename");
                        const std::string raw_dep = json_str(fd, @"depthFilename");
                        const std::string raw_conf = json_str(fd, @"confidenceFilename");
                        if (!sm_dep.empty() && !sm_conf.empty() &&
                            fs::is_regular_file(root / sm_dep) && fs::is_regular_file(root / sm_conf)) {
                            v.depth_path = (root / sm_dep).string();
                            v.depth_conf_path = (root / sm_conf).string();
                            v.raw_depth_w = dw;
                            v.raw_depth_h = dh;
                            v.depth_is_metric = true;
                        } else if (!raw_dep.empty() && fs::is_regular_file(root / raw_dep)) {
                            v.depth_path = (root / raw_dep).string();
                            if (!raw_conf.empty() && fs::is_regular_file(root / raw_conf)) {
                                v.depth_conf_path = (root / raw_conf).string();
                            }
                            v.raw_depth_w = dw;
                            v.raw_depth_h = dh;
                            v.depth_is_metric = true;
                        }
                    }
                }
                v.depth_scale = opts.depth_scale;
                v.dist_model_id = 1;
                v.needs_undistort = do_undistort;
                v.use_alpha_mask = opts.alpha_masks;
                v.invert_mask = opts.invert_masks;
                v.gpu_image_prep = opts.gpu_image_prep;
                v.raw_width = raw_w;
                v.raw_height = raw_h;
                v.raw_fx = fx;
                v.raw_fy = fy;
                v.raw_cx = cx;
                v.raw_cy = cy;

                // Gravity in OpenCV camera frame: g_cam = R_w2c * (0, -1, 0).
                v.gravity_cam = {-Rwc[0][1], -Rwc[1][1], -Rwc[2][1]};
                v.has_gravity = true;
                ++scene.gravity_view_count;

                decode_raw_view(ctx, v.image_path, v.mask_path, req_w, req_h,
                                false, v.use_alpha_mask, v.invert_mask,
                                v.needs_undistort, v.dist_model_id,
                                v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                v.width, v.height, v.image_chw, v.mask_chw, v.has_mask, v.valid_pixels,
                                v.gpu_image_prep);
                if (!v.depth_path.empty()) {
                    decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                           v.width, v.height, v.needs_undistort, v.dist_model_id,
                                           v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                           v.has_mask ? v.mask_chw.data_as<uint8_t>() : nullptr,
                                           v.depth_f32, v.has_depth, v.raw_depth_w, v.raw_depth_h, v.depth_conf_path,
                                           v.gpu_image_prep);
                }
                if (v.has_mask) ++scene.masked_view_count;
                if (v.has_depth) {
                    ++scene.depth_view_count;
                    if (v.depth_is_metric) scene.has_metric_depth = true;
                }
                if (v.needs_undistort) ++scene.undistorted_view_count;

                v.fx = fx * (double(v.width) / double(raw_w));
                v.fy = fy * (double(v.height) / double(raw_h));
                write_viewmatrix_from_Rwc_t(Rwc, twc, v);
                if (!v.needs_undistort && opts.native_principal_point && raw_w > 0u && raw_h > 0u) {
                    v.camera.cx_offset_frac = static_cast<float>((cx - 0.5 * double(raw_w - 1u)) / double(raw_w));
                    v.camera.cy_offset_frac = static_cast<float>((cy - 0.5 * double(raw_h - 1u)) / double(raw_h));
                }

                const bool is_test = opts.eval_split && (v.id % 8 == 0);
                build_view_mips_and_maybe_release(ctx, v, !is_test, opts.image_cache_mb, v.gpu_image_prep);
                if (is_test) test_views.push_back(std::move(v));
                else train_views.push_back(std::move(v));
            }
        }
    }

    if (train_views.empty()) {
        throw std::runtime_error("No usable frames found in ARQuickScan.json: " + manifest_path.string());
    }
    finalize_scene_extent(scene, std::move(train_views), std::move(test_views));
    init_points_from_depth_or_random(scene);
    return scene;
}

}  // namespace

void decode_view_full_res(
    MetalContext& ctx,
    const ColmapView& v,
    MetalBuffer& out_img,
    MetalBuffer& out_mask,
    uint32_t& out_valid_pixels,
    bool* out_has_mask,
    MetalBuffer* out_depth,
    bool* out_has_depth) {
    uint32_t w = 0, h = 0;
    bool has_mask = false;
    decode_raw_view(ctx, v.image_path, v.mask_path, v.width, v.height,
                    v.keep_native_size, v.use_alpha_mask, v.invert_mask,
                    v.needs_undistort, v.dist_model_id,
                    v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                    w, h, out_img, out_mask, has_mask, out_valid_pixels, v.gpu_image_prep);
    if (out_has_mask) *out_has_mask = has_mask;
    if (out_depth) {
        bool has_depth = false;
        if (!v.depth_path.empty()) {
            decode_and_align_depth(ctx, v.depth_path, v.depth_scale, v.json_depth_unit_scale, v.json_depth_scale,
                                   w, h, v.needs_undistort, v.dist_model_id,
                                   v.raw_width, v.raw_height, v.raw_fx, v.raw_fy, v.raw_cx, v.raw_cy, v.dist_params,
                                   has_mask ? out_mask.data_as<uint8_t>() : nullptr,
                                   *out_depth, has_depth, v.raw_depth_w, v.raw_depth_h, v.depth_conf_path,
                                   v.gpu_image_prep);
        } else {
            *out_depth = MetalBuffer{};
        }
        if (out_has_depth) *out_has_depth = has_depth;
    }
}

void ViewImageCache::evict_if_needed() {
    while (used_bytes_ > max_bytes_ && lru_.size() > 1u) {
        auto& back = lru_.back();
        used_bytes_ -= back.second->bytes;
        map_.erase(back.first);
        lru_.pop_back();
    }
}

namespace {

static void build_exposure_lut(float gain, uint8_t lut[256]) {
    if (std::abs(gain - 1.0f) < 1e-4f) {
        for (int i = 0; i < 256; ++i) lut[i] = static_cast<uint8_t>(i);
        return;
    }
    for (int i = 0; i < 256; ++i) {
        const float s = float(i) / 255.0f;
        const float lin = (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
        const float raw = lin * gain;
        float out_lin = raw;
        // Continuous highlight-preserving soft shoulder when boosting (gain > 1.0),
        // blending smoothly from identity-clipped at gain=1.0 to full shoulder at gain>=1.25.
        if (gain > 1.0f && raw > 0.8f) {
            const float x = raw - 0.8f;
            const float sh = 0.8f + 0.2f * (x / (x + 0.2f));
            const float clamped = std::min(raw, 1.0f);
            const float w = std::clamp((gain - 1.0f) / 0.25f, 0.0f, 1.0f);
            out_lin = clamped + w * (sh - clamped);
        }
        out_lin = std::clamp(out_lin, 0.0f, 1.0f);
        const float out_s = (out_lin <= 0.0031308f)
            ? (12.92f * out_lin)
            : (1.055f * std::pow(out_lin, 1.0f / 2.4f) - 0.055f);
        lut[i] = static_cast<uint8_t>(std::clamp(std::lround(out_s * 255.0f), 0l, 255l));
    }
}

static void apply_lut_to_buffer(MetalBuffer& buf, const uint8_t lut[256]) {
    if (!buf.valid()) return;
    uint8_t* p = buf.data_as<uint8_t>();
    const size_t n = buf.size_bytes();
    for (size_t i = 0; i < n; ++i) p[i] = lut[p[i]];
}

static void apply_per_channel_lut_chw(
    MetalBuffer& buf, uint32_t w, uint32_t h,
    const std::array<std::array<uint8_t, 256>, 3>& lut) {
    if (!buf.valid() || w == 0u || h == 0u) return;
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (buf.size_bytes() < plane * 3u) return;
    uint8_t* p = buf.data_as<uint8_t>();
    for (size_t c = 0; c < 3u; ++c) {
        uint8_t* ch = p + c * plane;
        const auto& cl = lut[c];
        for (size_t i = 0; i < plane; ++i) ch[i] = cl[ch[i]];
    }
}

static std::string json_escape_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += kHex[(c >> 4) & 0x0f];
                    out += kHex[c & 0x0f];
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

}  // namespace

ViewImageCache::Handle ViewImageCache::acquire_full_res(MetalContext& ctx, const ColmapView& v) {
    Handle h{};
    if (v.image_chw.valid()) {
        h.img = &v.image_chw;
        h.mask = v.has_mask ? &v.mask_chw : nullptr;
        h.depth = v.has_depth ? &v.depth_f32 : nullptr;
        h.valid_pixels = v.valid_pixels;
        return h;
    }

    auto it = map_.find(&v);
    if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        const auto& e = it->second->second;
        h.img = &e->img;
        h.mask = e->has_mask ? &e->mask : nullptr;
        h.depth = e->has_depth ? &e->depth : nullptr;
        h.valid_pixels = e->valid_pixels;
        h.pin = e;
        return h;
    }

    auto e = std::make_shared<Entry>();
    decode_view_full_res(ctx, v, e->img, e->mask, e->valid_pixels, &e->has_mask, &e->depth, &e->has_depth);
    if (std::abs(v.exif_exposure_gain - 1.0f) >= 1e-4f) {
        uint8_t lut[256];
        build_exposure_lut(v.exif_exposure_gain, lut);
        apply_lut_to_buffer(e->img, lut);
    }
    if (v.has_color_match_lut) {
        apply_per_channel_lut_chw(e->img, v.width, v.height, v.color_match_lut);
    }
    e->bytes = e->img.size_bytes() + (e->has_mask ? e->mask.size_bytes() : 0u)
             + (e->has_depth ? e->depth.size_bytes() : 0u);
    used_bytes_ += e->bytes;
    lru_.emplace_front(&v, e);
    map_[&v] = lru_.begin();
    evict_if_needed();

    h.img = &e->img;
    h.mask = e->has_mask ? &e->mask : nullptr;
    h.depth = e->has_depth ? &e->depth : nullptr;
    h.valid_pixels = e->valid_pixels;
    h.pin = std::move(e);
    return h;
}

void ViewImageCache::get_full_res(
    MetalContext& ctx,
    const ColmapView& v,
    const MetalBuffer*& out_img,
    const MetalBuffer*& out_mask,
    uint32_t& out_valid_pixels) {
    const Handle h = acquire_full_res(ctx, v);
    out_img = h.img;
    out_mask = h.mask;
    out_valid_pixels = h.valid_pixels;
}

bool resolve_colmap_sparse_dir(const std::string& root_dir, std::string& out_sparse_dir, bool& out_is_binary) {
    return has_sparse_colmap(fs::path(root_dir), out_sparse_dir, out_is_binary);
}

ColmapScene load_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const SceneLoadOptions& opts) {
    const fs::path p(source_path);
    if (fs::is_regular_file(p) && to_lower(p.extension().string()) == ".json") {
        if (to_lower(p.filename().string()) == "arquickscan.json") {
            return load_arquickscan_impl(ctx, p, opts);
        }
        return load_transforms_impl(ctx, p, opts);
    }

    if (fs::is_regular_file(p / "ARQuickScan.json")) {
        return load_arquickscan_impl(ctx, p, opts);
    }
    std::string sparse_dir;
    bool is_binary = true;
    if (has_sparse_colmap(p, sparse_dir, is_binary)) {
        return load_colmap_impl(ctx, source_path, sparse_dir, is_binary, opts);
    }
    if (fs::is_regular_file(p / "transforms.json") || fs::is_regular_file(p / "transforms_train.json")) {
        return load_transforms_impl(ctx, p, opts);
    }
    fs::path pk_img, pk_cam, pk_dep;
    if (has_polycam_keyframes(p, pk_img, pk_cam, pk_dep)) {
        return load_polycam_keyframes_impl(ctx, p, opts);
    }
    if (fs::is_regular_file(p / "metadata") && fs::is_directory(p / "rgbd")) {
        return load_record3d_impl(ctx, p, opts);
    }
    throw std::runtime_error(
        "Could not find COLMAP, transforms.json, Polycam keyframes/, or Record3D metadata+rgbd/ under " + source_path);
}

ColmapScene load_colmap_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const std::string& images_dir,
    int resolution_arg,
    bool eval_split) {
    SceneLoadOptions opts{};
    opts.images_dir = images_dir;
    opts.resolution = resolution_arg;
    opts.eval_split = eval_split;
    return load_scene(ctx, source_path, opts);
}

ExifExposureResult apply_exif_exposure_normalization(ColmapScene& scene) {
    ExifExposureResult res{};
    if (scene.train_views.size() < 2) return res;

    // Load optional plinth_meta.json from parent of first view's image directory for re-encoded JPEGs.
    std::unordered_map<std::string, double> meta_ev_by_name;
    std::unordered_map<std::string, double> meta_ev_by_stem;
    @autoreleasepool {
        if (!scene.train_views.empty() && !scene.train_views[0].image_path.empty()) {
            const fs::path img_p(scene.train_views[0].image_path);
            for (const fs::path& cand : {img_p.parent_path().parent_path() / "plinth_meta.json",
                                         img_p.parent_path() / "plinth_meta.json"}) {
                if (!fs::is_regular_file(cand)) continue;
                NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:cand.c_str()]];
                if (!data) continue;
                NSDictionary* pm = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                if (![pm isKindOfClass:[NSDictionary class]]) continue;
                NSDictionary* bn = [pm[@"by_name"] isKindOfClass:[NSDictionary class]] ? pm[@"by_name"] : nil;
                for (NSString* k in bn) {
                    NSDictionary* e = bn[k];
                    if ([e isKindOfClass:[NSDictionary class]] && [e[@"has_exposure"] boolValue]) {
                        meta_ev_by_name[[k UTF8String]] = [e[@"ev100"] doubleValue];
                    }
                }
                NSDictionary* bs = [pm[@"by_stem"] isKindOfClass:[NSDictionary class]] ? pm[@"by_stem"] : nil;
                for (NSString* k in bs) {
                    NSDictionary* e = bs[k];
                    if ([e isKindOfClass:[NSDictionary class]] && [e[@"has_exposure"] boolValue]) {
                        meta_ev_by_stem[[k UTF8String]] = [e[@"ev100"] doubleValue];
                    }
                }
                break;
            }
        }
    }

    auto read_ev = [&](const ColmapView& v, double& out_ev) -> bool {
        if (v.image_path.empty()) return false;
        const auto m = probe_heic_capture(v.image_path);
        if (m.has_exposure && std::isfinite(m.ev100)) {
            out_ev = m.ev100;
            return true;
        }
        const fs::path p(v.image_path);
        auto itn = meta_ev_by_name.find(p.filename().string());
        if (itn != meta_ev_by_name.end() && std::isfinite(itn->second)) {
            out_ev = itn->second;
            return true;
        }
        auto its = meta_ev_by_stem.find(p.stem().string());
        if (its != meta_ev_by_stem.end() && std::isfinite(its->second)) {
            out_ev = its->second;
            return true;
        }
        return false;
    };

    std::vector<double> evs(scene.train_views.size(), 0.0);
    std::vector<uint8_t> has_ev(scene.train_views.size(), 0u);
    std::vector<double> valid_evs;
    for (size_t i = 0; i < scene.train_views.size(); ++i) {
        double ev = 0.0;
        if (read_ev(scene.train_views[i], ev)) {
            evs[i] = ev;
            has_ev[i] = 1u;
            valid_evs.push_back(ev);
        }
    }
    res.views_with_ev = valid_evs.size();
    if (valid_evs.size() < 2) return res;

    std::sort(valid_evs.begin(), valid_evs.end());
    const double spread = valid_evs.back() - valid_evs.front();
    const double ev_ref = valid_evs[valid_evs.size() / 2u];
    res.ref_ev100 = ev_ref;
    if (spread < 0.05) return res;

    float min_g = 1e9f, max_g = 0.0f;
    auto apply_view = [&](ColmapView& v, double ev) {
        // Higher EV100 means darker capture (shorter exposure / smaller aperture / lower ISO) -> boost by 2^(EV - EV_ref).
        const float g = std::clamp(static_cast<float>(std::exp2(ev - ev_ref)), 0.35f, 2.85f);
        v.exif_exposure_gain = g;
        min_g = std::min(min_g, g);
        max_g = std::max(max_g, g);
        uint8_t lut[256];
        build_exposure_lut(g, lut);
        apply_lut_to_buffer(v.image_chw, lut);
        apply_lut_to_buffer(v.image_chw_half, lut);
        apply_lut_to_buffer(v.image_chw_quarter, lut);
    };
    for (size_t i = 0; i < scene.train_views.size(); ++i) {
        if (!has_ev[i]) continue;
        apply_view(scene.train_views[i], evs[i]);
    }
    // Apply the exact same training-set reference EV to held-out test views so eval PSNR/SSIM stays aligned.
    for (auto& tv : scene.test_views) {
        double ev = 0.0;
        if (read_ev(tv, ev)) {
            apply_view(tv, ev);
            ++res.views_with_ev;
        }
    }
    res.applied = true;
    res.min_gain = min_g;
    res.max_gain = max_g;
    return res;
}

void save_instantgs_metadata(
    const std::string& model_dir,
    const ColmapScene& scene,
    float compact_box_mult,
    bool white_background,
    bool eval_split) {
    fs::create_directories(model_dir);

    {
        std::ofstream cfg(model_dir + "/config.json");
        cfg << "{\n"
            << "  \"cameras_extent\": " << scene.cameras_extent << ",\n"
            << "  \"compact_box_mult\": " << compact_box_mult << ",\n"
            << "  \"eval\": " << (eval_split ? "true" : "false") << ",\n"
            << "  \"white_background\": " << (white_background ? "true" : "false") << "\n"
            << "}\n";
    }

    std::vector<std::pair<const ColmapView*, const char*>> ordered;
    ordered.reserve(scene.test_views.size() + scene.train_views.size());
    for (const auto& v : scene.test_views) ordered.emplace_back(&v, "test");
    for (const auto& v : scene.train_views) ordered.emplace_back(&v, "train");

    std::ofstream cj(model_dir + "/cameras.json");
    cj << "[\n";
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto& v = *ordered[i].first;
        const char* split_label = ordered[i].second;
        const float cx = camera_cx_px(v.camera, v.width);
        const float cy = camera_cy_px(v.camera, v.height);
        cj << "  {\n"
           << "    \"id\": " << i << ",\n"
           << "    \"img_name\": \"" << json_escape_string(v.stem) << "\",\n"
           << "    \"split\": \"" << split_label << "\",\n"
           << "    \"width\": " << v.width << ",\n"
           << "    \"height\": " << v.height << ",\n"
           << "    \"position\": [" << v.position[0] << ", " << v.position[1] << ", " << v.position[2] << "],\n"
           << "    \"rotation\": [\n"
           << "      [" << v.rotation[0] << ", " << v.rotation[1] << ", " << v.rotation[2] << "],\n"
           << "      [" << v.rotation[3] << ", " << v.rotation[4] << ", " << v.rotation[5] << "],\n"
           << "      [" << v.rotation[6] << ", " << v.rotation[7] << ", " << v.rotation[8] << "]\n"
           << "    ],\n"
           << "    \"fx\": " << v.fx << ",\n"
           << "    \"fy\": " << v.fy << ",\n"
           << "    \"cx\": " << cx << ",\n"
           << "    \"cy\": " << cy << "\n"
           << "  }" << (i + 1 < ordered.size() ? "," : "") << "\n";
    }
    cj << "]\n";

    const size_t P = scene.points_xyz.size() / 3u;
    if (P > 0) {
        std::ofstream pf(model_dir + "/input.ply", std::ios::binary);
        pf << "ply\nformat binary_little_endian 1.0\n"
           << "element vertex " << P << "\n"
           << "property float x\nproperty float y\nproperty float z\n"
           << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           << "end_header\n";
        for (size_t i = 0; i < P; ++i) {
            pf.write(reinterpret_cast<const char*>(scene.points_xyz.data() + 3u * i), 3u * sizeof(float));
            const uint8_t rgb[3] = {
                static_cast<uint8_t>(std::clamp(scene.points_rgb[3u * i + 0u] * 255.0f, 0.0f, 255.0f)),
                static_cast<uint8_t>(std::clamp(scene.points_rgb[3u * i + 1u] * 255.0f, 0.0f, 255.0f)),
                static_cast<uint8_t>(std::clamp(scene.points_rgb[3u * i + 2u] * 255.0f, 0.0f, 255.0f))
            };
            pf.write(reinterpret_cast<const char*>(rgb), 3);
        }
    }
}

}  // namespace igs_metal
