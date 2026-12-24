#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "metal/cli/colmap_loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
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

int camera_model_id_from_name(const std::string& name) {
    if (name == "SIMPLE_PINHOLE") return 0;
    if (name == "PINHOLE") return 1;
    if (name == "SIMPLE_RADIAL") return 2;
    if (name == "RADIAL") return 3;
    if (name == "OPENCV") return 4;
    throw std::runtime_error("Unsupported COLMAP camera model: " + name);
}

int camera_model_num_params(int model_id) {
    switch (model_id) {
        case 0: return 3;  // SIMPLE_PINHOLE: f, cx, cy
        case 1: return 4;  // PINHOLE: fx, fy, cx, cy
        case 2: return 4;  // SIMPLE_RADIAL: f, cx, cy, k
        case 3: return 5;  // RADIAL: f, cx, cy, k1, k2
        case 4: return 8;  // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
        default: throw std::runtime_error("Unsupported COLMAP camera model id: " + std::to_string(model_id));
    }
}

std::string find_sparse_dir(const std::string& root, bool& out_is_binary) {
    const fs::path candidates[] = {fs::path(root) / "sparse" / "0", fs::path(root) / "sparse"};
    for (const auto& d : candidates) {
        if (fs::is_regular_file(d / "images.bin") && fs::is_regular_file(d / "cameras.bin")) {
            out_is_binary = true;
            return d.string();
        }
        if (fs::is_regular_file(d / "images.txt") && fs::is_regular_file(d / "cameras.txt")) {
            out_is_binary = false;
            return d.string();
        }
    }
    throw std::runtime_error("Could not find COLMAP cameras/images.{bin,txt} under " + root + "/sparse");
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
        // Skip the paired POINTS2D[] line.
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
        (void)read_val<uint64_t>(f);  // id
        const double x = read_val<double>(f);
        const double y = read_val<double>(f);
        const double z = read_val<double>(f);
        const uint8_t r = read_val<uint8_t>(f);
        const uint8_t g = read_val<uint8_t>(f);
        const uint8_t b = read_val<uint8_t>(f);
        (void)read_val<double>(f);  // error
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

void read_points3d_ply(const std::string& path, std::vector<float>& xyz, std::vector<float>& rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    std::string line;
    size_t count = 0;
    bool has_normals = false;
    bool in_vertex = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("element vertex ", 0) == 0) {
            count = static_cast<size_t>(std::stoull(line.substr(15)));
            in_vertex = true;
        } else if (line.rfind("element ", 0) == 0) {
            in_vertex = false;
        } else if (in_vertex && line.find(" nx") != std::string::npos) {
            has_normals = true;
        } else if (line == "end_header") {
            break;
        }
    }
    xyz.resize(count * 3u);
    rgb.resize(count * 3u);
    for (size_t i = 0; i < count; ++i) {
        float pos[3] = {};
        f.read(reinterpret_cast<char*>(pos), sizeof(pos));
        if (has_normals) {
            float nrm[3] = {};
            f.read(reinterpret_cast<char*>(nrm), sizeof(nrm));
        }
        uint8_t c[3] = {};
        f.read(reinterpret_cast<char*>(c), sizeof(c));
        xyz[3u * i + 0u] = pos[0]; xyz[3u * i + 1u] = pos[1]; xyz[3u * i + 2u] = pos[2];
        rgb[3u * i + 0u] = float(c[0]) / 255.0f;
        rgb[3u * i + 1u] = float(c[1]) / 255.0f;
        rgb[3u * i + 2u] = float(c[2]) / 255.0f;
    }
}

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string resolve_image_path(const fs::path& folder, const std::string& name) {
    const fs::path exact = folder / name;
    if (fs::is_regular_file(exact)) return exact.string();

    // Try case-insensitive extension / filename match inside the same parent directory.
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
        // Fallback: match stem with any supported image extension.
        const std::string want_stem = to_lower(target_rel.stem().string());
        for (const auto& entry : fs::directory_iterator(search_dir)) {
            if (!entry.is_regular_file()) continue;
            if (to_lower(entry.path().stem().string()) == want_stem) {
                return entry.path().string();
            }
        }
    }
    throw std::runtime_error("Image file not found: " + exact.string());
}

void downsample_2x_box_chw(
    const float* src, uint32_t sw, uint32_t sh,
    MetalContext& ctx, MetalBuffer& dst_buf, uint32_t& dw, uint32_t& dh) {
    dw = std::max(1u, sw / 2u);
    dh = std::max(1u, sh / 2u);
    const size_t s_plane = static_cast<size_t>(sw) * sh;
    const size_t d_plane = static_cast<size_t>(dw) * dh;
    dst_buf.resize(ctx.mtl_device(), d_plane * 3u * sizeof(float));
    float* dst = dst_buf.data_as<float>();
    for (uint32_t c = 0; c < 3u; ++c) {
        const float* sc = src + c * s_plane;
        float* dc = dst + c * d_plane;
        for (uint32_t y = 0; y < dh; ++y) {
            const uint32_t sy0 = std::min(sh - 1u, y * 2u);
            const uint32_t sy1 = std::min(sh - 1u, sy0 + 1u);
            for (uint32_t x = 0; x < dw; ++x) {
                const uint32_t sx0 = std::min(sw - 1u, x * 2u);
                const uint32_t sx1 = std::min(sw - 1u, sx0 + 1u);
                dc[y * dw + x] = 0.25f * (sc[sy0 * sw + sx0] + sc[sy0 * sw + sx1] +
                                          sc[sy1 * sw + sx0] + sc[sy1 * sw + sx1]);
            }
        }
    }
}

void decode_image_chw(
    const std::string& path,
    uint32_t req_w, uint32_t req_h,
    bool keep_native_size,
    MetalContext& ctx,
    MetalBuffer& out_buf,
    uint32_t& out_w, uint32_t& out_h) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) throw std::runtime_error("ImageIO failed to open: " + path);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("ImageIO failed to decode: " + path);

        const uint32_t target_w = keep_native_size ? static_cast<uint32_t>(CGImageGetWidth(img)) : req_w;
        const uint32_t target_h = keep_native_size ? static_cast<uint32_t>(CGImageGetHeight(img)) : req_h;
        out_w = target_w;
        out_h = target_h;

        std::vector<uint8_t> rgba(static_cast<size_t>(target_w) * target_h * 4u, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(
            rgba.data(), target_w, target_h, 8, static_cast<size_t>(target_w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) |
                static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGColorSpaceRelease(cs);
        if (!gc) {
            CGImageRelease(img);
            throw std::runtime_error("Failed to create CGContext for: " + path);
        }
        CGContextSetInterpolationQuality(gc, kCGInterpolationHigh);
        CGContextDrawImage(gc, CGRectMake(0, 0, target_w, target_h), img);
        CGContextRelease(gc);
        CGImageRelease(img);

        const size_t plane = static_cast<size_t>(target_w) * target_h;
        out_buf.resize(ctx.mtl_device(), plane * 3u * sizeof(float));
        float* dst = out_buf.data_as<float>();
        constexpr float inv255 = 1.0f / 255.0f;
        for (size_t i = 0; i < plane; ++i) {
            dst[i] = static_cast<float>(rgba[4u * i + 0u]) * inv255;
            dst[plane + i] = static_cast<float>(rgba[4u * i + 1u]) * inv255;
            dst[2u * plane + i] = static_cast<float>(rgba[4u * i + 2u]) * inv255;
        }
    }
}

}  // namespace

ColmapScene load_colmap_scene(
    MetalContext& ctx,
    const std::string& source_path,
    const std::string& images_dir,
    int resolution_arg,
    bool eval_split) {
    bool is_binary = true;
    const std::string sparse = find_sparse_dir(source_path, is_binary);
    const auto raw_cams = is_binary
        ? read_cameras_bin(sparse + "/cameras.bin")
        : read_cameras_txt(sparse + "/cameras.txt");
    auto raw_imgs = is_binary
        ? read_images_bin(sparse + "/images.bin")
        : read_images_txt(sparse + "/images.txt");

    // Sort by image stem (matches upstream dataset_readers.py).
    std::sort(raw_imgs.begin(), raw_imgs.end(), [](const RawImage& a, const RawImage& b) {
        return fs::path(a.name).stem().string() < fs::path(b.name).stem().string();
    });

    // Check for pre-downscaled images_<r> directory when using default "images".
    fs::path img_folder = fs::path(source_path) / images_dir;
    bool using_pre_downscaled = false;
    if (images_dir == "images" && (resolution_arg == 2 || resolution_arg == 4 || resolution_arg == 8)) {
        const fs::path pre = fs::path(source_path) / ("images_" + std::to_string(resolution_arg));
        if (fs::is_directory(pre)) {
            img_folder = pre;
            using_pre_downscaled = true;
        }
    }

    ColmapScene scene;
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
    std::vector<ColmapView> all_views;
    all_views.reserve(raw_imgs.size());

    for (size_t i = 0; i < raw_imgs.size(); ++i) {
        const auto& im = raw_imgs[i];
        auto cit = raw_cams.find(im.camera_id);
        if (cit == raw_cams.end()) throw std::runtime_error("Missing camera_id in cameras file");
        const RawCamera& rc = cit->second;

        const double raw_fx = rc.params[0];
        const double raw_fy = (rc.model_id == 1 || rc.model_id == 4) ? rc.params[1] : rc.params[0];
        if (!warned_distortion) {
            const size_t dist_start = (rc.model_id == 4) ? 4u : (rc.model_id >= 2 ? 3u : rc.params.size());
            for (size_t k = dist_start; k < rc.params.size(); ++k) {
                if (std::fabs(rc.params[k]) > 1.0e-4) {
                    std::fprintf(stderr,
                                 "colmap_loader: note: ignoring lens distortion params (pinhole approx) for model id %d\n",
                                 rc.model_id);
                    warned_distortion = true;
                    break;
                }
            }
        }

        uint32_t req_w = rc.width, req_h = rc.height;
        if (!using_pre_downscaled) {
            if (resolution_arg == 2 || resolution_arg == 4 || resolution_arg == 8) {
                req_w = std::max(1u, req_w / static_cast<uint32_t>(resolution_arg));
                req_h = std::max(1u, req_h / static_cast<uint32_t>(resolution_arg));
            } else if (resolution_arg > 1) {
                const double scale = double(rc.width) / double(resolution_arg);
                req_w = static_cast<uint32_t>(resolution_arg);
                req_h = std::max(1u, static_cast<uint32_t>(std::lround(double(rc.height) / scale)));
            } else if (resolution_arg == -1 && req_w > 1600u) {
                const double scale = double(req_w) / 1600.0;
                req_w = 1600u;
                req_h = std::max(1u, static_cast<uint32_t>(std::lround(double(req_h) / scale)));
            }
        }

        // qvec -> world-to-camera rotation R_wc
        const double qn = std::sqrt(im.qw*im.qw + im.qx*im.qx + im.qy*im.qy + im.qz*im.qz);
        const double qw = im.qw / qn, qx = im.qx / qn, qy = im.qy / qn, qz = im.qz / qn;
        const double Rwc[3][3] = {
            {1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qz*qx + qw*qy)},
            {2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)},
            {2*(qz*qx - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)},
        };

        ColmapView v;
        v.id = static_cast<int>(i);
        v.name = im.name;
        v.stem = fs::path(im.name).stem().string();
        if (!seen_stems.insert(v.stem).second) {
            throw std::runtime_error("Duplicate image stem in COLMAP scene: " + v.stem);
        }
        v.image_path = resolve_image_path(img_folder, im.name);

        decode_image_chw(v.image_path, req_w, req_h, using_pre_downscaled, ctx, v.image_chw, v.width, v.height);

        v.fx = raw_fx * (double(v.width) / double(rc.width));
        v.fy = raw_fy * (double(v.height) / double(rc.height));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) v.rotation[r * 3 + c] = Rwc[c][r];
            v.position[r] = -(Rwc[0][r] * im.tx + Rwc[1][r] * im.ty + Rwc[2][r] * im.tz);
        }

        // world_view_transform = W2C^T stored row-major.
        double w2c[4][4] = {};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) w2c[r][c] = Rwc[r][c];
        }
        w2c[0][3] = im.tx; w2c[1][3] = im.ty; w2c[2][3] = im.tz; w2c[3][3] = 1.0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                v.camera.viewmatrix[r * 4 + c] = static_cast<float>(w2c[c][r]);
        v.camera.campos[0] = static_cast<float>(v.position[0]);
        v.camera.campos[1] = static_cast<float>(v.position[1]);
        v.camera.campos[2] = static_cast<float>(v.position[2]);
        v.camera.tan_fovx = static_cast<float>(double(v.width) / (2.0 * v.fx));
        v.camera.tan_fovy = static_cast<float>(double(v.height) / (2.0 * v.fy));

        all_views.push_back(std::move(v));
    }

    // Match InstantGS LLFF 1-in-8 holdout split; build half/quarter mips on train views.
    for (size_t i = 0; i < all_views.size(); ++i) {
        if (eval_split && (i % 8u == 0u)) {
            scene.test_views.push_back(std::move(all_views[i]));
        } else {
            ColmapView tv = std::move(all_views[i]);
            downsample_2x_box_chw(tv.image_chw.data_as<float>(), tv.width, tv.height,
                                  ctx, tv.image_chw_half, tv.width_half, tv.height_half);
            downsample_2x_box_chw(tv.image_chw_half.data_as<float>(), tv.width_half, tv.height_half,
                                  ctx, tv.image_chw_quarter, tv.width_quarter, tv.height_quarter);
            scene.train_views.push_back(std::move(tv));
        }
    }

    // cameras_extent = 1.1 * max distance of training camera centers from their centroid.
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
            max_d = std::max(max_d, std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        scene.cameras_extent = (max_d > 0.0) ? (1.1 * max_d) : 1.0;
    }
    return scene;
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
            << "  \"compact_box_mult\": " << compact_box_mult << ",\n"
            << "  \"eval\": " << (eval_split ? "true" : "false") << ",\n"
            << "  \"white_background\": " << (white_background ? "true" : "false") << "\n"
            << "}\n";
    }

    // InstantGS cameras.json lists test cameras first, then train cameras, ids 0..N-1.
    std::vector<const ColmapView*> ordered;
    for (const auto& v : scene.test_views) ordered.push_back(&v);
    for (const auto& v : scene.train_views) ordered.push_back(&v);

    std::ofstream cj(model_dir + "/cameras.json");
    cj << "[\n";
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto& v = *ordered[i];
        cj << "  {\n"
           << "    \"id\": " << i << ",\n"
           << "    \"img_name\": \"" << v.stem << "\",\n"
           << "    \"width\": " << v.width << ",\n"
           << "    \"height\": " << v.height << ",\n"
           << "    \"position\": [" << v.position[0] << ", " << v.position[1] << ", " << v.position[2] << "],\n"
           << "    \"rotation\": [\n"
           << "      [" << v.rotation[0] << ", " << v.rotation[1] << ", " << v.rotation[2] << "],\n"
           << "      [" << v.rotation[3] << ", " << v.rotation[4] << ", " << v.rotation[5] << "],\n"
           << "      [" << v.rotation[6] << ", " << v.rotation[7] << ", " << v.rotation[8] << "]\n"
           << "    ],\n"
           << "    \"fx\": " << v.fx << ",\n"
           << "    \"fy\": " << v.fy << "\n"
           << "  }" << (i + 1 < ordered.size() ? "," : "") << "\n";
    }
    cj << "]\n";

    // Write SfM input.ply for Initial Points mode in instantgs-viewer.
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
