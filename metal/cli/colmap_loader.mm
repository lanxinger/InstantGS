#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "metal/cli/colmap_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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

std::string find_sparse_dir(const std::string& root) {
    fs::path p0 = fs::path(root) / "sparse" / "0";
    if (fs::is_regular_file(p0 / "images.bin")) return p0.string();
    return (fs::path(root) / "sparse").string();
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
        int n_params = 0;
        switch (model_id) {
            case 0: n_params = 3; break;  // SIMPLE_PINHOLE
            case 1: n_params = 4; break;  // PINHOLE
            case 2: n_params = 4; break;  // SIMPLE_RADIAL
            case 3: n_params = 5; break;  // RADIAL
            case 4: n_params = 8; break;  // OPENCV
            default: throw std::runtime_error("Unsupported COLMAP camera model id: " + std::to_string(model_id));
        }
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

void decode_image_chw(const std::string& path, uint32_t target_w, uint32_t target_h,
                      MetalContext& ctx, MetalBuffer& out_buf) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) throw std::runtime_error("ImageIO failed to open: " + path);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("ImageIO failed to decode: " + path);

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
    const std::string sparse = find_sparse_dir(source_path);
    const auto raw_cams = read_cameras_bin(sparse + "/cameras.bin");
    auto raw_imgs = read_images_bin(sparse + "/images.bin");
    std::sort(raw_imgs.begin(), raw_imgs.end(), [](const RawImage& a, const RawImage& b) {
        return a.name < b.name;
    });

    ColmapScene scene;
    read_points3d_bin(sparse + "/points3D.bin", scene.points_xyz, scene.points_rgb);

    std::vector<ColmapView> all_views;
    all_views.reserve(raw_imgs.size());
    for (size_t i = 0; i < raw_imgs.size(); ++i) {
        const auto& im = raw_imgs[i];
        auto cit = raw_cams.find(im.camera_id);
        if (cit == raw_cams.end()) throw std::runtime_error("Missing camera_id in cameras.bin");
        const RawCamera& rc = cit->second;
        if (rc.model_id != 0 && rc.model_id != 1) {
            throw std::runtime_error("Only SIMPLE_PINHOLE and PINHOLE COLMAP models are supported in train CLI");
        }
        const double fx = rc.params[0];
        const double fy = (rc.model_id == 0) ? rc.params[0] : rc.params[1];

        uint32_t w = rc.width, h = rc.height;
        if (resolution_arg == 2 || resolution_arg == 4 || resolution_arg == 8) {
            w = std::max(1u, w / static_cast<uint32_t>(resolution_arg));
            h = std::max(1u, h / static_cast<uint32_t>(resolution_arg));
        } else if (resolution_arg > 1) {
            const double scale = double(rc.width) / double(resolution_arg);
            w = static_cast<uint32_t>(resolution_arg);
            h = std::max(1u, static_cast<uint32_t>(std::lround(double(rc.height) / scale)));
        } else if (resolution_arg == -1 && w > 1600u) {
            const double scale = double(w) / 1600.0;
            w = 1600u;
            h = std::max(1u, static_cast<uint32_t>(std::lround(double(h) / scale)));
        }

        // qvec -> world-to-camera rotation R_wc
        const double qn = std::sqrt(im.qw*im.qw + im.qx*im.qx + im.qy*im.qy + im.qz*im.qz);
        const double qw = im.qw / qn, qx = im.qx / qn, qy = im.qy / qn, qz = im.qz / qn;
        const double Rwc[3][3] = {
            {1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qz*qx + qw*qy)},
            {2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)},
            {2*(qz*qx - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)},
        };
        // Camera-to-world rotation = Rwc^T, camera center = -Rwc^T * t
        ColmapView v;
        v.id = static_cast<int>(i);
        v.name = im.name;
        v.image_path = (fs::path(source_path) / images_dir / im.name).string();
        v.width = w;
        v.height = h;
        v.fx = fx * (double(w) / double(rc.width));
        v.fy = fy * (double(h) / double(rc.height));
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
        v.camera.tan_fovx = static_cast<float>(double(w) / (2.0 * v.fx));
        v.camera.tan_fovy = static_cast<float>(double(h) / (2.0 * v.fy));

        decode_image_chw(v.image_path, w, h, ctx, v.image_chw);
        all_views.push_back(std::move(v));
    }

    // Match InstantGS LLFF 1-in-8 holdout split.
    for (size_t i = 0; i < all_views.size(); ++i) {
        if (eval_split && (i % 8u == 0u)) {
            scene.test_views.push_back(std::move(all_views[i]));
        } else {
            scene.train_views.push_back(std::move(all_views[i]));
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
           << "    \"img_name\": \"" << v.name << "\",\n"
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
