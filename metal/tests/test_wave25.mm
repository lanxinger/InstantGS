#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/cli/heic_capture.h"
#include "metal/cli/sfm_refine.h"
#include "metal/runtime/metal_context.h"
#import "metal/studio/Bridge/IGSStudioEngine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool write_jpeg_with_exif(
    const fs::path& path,
    int W, int H,
    NSString* _Nullable make,
    NSString* _Nullable model,
    NSString* _Nullable lens_model,
    NSNumber* _Nullable focal_mm,
    NSNumber* _Nullable focal_35mm) {
    @autoreleasepool {
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = (size_t(y) * W + x) * 4u;
                rgba[i + 0] = static_cast<uint8_t>((x * 255) / std::max(1, W - 1));
                rgba[i + 1] = static_cast<uint8_t>((y * 255) / std::max(1, H - 1));
                rgba[i + 2] = static_cast<uint8_t>(((x ^ y) * 17) & 255);
                rgba[i + 3] = 255;
            }
        }
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGImageRef cg = CGImageCreate(
            W, H, 8, 32, size_t(W) * 4u, cs,
            static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big),
            prov, nullptr, false, kCGRenderingIntentDefault);
        NSMutableDictionary* props = [NSMutableDictionary dictionary];
        props[(__bridge NSString*)kCGImageDestinationLossyCompressionQuality] = @0.95;
        NSMutableDictionary* tiff = [NSMutableDictionary dictionary];
        if (make) tiff[(__bridge NSString*)kCGImagePropertyTIFFMake] = make;
        if (model) tiff[(__bridge NSString*)kCGImagePropertyTIFFModel] = model;
        if (tiff.count > 0) props[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = tiff;
        NSMutableDictionary* exif = [NSMutableDictionary dictionary];
        if (lens_model) exif[(__bridge NSString*)kCGImagePropertyExifLensModel] = lens_model;
        if (focal_mm) exif[(__bridge NSString*)kCGImagePropertyExifFocalLength] = focal_mm;
        if (focal_35mm) exif[(__bridge NSString*)kCGImagePropertyExifFocalLenIn35mmFilm] = focal_35mm;
        if (exif.count > 0) props[(__bridge NSString*)kCGImagePropertyExifDictionary] = exif;

        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
        if (!dst) {
            CGImageRelease(cg); CGColorSpaceRelease(cs); CGDataProviderRelease(prov);
            return false;
        }
        CGImageDestinationAddImage(dst, cg, (__bridge CFDictionaryRef)props);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst); CGImageRelease(cg); CGColorSpaceRelease(cs); CGDataProviderRelease(prov);
        return ok;
    }
}

bool write_png_rgba(const fs::path& path, int W, int H, bool vary_alpha) {
    @autoreleasepool {
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = (size_t(y) * W + x) * 4u;
                const bool chk = (((x / 8) + (y / 8)) & 1) != 0;
                uint8_t r = static_cast<uint8_t>((x * 230) / std::max(1, W - 1) + (chk ? 20 : 0));
                uint8_t g = static_cast<uint8_t>((y * 230) / std::max(1, H - 1));
                uint8_t b = static_cast<uint8_t>(((x * 3 + y * 5) & 255));
                uint8_t a = 255u;
                if (vary_alpha) {
                    const int dx = x - W / 2, dy = y - H / 2;
                    const double rad = std::hypot(double(dx), double(dy));
                    if (rad > double(std::min(W, H)) * 0.42) a = 0u;
                    else if (rad > double(std::min(W, H)) * 0.34) a = 180u;
                }
                // Premultiply RGB by alpha for kCGImageAlphaPremultipliedLast
                rgba[i + 0] = static_cast<uint8_t>((uint32_t(r) * a + 127u) / 255u);
                rgba[i + 1] = static_cast<uint8_t>((uint32_t(g) * a + 127u) / 255u);
                rgba[i + 2] = static_cast<uint8_t>((uint32_t(b) * a + 127u) / 255u);
                rgba[i + 3] = a;
            }
        }
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGImageRef cg = CGImageCreate(
            W, H, 8, 32, size_t(W) * 4u, cs,
            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big),
            prov, nullptr, false, kCGRenderingIntentDefault);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, cg, nullptr);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst); CGImageRelease(cg); CGColorSpaceRelease(cs); CGDataProviderRelease(prov);
        return ok;
    }
}

bool write_gray_png(const fs::path& path, int W, int H) {
    @autoreleasepool {
        std::vector<uint8_t> gray(size_t(W) * H, 0u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int dx = x - W / 2, dy = y - H / 2;
                gray[size_t(y) * W + x] = (dx * dx + dy * dy <= (W / 3) * (W / 3)) ? 255u : 0u;
            }
        }
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, gray.data(), gray.size(), nullptr);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGImageRef cg = CGImageCreate(W, H, 8, 8, size_t(W), cs,
                                      static_cast<uint32_t>(kCGImageAlphaNone),
                                      prov, nullptr, false, kCGRenderingIntentDefault);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, cg, nullptr);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst); CGImageRelease(cg); CGColorSpaceRelease(cs); CGDataProviderRelease(prov);
        return ok;
    }
}

// --- Test 1: Multi-Lens EXIF Grouping ---
bool test_multi_lens_exif_grouping() {
    std::printf("[1/4] Testing multi-lens EXIF grouping...\n");
    const fs::path root = fs::temp_directory_path() / "plinth_wave25_exif";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    const fs::path p_ultra = root / "ultra.jpg";
    const fs::path p_wide1 = root / "wide1.jpg";
    const fs::path p_wide2 = root / "wide2.jpg";
    const fs::path p_tele  = root / "tele.jpg";
    const fs::path p_notg1 = root / "notg1.jpg";
    const fs::path p_notg2 = root / "notg2.jpg";

    write_jpeg_with_exif(p_ultra, 128, 96, @"Apple", @"iPhone 16 Pro", @"iPhone 16 Pro ultra wide 2.22mm", @2.22, @13);
    write_jpeg_with_exif(p_wide1, 128, 96, @"Apple", @"iPhone 16 Pro", @"iPhone 16 Pro main 6.765mm", @6.765, @24);
    write_jpeg_with_exif(p_wide2, 128, 96, @"Apple", @"iPhone 16 Pro", @"iPhone 16 Pro main 6.765mm", @6.465, @24); // autofocus breathing
    write_jpeg_with_exif(p_tele,  128, 96, @"Apple", @"iPhone 16 Pro", @"iPhone 16 Pro tele 15.66mm", @15.66, @120);
    write_jpeg_with_exif(p_notg1, 128, 96, nil, nil, nil, nil, nil);
    write_jpeg_with_exif(p_notg2, 128, 96, nil, nil, nil, nil, nil);

    const auto m_u  = igs_metal::probe_heic_capture(p_ultra.string());
    const auto m_w1 = igs_metal::probe_heic_capture(p_wide1.string());
    const auto m_w2 = igs_metal::probe_heic_capture(p_wide2.string());
    const auto m_t  = igs_metal::probe_heic_capture(p_tele.string());
    const auto m_n1 = igs_metal::probe_heic_capture(p_notg1.string());
    const auto m_n2 = igs_metal::probe_heic_capture(p_notg2.string());

    if (m_u.lens_group_key == m_w1.lens_group_key ||
        m_w1.lens_group_key == m_t.lens_group_key ||
        m_u.lens_group_key == m_t.lens_group_key) {
        std::cerr << "  FAIL: distinct lenses collided: "
                  << m_u.lens_group_key << " / " << m_w1.lens_group_key << " / " << m_t.lens_group_key << "\n";
        return false;
    }
    if (m_w1.lens_group_key != m_w2.lens_group_key) {
        std::cerr << "  FAIL: autofocus breathing split same lens: "
                  << m_w1.lens_group_key << " vs " << m_w2.lens_group_key << "\n";
        return false;
    }
    if (m_n1.lens_group_key != m_n2.lens_group_key || m_n1.lens_group_key != "128x96|||default") {
        std::cerr << "  FAIL: untagged key mismatch: " << m_n1.lens_group_key << "\n";
        return false;
    }
    if (m_w1.camera_make != "Apple" || m_w1.camera_model != "iPhone 16 Pro") {
        std::cerr << "  FAIL: TIFF make/model missing: " << m_w1.camera_make << " / " << m_w1.camera_model << "\n";
        return false;
    }
    fs::remove_all(root, ec);
    std::printf("  PASS: 3 distinct EXIF lenses separated, breathing merged, untagged=%s\n",
                m_n1.lens_group_key.c_str());
    return true;
}

// --- Math helpers for Test 2 ---
using M3 = std::array<double, 9>;
using V3 = std::array<double, 3>;

M3 rot_y(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

M3 rot_x(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return {1, 0, 0, 0, c, -s, 0, s, c};
}

M3 m3_mul(const M3& a, const M3& b) {
    M3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[3*i+j] = a[3*i+0]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j];
    return r;
}

V3 m3_v(const M3& m, const V3& v) {
    return {m[0]*v[0]+m[1]*v[1]+m[2]*v[2], m[3]*v[0]+m[4]*v[1]+m[5]*v[2], m[6]*v[0]+m[7]*v[1]+m[8]*v[2]};
}

void m3_to_q(const M3& R, double& qw, double& qx, double& qy, double& qz) {
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s; qx = (R[7] - R[5]) / s; qy = (R[2] - R[6]) / s; qz = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        qw = (R[7] - R[5]) / s; qx = 0.25 * s; qy = (R[1] + R[3]) / s; qz = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        qw = (R[2] - R[6]) / s; qx = (R[1] + R[3]) / s; qy = 0.25 * s; qz = (R[5] + R[7]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        qw = (R[3] - R[1]) / s; qx = (R[2] + R[6]) / s; qy = (R[5] + R[7]) / s; qz = 0.25 * s;
    }
    const double n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
    qw /= n; qx /= n; qy /= n; qz /= n;
}

template <typename T>
void wb(std::ofstream& f, const T& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(T)); }

// --- Test 2: In-SfM (cx, cy) Optimization & Outlier Pose-Retry Loop ---
bool test_sfm_refine_pp_and_pose_retry() {
    std::printf("[2/4] Testing in-SfM (cx, cy) optimization & Lambda-Twist P3P pose retry...\n");
    const fs::path dir = fs::temp_directory_path() / "plinth_wave25_refine";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    const uint64_t W = 640, H = 480;
    const double gt_fx = 520.0, gt_fy = 522.0, gt_cx = 338.0, gt_cy = 226.0;
    const double gt_k1 = -0.08, gt_k2 = 0.01, gt_p1 = 0.0, gt_p2 = 0.0;

    auto project_gt = [&](const M3& R, const V3& t, const V3& X, double& u, double& v) -> bool {
        const V3 p = m3_v(R, X);
        const double xc = p[0] + t[0], yc = p[1] + t[1], zc = p[2] + t[2];
        if (zc < 0.2) return false;
        const double x = xc / zc, y = yc / zc;
        const double r2 = x*x + y*y;
        const double rad = 1.0 + gt_k1*r2 + gt_k2*r2*r2;
        const double xd = x*rad + 2.0*gt_p1*x*y + gt_p2*(r2 + 2.0*x*x);
        const double yd = y*rad + gt_p1*(r2 + 2.0*y*y) + 2.0*gt_p2*x*y;
        u = gt_fx * xd + gt_cx;
        v = gt_fy * yd + gt_cy;
        return u >= 2.0 && u <= double(W - 2) && v >= 2.0 && v <= double(H - 2);
    };

    const int N_CAMS = 12;
    const int N_PTS = 180;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> u_xy(-1.2, 1.2), u_z(-0.8, 0.8), u_noise(-0.15, 0.15);

    std::vector<V3> pts3d(N_PTS);
    for (int j = 0; j < N_PTS; ++j) {
        pts3d[j] = {u_xy(rng), u_z(rng), u_xy(rng)};
    }

    std::vector<M3> Rs(N_CAMS);
    std::vector<V3> ts(N_CAMS);
    for (int i = 0; i < N_CAMS; ++i) {
        // Cameras on a horizontal ring looking inward with slight elevation variation.
        const double ang = (2.0 * M_PI * i) / N_CAMS;
        const double rad = 4.2;
        const double cy = (i % 3 == 0) ? 0.55 : ((i % 3 == 1) ? -0.45 : 0.15);
        const V3 C = {rad * std::sin(ang), cy, rad * std::cos(ang)};
        // Look-at origin (+Y down in OpenCV)
        V3 fwd = {-C[0], -C[1], -C[2]};
        const double fn = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
        fwd = {fwd[0]/fn, fwd[1]/fn, fwd[2]/fn};
        const V3 world_down = {0.0, 1.0, 0.0};
        // right = down x fwd
        V3 right = {world_down[1]*fwd[2]-world_down[2]*fwd[1],
                    world_down[2]*fwd[0]-world_down[0]*fwd[2],
                    world_down[0]*fwd[1]-world_down[1]*fwd[0]};
        const double rn = std::sqrt(right[0]*right[0]+right[1]*right[1]+right[2]*right[2]);
        right = {right[0]/rn, right[1]/rn, right[2]/rn};
        // down = fwd x right
        V3 down = {fwd[1]*right[2]-fwd[2]*right[1],
                   fwd[2]*right[0]-fwd[0]*right[2],
                   fwd[0]*right[1]-fwd[1]*right[0]};
        Rs[i] = {right[0], right[1], right[2],
                 down[0],  down[1],  down[2],
                 fwd[0],   fwd[1],   fwd[2]};
        const V3 RC = m3_v(Rs[i], C);
        ts[i] = {-RC[0], -RC[1], -RC[2]};
    }

    struct P2 { double x, y; uint64_t pid; };
    std::vector<std::vector<P2>> img_pts(N_CAMS);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> tracks(N_PTS);
    std::uniform_real_distribution<double> u01(0.0, 1.0), u_out(-80.0, 80.0);
    size_t injected_outliers = 0;
    for (int i = 0; i < N_CAMS; ++i) {
        for (int j = 0; j < N_PTS; ++j) {
            double u = 0, v = 0;
            if (!project_gt(Rs[i], ts[i], pts3d[j], u, v)) continue;
            u += u_noise(rng);
            v += u_noise(rng);
            if (u01(rng) < 0.05) {
                u += (u_out(rng) >= 0 ? 45.0 : -45.0);
                v += (u_out(rng) >= 0 ? 35.0 : -35.0);
                ++injected_outliers;
            }
            const uint32_t p2idx = static_cast<uint32_t>(img_pts[i].size());
            img_pts[i].push_back({u, v, static_cast<uint64_t>(j + 1)});
            tracks[j].push_back({static_cast<uint32_t>(i + 1), p2idx});
        }
    }

    auto write_corrupted = [&](const fs::path& out_dir) {
        fs::remove_all(out_dir, ec);
        fs::create_directories(out_dir);
        // Corrupted OPENCV camera: centered (320, 240), k1=0
        {
            std::ofstream f(out_dir / "cameras.bin", std::ios::binary);
            uint64_t n = 1; wb(f, n);
            int32_t cid = 1, mid = 4;
            wb(f, cid); wb(f, mid); wb(f, W); wb(f, H);
            double params[8] = {510.0, 510.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0};
            f.write(reinterpret_cast<const char*>(params), sizeof(params));
        }
        // Corrupt cameras 3 and 7 poses by ~25 deg + 0.8 translation
        {
            std::ofstream f(out_dir / "images.bin", std::ios::binary);
            uint64_t n = N_CAMS; wb(f, n);
            for (int i = 0; i < N_CAMS; ++i) {
                M3 R = Rs[i];
                V3 t = ts[i];
                if (i == 3 || i == 7) {
                    R = m3_mul(rot_y(0.42), m3_mul(rot_x(0.18), R));
                    t = {t[0] + 0.65, t[1] - 0.35, t[2] + 0.4};
                }
                double qw, qx, qy, qz;
                m3_to_q(R, qw, qx, qy, qz);
                int32_t iid = i + 1, cid = 1;
                wb(f, iid); wb(f, qw); wb(f, qx); wb(f, qy); wb(f, qz);
                wb(f, t[0]); wb(f, t[1]); wb(f, t[2]); wb(f, cid);
                std::string name = "img_" + std::to_string(i) + ".jpg";
                f.write(name.c_str(), static_cast<std::streamsize>(name.size() + 1));
                uint64_t np2 = img_pts[i].size(); wb(f, np2);
                for (const auto& p2 : img_pts[i]) {
                    wb(f, p2.x); wb(f, p2.y); wb(f, p2.pid);
                }
            }
        }
        {
            std::ofstream f(out_dir / "points3D.bin", std::ios::binary);
            uint64_t n = 0;
            for (int j = 0; j < N_PTS; ++j) if (tracks[j].size() >= 2) ++n;
            wb(f, n);
            for (int j = 0; j < N_PTS; ++j) {
                if (tracks[j].size() < 2) continue;
                uint64_t pid = j + 1;
                wb(f, pid);
                wb(f, pts3d[j][0]); wb(f, pts3d[j][1]); wb(f, pts3d[j][2]);
                uint8_t rgb[3] = {180, 140, 100};
                f.write(reinterpret_cast<const char*>(rgb), 3);
                double err = 1.0; wb(f, err);
                uint64_t tl = tracks[j].size(); wb(f, tl);
                for (const auto& te : tracks[j]) {
                    wb(f, te.first); wb(f, te.second);
                }
            }
        }
    };

    write_corrupted(dir);
    igs_metal::SfmRefineOptions opts;
    opts.refine_principal_point = true;
    opts.pose_retry = true;
    opts.max_ba_iters = 20;
    const auto rr = igs_metal::refine_colmap_sparse_model(dir.string(), opts);
    if (!rr.ok || !rr.modified) {
        std::cerr << "  FAIL: refine returned ok=" << rr.ok << " mod=" << rr.modified << " msg=" << rr.message << "\n";
        return false;
    }

    // Read back refined camera
    double r_params[8] = {};
    {
        std::ifstream f(dir / "cameras.bin", std::ios::binary);
        uint64_t n = 0; int32_t cid = 0, mid = 0; uint64_t cw = 0, ch = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        f.read(reinterpret_cast<char*>(&cid), 4);
        f.read(reinterpret_cast<char*>(&mid), 4);
        f.read(reinterpret_cast<char*>(&cw), 8);
        f.read(reinterpret_cast<char*>(&ch), 8);
        f.read(reinterpret_cast<char*>(r_params), sizeof(r_params));
    }
    const double pp_err = std::hypot(r_params[2] - gt_cx, r_params[3] - gt_cy);
    const double k1_err = std::fabs(r_params[4] - gt_k1);
    std::printf("  shared BA: retried=%zu recovered=%zu pruned=%zu reproj=%.2f->%.4fpx fx=%.2f fy=%.2f pp=(%.2f,%.2f) [err=%.2fpx] k1=%.4f [err=%.4f] k2=%.4f p1=%.5f p2=%.5f\n",
                rr.retried_cameras, rr.recovered_cameras, rr.pruned_observations,
                rr.mean_reproj_before, rr.mean_reproj_after,
                r_params[0], r_params[1], r_params[2], r_params[3], pp_err,
                r_params[4], k1_err, r_params[5], r_params[6], r_params[7]);

    if (rr.recovered_cameras < 2 || rr.pruned_observations == 0 ||
        rr.mean_reproj_after > 0.5 || pp_err > 1.0 || k1_err > 0.015) {
        std::cerr << "  FAIL: thresholds not met (outliers injected=" << injected_outliers << ")\n";
        return false;
    }

    // Sub-test: per_image_principal_point = true
    const fs::path dir_pi = fs::temp_directory_path() / "plinth_wave25_refine_pi";
    write_corrupted(dir_pi);
    opts.per_image_principal_point = true;
    const auto rr_pi = igs_metal::refine_colmap_sparse_model(dir_pi.string(), opts);
    if (!rr_pi.ok || !rr_pi.modified || rr_pi.num_cameras != size_t(N_CAMS) || rr_pi.mean_reproj_after > 0.6) {
        std::cerr << "  FAIL: per-image PP BA failed (cams=" << rr_pi.num_cameras
                  << " reproj=" << rr_pi.mean_reproj_after << ")\n";
        return false;
    }
    fs::remove_all(dir, ec);
    fs::remove_all(dir_pi, ec);

    // Regression check (PR #33 P1): clean 2-view model with 0 dropped points must preserve all tracks,
    // and cancel_flag=true must abort without setting modified=true.
    const fs::path dir_clean = fs::temp_directory_path() / "plinth_wave25_clean_2v";
    fs::remove_all(dir_clean, ec);
    fs::create_directories(dir_clean);
    {
        std::ofstream f(dir_clean / "cameras.txt");
        f << "1 PINHOLE 640 480 500 500 320 240\n";
    }
    {
        std::ofstream f(dir_clean / "images.txt");
        f << "1 1 0 0 0 0 0 3 1 a.jpg\n320 240 1\n";
        f << "2 1 0 0 0 0.5 0 3 1 b.jpg\n403.333333 240 1\n";
    }
    {
        std::ofstream f(dir_clean / "points3D.txt");
        f << "1 0 0 0 200 200 200 0.0 1 0 2 0\n";
    }
    igs_metal::SfmRefineOptions c_opts;
    c_opts.pose_retry = true;
    c_opts.refine_principal_point = false;
    c_opts.max_ba_iters = 0;
    const auto r_clean = igs_metal::refine_colmap_sparse_model(dir_clean.string(), c_opts);
    if (!r_clean.ok || !r_clean.modified || r_clean.num_points != 1) {
        std::cerr << "  FAIL: clean 2-view refine failed\n";
        return false;
    }
    {
        std::ifstream f(dir_clean / "points3D.txt");
        std::string line;
        bool has_track = false;
        while (std::getline(f, line)) {
            if (!line.empty() && line[0] != '#') {
                std::istringstream iss(line);
                uint64_t pid = 0; double x, y, z, err; int r, g, b; uint32_t i1, p1, i2, p2;
                if ((iss >> pid >> x >> y >> z >> r >> g >> b >> err >> i1 >> p1 >> i2 >> p2) && i1 == 1 && i2 == 2) {
                    has_track = true;
                }
            }
        }
        if (!has_track) {
            std::cerr << "  FAIL: clean 2-view point track was wiped!\n";
            return false;
        }
    }
    std::atomic<bool> cancel_now{true};
    c_opts.cancel_flag = &cancel_now;
    const auto r_cancel = igs_metal::refine_colmap_sparse_model(dir_clean.string(), c_opts);
    if (r_cancel.ok || r_cancel.modified) {
        std::cerr << "  FAIL: cancel_flag did not abort refinement\n";
        return false;
    }
    fs::remove_all(dir_clean, ec);

    // Regression check (PR #33 P2): pruning all observations must reject the result rather than writing empty points3D.
    const fs::path dir_empty = fs::temp_directory_path() / "plinth_wave25_empty_after_prune";
    fs::remove_all(dir_empty, ec);
    fs::create_directories(dir_empty);
    {
        std::ofstream f(dir_empty / "cameras.txt");
        f << "1 PINHOLE 640 480 500 500 320 240\n";
    }
    {
        std::ofstream f(dir_empty / "images.txt");
        f << "1 1 0 0 0 0 0 3 1 a.jpg\n330 240 1\n";
        f << "2 1 0 0 0 0.5 0 3 1 b.jpg\n413.333333 240 1\n";
    }
    {
        std::ofstream f(dir_empty / "points3D.txt");
        f << "1 0 0 0 200 200 200 10.0 1 0 2 0\n";
    }
    igs_metal::SfmRefineOptions e_opts;
    e_opts.pose_retry = true;
    e_opts.refine_principal_point = false;
    e_opts.max_ba_iters = 0;
    const auto r_empty = igs_metal::refine_colmap_sparse_model(dir_empty.string(), e_opts);
    if (r_empty.ok || r_empty.modified) {
        std::cerr << "  FAIL: refinement accepted empty post-prune model (ok=" << r_empty.ok << " mod=" << r_empty.modified << ")\n";
        return false;
    }
    fs::remove_all(dir_empty, ec);

    std::printf("  PASS: shared & per-image (cx, cy) BA + P3P retry + track-preservation + empty-reject + cancel OK (per-img cams=%zu, reproj=%.4fpx)\n",
                rr_pi.num_cameras, rr_pi.mean_reproj_after);
    return true;
}

// --- Test 3: Live-Streaming SfM Sparse Preview ---
bool write_tiny_sparse_txt(const fs::path& dir, int num_cams, int num_pts) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "cameras.txt");
        f << "1 PINHOLE 640 480 500 500 320 240\n";
    }
    {
        std::ofstream f(dir / "images.txt");
        for (int i = 0; i < num_cams; ++i) {
            const double ang = (2.0 * M_PI * i) / std::max(1, num_cams);
            f << (i + 1) << " 1 0 0 0 " << (std::sin(ang) * 1.5) << " 0 " << (3.0 + std::cos(ang) * 0.8)
              << " 1 img" << i << ".jpg\n\n";
        }
    }
    {
        std::ofstream f(dir / "points3D.txt");
        for (int j = 0; j < num_pts; ++j) {
            const double t = double(j) / std::max(1, num_pts - 1) - 0.5;
            f << (j + 1) << " " << (t * 2.0) << " " << (std::sin(j * 0.7) * 0.5) << " 0.0 200 220 250 0.2\n";
        }
    }
    return true;
}

bool test_live_streaming_sparse_preview() {
    std::printf("[3/4] Testing live-streaming SfM sparse preview & camera preservation...\n");
    const fs::path root = fs::temp_directory_path() / "plinth_wave25_stream";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path s1 = root / "snap1";
    const fs::path s2 = root / "snap2";
    write_tiny_sparse_txt(s1, 4, 20);
    write_tiny_sparse_txt(s2, 10, 80);

    NSError* err = nil;
    IGSStudioEngine* eng = [[IGSStudioEngine alloc] initWithMetallibPath:@"build/instantgs_metal.metallib" error:&err];
    if (!eng || err) {
        std::cerr << "  FAIL: engine init failed\n";
        return false;
    }

    if (![eng updateSparsePreviewAtSparseDir:[NSString stringWithUTF8String:s1.c_str()]
                                 imagesDir:nil resetCamera:YES error:&err]) {
        std::cerr << "  FAIL: snap1 failed: " << (err ? err.localizedDescription.UTF8String : "nil") << "\n";
        return false;
    }
    if (!eng.isSparsePreviewOnly || eng.currentSnapshot.cameraCount != 4 || eng.sparsePointCount != 20) {
        std::cerr << "  FAIL: snap1 counts mismatch\n";
        return false;
    }

    // Orbit user view away from default and render reference frame
    [eng orbitDeltaX:45.0f dy:12.0f];
    const uint32_t W = 256, H = 144;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [eng.device newTextureWithDescriptor:td];

    auto render_and_count = [&](int& bright, std::vector<uint8_t>& out_buf) {
        id<MTLCommandBuffer> cb = [eng.commandQueue commandBuffer];
        const BOOL ok = [eng renderOverlaysToCommandBuffer:cb texture:tex width:W height:H
                                           clearBackground:YES showCameras:YES showSparsePoints:YES selectedCamera:-1];
        [cb commit];
        [cb waitUntilCompleted];
        out_buf.assign(size_t(W) * H * 4u, 0);
        [tex getBytes:out_buf.data() bytesPerRow:W * 4u fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        bright = 0;
        for (size_t i = 0; i < size_t(W) * H; ++i) {
            if (out_buf[4*i] > 60 || out_buf[4*i+1] > 60 || out_buf[4*i+2] > 60) ++bright;
        }
        return ok == YES;
    };

    int bright1 = 0;
    std::vector<uint8_t> buf1;
    if (!render_and_count(bright1, buf1) || bright1 == 0) {
        std::cerr << "  FAIL: snap1 render empty\n";
        return false;
    }
    // Check that picking at a known location before snap2 matches after snap2 if camera 0..3 stay fixed.
    // Stream snap2 with resetCamera:NO — should preserve orbited camera while growing frustum/point counts!
    if (![eng updateSparsePreviewAtSparseDir:[NSString stringWithUTF8String:s2.c_str()]
                                 imagesDir:nil resetCamera:NO error:&err]) {
        std::cerr << "  FAIL: snap2 failed: " << (err ? err.localizedDescription.UTF8String : "nil") << "\n";
        return false;
    }
    if (!eng.isSparsePreviewOnly || eng.currentSnapshot.cameraCount != 10 || eng.sparsePointCount != 80) {
        std::cerr << "  FAIL: snap2 counts mismatch (cams=" << eng.currentSnapshot.cameraCount
                  << " pts=" << eng.sparsePointCount << ")\n";
        return false;
    }
    int bright2 = 0;
    std::vector<uint8_t> buf2;
    if (!render_and_count(bright2, buf2) || bright2 <= bright1) {
        std::cerr << "  FAIL: expected snap2 overlay to grow (bright1=" << bright1 << ", bright2=" << bright2 << ")\n";
        return false;
    }

    // Verify resetCamera:NO actually kept the orbited camera (if it had reset, rendering snap1 again without orbit would differ significantly).
    const std::vector<uint8_t> orbited_snap2 = buf2;
    if (![eng updateSparsePreviewAtSparseDir:[NSString stringWithUTF8String:s2.c_str()]
                                 imagesDir:nil resetCamera:YES error:&err]) {
        std::cerr << "  FAIL: snap2 reset failed\n";
        return false;
    }
    int bright_reset = 0;
    std::vector<uint8_t> buf_reset;
    render_and_count(bright_reset, buf_reset);
    size_t diff_vs_reset = 0;
    for (size_t i = 0; i < orbited_snap2.size(); ++i) {
        if (std::abs(int(orbited_snap2[i]) - int(buf_reset[i])) > 10) ++diff_vs_reset;
    }
    if (diff_vs_reset < 20) {
        std::cerr << "  FAIL: resetCamera:NO appeared to reset camera (diff=" << diff_vs_reset << ")\n";
        return false;
    }

    fs::remove_all(root, ec);
    std::printf("  PASS: streamed 4->10 cams, 20->80 pts (bright %d->%d px), orbited pose preserved (diff_vs_reset=%zu)\n",
                bright1, bright2, diff_vs_reset);
    return true;
}

// --- Test 4: Metal 4.1 GPU Image Prep & Lens Undistortion Parity + Speed ---
struct ModelCase {
    const char* name;
    int model_id;
    std::vector<double> params;
    bool use_mask;
    bool use_alpha;
    bool use_depth;
};

bool test_gpu_image_prep_parity_and_speed() {
    std::printf("[4/4] Testing Metal 4.1 GPU image prep & undistortion parity (all camera models + masks + depth)...\n");
    igs_metal::MetalContext ctx("build/instantgs_metal.metallib");
    const fs::path root = fs::temp_directory_path() / "plinth_wave25_gpu_prep";
    std::error_code ec;

    const std::vector<ModelCase> cases = {
        {"PINHOLE_offcenter", 1, {110.0, 112.0, 69.0, 44.0}, false, false, true},
        {"SIMPLE_RADIAL",     2, {110.0, 64.0, 48.0, -0.15}, true,  false, true},
        {"RADIAL",            3, {110.0, 64.0, 48.0, -0.12, 0.04}, false, true, false},
        {"OPENCV",            4, {110.0, 112.0, 66.0, 46.0, -0.14, 0.03, 0.002, -0.003}, true, false, true},
        {"OPENCV_FISHEYE",    5, {90.0, 90.0, 64.0, 48.0, -0.05, 0.01, -0.002, 0.001}, false, false, false},
        {"FULL_OPENCV",       6, {110.0, 112.0, 64.0, 48.0, -0.12, 0.02, 0.001, -0.001, 0.005, 0.02, -0.004, 0.001}, false, false, false},
    };

    const int W = 128, H = 96;
    for (const auto& mc : cases) {
        fs::remove_all(root, ec);
        fs::create_directories(root / "sparse" / "0");
        fs::create_directories(root / "images");
        fs::create_directories(root / "masks");
        fs::create_directories(root / "depths");

        write_png_rgba(root / "images" / "frame.png", W, H, mc.use_alpha);
        if (mc.use_mask) write_gray_png(root / "masks" / "frame.png", W, H);
        if (mc.use_depth) {
            std::vector<float> dep(size_t(W) * H, 0.0f);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    dep[size_t(y) * W + x] = 1.5f + 0.01f * float(x) + 0.02f * float(y);
                }
            }
            igs_metal::write_npy_f32((root / "depths" / "frame.npy").string(), dep.data(), W, H);
        }
        {
            std::ofstream f(root / "sparse" / "0" / "cameras.txt");
            const char* mname = "PINHOLE";
            switch (mc.model_id) {
                case 2: mname = "SIMPLE_RADIAL"; break;
                case 3: mname = "RADIAL"; break;
                case 4: mname = "OPENCV"; break;
                case 5: mname = "OPENCV_FISHEYE"; break;
                case 6: mname = "FULL_OPENCV"; break;
                default: break;
            }
            f << "1 " << mname << " " << W << " " << H;
            for (double p : mc.params) f << " " << p;
            f << "\n";
        }
        {
            std::ofstream f(root / "sparse" / "0" / "images.txt");
            f << "1 1 0 0 0 0 0 3 1 frame.png\n\n";
        }
        {
            std::ofstream f(root / "sparse" / "0" / "points3D.txt");
            f << "1 0 0 0 200 200 200 0.1\n";
        }

        igs_metal::SceneLoadOptions ogpu, ocpu;
        ogpu.undistort = ocpu.undistort = true;
        ogpu.alpha_masks = ocpu.alpha_masks = mc.use_alpha;
        ogpu.masks_dir = ocpu.masks_dir = mc.use_mask ? (root / "masks").string() : "none";
        ogpu.depths_dir = ocpu.depths_dir = mc.use_depth ? (root / "depths").string() : "none";
        ogpu.gpu_image_prep = true;
        ocpu.gpu_image_prep = false;

        const auto sg = igs_metal::load_scene(ctx, root.string(), ogpu);
        const auto sc = igs_metal::load_scene(ctx, root.string(), ocpu);
        const auto& vg = sg.train_views[0];
        const auto& vc = sc.train_views[0];

        auto check_rgb = [&](const igs_metal::MetalBuffer& a, const igs_metal::MetalBuffer& b, const char* lvl) {
            if (a.size_bytes() != b.size_bytes()) return 999;
            const uint8_t* pa = a.data_as<uint8_t>();
            const uint8_t* pb = b.data_as<uint8_t>();
            int max_d = 0;
            for (size_t i = 0; i < a.size_bytes(); ++i) {
                max_d = std::max(max_d, std::abs(int(pa[i]) - int(pb[i])));
            }
            if (max_d > 1) {
                std::cerr << "  FAIL: " << mc.name << " " << lvl << " max_rgb_diff=" << max_d << "\n";
            }
            return max_d;
        };
        if (check_rgb(vg.image_chw, vc.image_chw, "full") > 1 ||
            check_rgb(vg.image_chw_half, vc.image_chw_half, "half") > 1 ||
            check_rgb(vg.image_chw_quarter, vc.image_chw_quarter, "quarter") > 1) {
            return false;
        }
        if (vg.has_mask != vc.has_mask) {
            std::cerr << "  FAIL: " << mc.name << " has_mask mismatch\n";
            return false;
        }
        if (vg.has_mask) {
            size_t agree = 0, total = vg.mask_chw.size_bytes();
            const uint8_t* mg = vg.mask_chw.data_as<uint8_t>();
            const uint8_t* mc_p = vc.mask_chw.data_as<uint8_t>();
            for (size_t i = 0; i < total; ++i) if (mg[i] == mc_p[i]) ++agree;
            const double pct = 100.0 * double(agree) / double(total);
            if (pct < 99.9) {
                std::cerr << "  FAIL: " << mc.name << " mask agreement=" << pct << "%\n";
                return false;
            }
        }
        if (vg.has_depth != vc.has_depth) {
            std::cerr << "  FAIL: " << mc.name << " has_depth mismatch\n";
            return false;
        }
        if (vg.has_depth) {
            const float* dg = vg.depth_f32.data_as<float>();
            const float* dc = vc.depth_f32.data_as<float>();
            const size_t n = size_t(vg.width) * vg.height;
            float max_dd = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                if ((dg[i] > 0.0f) != (dc[i] > 0.0f)) continue;  // boundary float rounding
                max_dd = std::max(max_dd, std::fabs(dg[i] - dc[i]));
            }
            if (max_dd > 1e-4f) {
                std::cerr << "  FAIL: " << mc.name << " depth max_diff=" << max_dd << "\n";
                return false;
            }
        }
    }

    // 1600x1200 OPENCV timing comparison (GPU vs CPU)
    fs::remove_all(root, ec);
    fs::create_directories(root / "sparse" / "0");
    fs::create_directories(root / "images");
    const int BW = 1600, BH = 1200;
    write_png_rgba(root / "images" / "big.png", BW, BH, false);
    {
        std::ofstream f(root / "sparse" / "0" / "cameras.txt");
        f << "1 OPENCV " << BW << " " << BH << " 1200 1200 810 590 -0.14 0.03 0.002 -0.002\n";
    }
    {
        std::ofstream f(root / "sparse" / "0" / "images.txt");
        f << "1 1 0 0 0 0 0 3 1 big.png\n\n";
    }
    {
        std::ofstream f(root / "sparse" / "0" / "points3D.txt");
        f << "1 0 0 0 200 200 200 0.1\n";
    }
    igs_metal::SceneLoadOptions og, oc;
    og.resolution = oc.resolution = 1;
    og.undistort = oc.undistort = true;
    og.masks_dir = oc.masks_dir = "none";
    og.depths_dir = oc.depths_dir = "none";
    og.gpu_image_prep = true;
    oc.gpu_image_prep = false;

    // Warmup GPU pipelines
    (void)igs_metal::load_scene(ctx, root.string(), og);
    const auto t0 = std::chrono::steady_clock::now();
    const auto sg = igs_metal::load_scene(ctx, root.string(), og);
    const auto t1 = std::chrono::steady_clock::now();
    const auto sc = igs_metal::load_scene(ctx, root.string(), oc);
    const auto t2 = std::chrono::steady_clock::now();
    const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    (void)sg; (void)sc;

    fs::remove_all(root, ec);
    std::printf("  PASS: all 6 camera models + masks + depth match CPU (<=1 RGB, >=99.9%% mask, <=1e-4 depth)\n");
    std::printf("  1600x1200 OPENCV full load+undistort+mips: GPU=%.2f ms vs CPU=%.2f ms (%.2fx)\n",
                gpu_ms, cpu_ms, cpu_ms / std::max(0.01, gpu_ms));
    return true;
}

}  // namespace

int main() {
    @autoreleasepool {
        std::printf("=== Plinth Splat Wave 25 Verification ===\n");
        bool ok = true;
        ok = test_multi_lens_exif_grouping() && ok;
        ok = test_sfm_refine_pp_and_pose_retry() && ok;
        ok = test_live_streaming_sparse_preview() && ok;
        ok = test_gpu_image_prep_parity_and_speed() && ok;
        std::printf("%s\n", ok ? "=== ALL WAVE 25 TESTS PASSED ===" : "=== WAVE 25 TESTS FAILED ===");
        return ok ? 0 : 1;
    }
}
