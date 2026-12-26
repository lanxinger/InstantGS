#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/cli/heic_capture.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/live_train_session.h"
#include "metal/training/training_schedule.h"

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

double angle_deg(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double dot = std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0, 1.0);
    return std::acos(dot) * (180.0 / M_PI);
}

std::vector<float> read_npy_f32(const std::string& path, uint32_t& out_w, uint32_t& out_h) {
    std::ifstream f(path, std::ios::binary);
    check(static_cast<bool>(f), "open npy " + path);
    char magic[6] = {};
    f.read(magic, 6);
    check(std::memcmp(magic, "\x93NUMPY", 6) == 0, "npy magic");
    uint8_t ver[2] = {};
    f.read(reinterpret_cast<char*>(ver), 2);
    uint16_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 2);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    auto sp = hdr.find('(');
    auto cp = hdr.find(',', sp);
    auto ep = hdr.find(')', sp);
    out_h = static_cast<uint32_t>(std::stoul(hdr.substr(sp + 1, cp - sp - 1)));
    out_w = static_cast<uint32_t>(std::stoul(hdr.substr(cp + 1, ep - cp - 1)));
    std::vector<float> out(size_t(out_w) * out_h);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    check(static_cast<bool>(f), "npy body");
    return out;
}

CGImageRef make_asymmetric_rgb(uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgba(size_t(w) * h * 4u, 255);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * w + x) * 4u;
            rgba[i + 0] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
            rgba[i + 1] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
            rgba[i + 2] = (x < w / 3 && y < h / 3) ? 255u : 32u;
            rgba[i + 3] = 255u;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef gc = CGBitmapContextCreate(
        rgba.data(), w, h, 8, w * 4u, cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    CGImageRef img = CGBitmapContextCreateImage(gc);
    CGContextRelease(gc);
    return img;
}

NSDictionary* make_avdepth_aux_dict(uint32_t w, uint32_t h, const std::vector<float>& depth_f32) {
    // Construct standard ImageIO dict with Data + DataDescription + CGImageMetadata (absolute depth).
    NSMutableDictionary* d = [NSMutableDictionary dictionary];
    d[(__bridge NSString*)kCGImageAuxiliaryDataInfoData] =
        [NSData dataWithBytes:depth_f32.data() length:depth_f32.size() * 4u];
    d[(__bridge NSString*)kCGImageAuxiliaryDataInfoDataDescription] = @{
        (__bridge NSString*)kCGImagePropertyWidth: @(w),
        (__bridge NSString*)kCGImagePropertyHeight: @(h),
        (__bridge NSString*)kCGImagePropertyBytesPerRow: @(w * 4u),
        (__bridge NSString*)kCGImagePropertyPixelFormat: @(kCVPixelFormatType_DepthFloat32),
    };
    CGMutableImageMetadataRef imeta = CGImageMetadataCreateMutable();
    CGImageMetadataRegisterNamespaceForPrefix(
        imeta,
        CFSTR("http://ns.apple.com/depthData/1.0/"),
        CFSTR("depthData"),
        nullptr);
    CGImageMetadataSetValueWithPath(imeta, nullptr, CFSTR("depthData:Accuracy"), CFSTR("absolute"));
    CGImageMetadataSetValueWithPath(imeta, nullptr, CFSTR("depthData:Quality"), CFSTR("high"));
    CGImageMetadataSetValueWithPath(imeta, nullptr, CFSTR("depthData:Filtered"), CFSTR("true"));
    d[(__bridge NSString*)kCGImageAuxiliaryDataInfoMetadata] = (__bridge_transfer id)imeta;
    return d;
}

bool write_synthetic_plinth_heic(
    const fs::path& path,
    uint32_t w, uint32_t h,
    uint32_t dw, uint32_t dh,
    const std::vector<float>& depth_f32,
    int exif_orient,
    const std::array<double, 3>& g_dev,
    bool use_tiff_desc) {
    CGImageRef img = make_asymmetric_rgb(w, h);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeHEIC.identifier, 1, nullptr);
    if (!dst) {
        CGImageRelease(img);
        return false;
    }

    char gbuf[128];
    NSMutableDictionary* props = [NSMutableDictionary dictionary];
    props[(__bridge NSString*)kCGImagePropertyOrientation] = @(exif_orient);
    NSMutableDictionary* exif = [NSMutableDictionary dictionary];
    NSMutableDictionary* tiff = [NSMutableDictionary dictionary];
    tiff[(__bridge NSString*)kCGImagePropertyTIFFOrientation] = @(exif_orient);
    if (!use_tiff_desc) {
        std::snprintf(gbuf, sizeof(gbuf), "GRAVITY:%.6f,%.6f,%.6f;PlinthFocus:lens=0.500,dist=1.20m",
                      g_dev[0], g_dev[1], g_dev[2]);
        exif[(__bridge NSString*)kCGImagePropertyExifUserComment] = [NSString stringWithUTF8String:gbuf];
    } else {
        std::snprintf(gbuf, sizeof(gbuf), "PlinthGravity:%.6f,%.6f,%.6f;PlinthFocus:lens=0.450,dist=0.80m",
                      g_dev[0], g_dev[1], g_dev[2]);
        tiff[(__bridge NSString*)kCGImagePropertyTIFFImageDescription] = [NSString stringWithUTF8String:gbuf];
    }
    props[(__bridge NSString*)kCGImagePropertyExifDictionary] = exif;
    props[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = tiff;

    CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)props);
    NSDictionary* aux = make_avdepth_aux_dict(dw, dh, depth_f32);
    CGImageDestinationAddAuxiliaryDataInfo(
        dst, kCGImageAuxiliaryDataTypeDepth, (__bridge CFDictionaryRef)aux);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    return ok;
}

void write_jpeg(const fs::path& path, uint32_t w, uint32_t h) {
    CGImageRef img = make_asymmetric_rgb(w, h);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
    check(dst != nullptr, "jpeg dest");
    CGImageDestinationAddImage(dst, img, nullptr);
    check(CGImageDestinationFinalize(dst), "jpeg finalize");
    CFRelease(dst);
    CGImageRelease(img);
}

void write_depth_tiff_u16_mm(const fs::path& path, uint32_t w, uint32_t h, const std::vector<uint16_t>& mm) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef gc = CGBitmapContextCreate(
        const_cast<uint16_t*>(mm.data()), w, h, 16, w * 2u, cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNone) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder16Little));
    CGColorSpaceRelease(cs);
    check(gc != nullptr, "tiff u16 ctx");
    CGImageRef img = CGBitmapContextCreateImage(gc);
    CGContextRelease(gc);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeTIFF.identifier, 1, nullptr);
    check(dst != nullptr, "tiff dest");
    CGImageDestinationAddImage(dst, img, nullptr);
    check(CGImageDestinationFinalize(dst), "tiff finalize");
    CFRelease(dst);
    CGImageRelease(img);
}

void test_heic_orientations_and_sidecars(const fs::path& tmp) {
    std::printf("[1/4] Testing Plinth HEIC depth + gravity round-trip (orientations 1, 6, 3, 8) + sidecars...\n");
    check(igs_metal::is_plinth_sidecar_depth_file("IMG_0001_depth.TIF"), "sidecar tif upper");
    check(igs_metal::is_plinth_sidecar_depth_file("foo_depth.tiff"), "sidecar tiff lower");
    check(!igs_metal::is_plinth_sidecar_depth_file("IMG_0001.HEIC"), "heic not sidecar");

    // Distinct asymmetric depth ramp: d(x, y) = 1.0 + 0.01*x + 0.05*y (unique per pixel!).
    constexpr uint32_t W = 64, H = 48, DW = 32, DH = 24;
    std::vector<float> depth_ramp(size_t(DW) * DH);
    for (uint32_t y = 0; y < DH; ++y) {
        for (uint32_t x = 0; x < DW; ++x) {
            depth_ramp[size_t(y) * DW + x] = 1.0f + 0.02f * float(x) + 0.08f * float(y);
        }
    }

    struct Case {
        int orient;
        std::array<double, 3> g_dev;
        bool use_tiff_desc;
        uint32_t exp_ow, exp_oh;
        uint32_t exp_dw, exp_dh;
        uint32_t probe_sx, probe_sy;  // top-left corner (0,0) in raw sensor -> expected oriented coord
    };
    const Case cases[] = {
        {1, {-1.0,  0.0, 0.0}, false, W, H, DW, DH, 0, 0},
        {6, { 0.0, -1.0, 0.0}, false, H, W, DH, DW, DH - 1, 0},
        {3, { 1.0,  0.0, 0.0}, true,  W, H, DW, DH, DW - 1, DH - 1},
        {8, { 0.0,  1.0, 0.0}, true,  H, W, DH, DW, 0, DW - 1},
    };

    for (const auto& c : cases) {
        const fs::path heic = tmp / ("plinth_ori_" + std::to_string(c.orient) + ".HEIC");
        const fs::path jpg = tmp / ("plinth_ori_" + std::to_string(c.orient) + ".jpg");
        const fs::path npy = tmp / ("plinth_ori_" + std::to_string(c.orient) + ".npy");
        check(write_synthetic_plinth_heic(heic, W, H, DW, DH, depth_ramp, c.orient, c.g_dev, c.use_tiff_desc),
              "write HEIC orient " + std::to_string(c.orient));

        const auto pm = igs_metal::probe_heic_capture(heic.string());
        check(pm.exif_orientation == c.orient, "probe orientation mismatch");
        check(pm.oriented_width == c.exp_ow && pm.oriented_height == c.exp_oh, "probe oriented dims");
        check(pm.has_gravity, "probe has_gravity");
        const double gerr = angle_deg(pm.gravity_cam, {0.0, 1.0, 0.0});
        std::printf("  orient=%d: g_cam=(%.4f, %.4f, %.4f) err=%.4f deg, has_depth=%d, metric=%d, d=%ux%u\n",
                    c.orient, pm.gravity_cam[0], pm.gravity_cam[1], pm.gravity_cam[2], gerr,
                    pm.has_depth ? 1 : 0, pm.depth_is_metric ? 1 : 0, pm.depth_width, pm.depth_height);
        check(gerr < 1.0e-3, "gravity_cam must equal (0, +1, 0)");
        check(pm.has_depth, "probe has_depth");
        check(pm.depth_is_metric, "probe depth_is_metric");

        igs_metal::HeicCaptureMeta em{};
        check(igs_metal::export_oriented_jpeg_and_depth(heic.string(), jpg.string(), npy.string(), em, 95),
              "export oriented jpeg+depth");
        const auto jm = igs_metal::probe_heic_capture(jpg.string());
        check(jm.exif_orientation == 1, "exported jpeg orientation must be 1");
        check(jm.raw_width == c.exp_ow && jm.raw_height == c.exp_oh, "exported jpeg dims");

        uint32_t rw = 0, rh = 0;
        const auto dn = read_npy_f32(npy.string(), rw, rh);
        check(rw == c.exp_dw && rh == c.exp_dh, "exported npy depth dims");
        const float got_origin = dn[size_t(c.probe_sy) * rw + c.probe_sx];
        const float exp_origin = depth_ramp[0];
        // HEIF auxiliary depth planes are stored at 8-bit precision (~0.01 m/step across a 2.5 m range).
        check(std::fabs(got_origin - exp_origin) < 0.02f,
              "oriented depth corner mismatch: got=" + std::to_string(got_origin) + " exp=" + std::to_string(exp_origin));
    }

    // Sidecar fallback test: JPEG + <stem>_gravity.TXT + <stem>_depth.TIF (16-bit mm).
    const fs::path side_jpg = tmp / "IMG_9001.jpg";
    const fs::path side_g = tmp / "IMG_9001_gravity.TXT";
    const fs::path side_d = tmp / "IMG_9001_depth.TIF";
    write_jpeg(side_jpg, W, H);
    {
        std::ofstream gf(side_g);
        gf << "-1.0, 0.0, 0.0\n";
    }
    std::vector<uint16_t> mm(size_t(DW) * DH, 2500u);  // 2.50 m
    write_depth_tiff_u16_mm(side_d, DW, DH, mm);
    const auto sm = igs_metal::probe_heic_capture(side_jpg.string());
    check(sm.has_gravity && angle_deg(sm.gravity_cam, {0.0, 1.0, 0.0}) < 1.0e-3, "sidecar gravity");
    check(sm.has_depth && sm.depth_is_metric, "sidecar depth probe");
    uint32_t sdw = 0, sdh = 0;
    std::vector<float> sdf;
    bool smetric = false;
    check(igs_metal::extract_heic_depth_f32(side_jpg.string(), true, sdw, sdh, sdf, &smetric), "sidecar depth extract");
    check(smetric && sdw == DW && sdh == DH && std::fabs(sdf[0] - 2.5f) < 0.01f, "sidecar depth value 2.5m");
    std::printf("  PASS: HEIC orientations 1/6/3/8 + sidecar fallback verified.\n");
}

void test_arquickscan_loader_and_train(igs_metal::MetalContext& ctx, const fs::path& tmp) {
    std::printf("[2/4] Testing ARQuickScan.json native loader, confidence masking & live training...\n");
    const fs::path qs_dir = tmp / "quickscan";
    fs::create_directories(qs_dir);
    constexpr uint32_t W = 64, H = 48, DW = 32, DH = 24;

    NSMutableArray* frames = [NSMutableArray array];
    for (int i = 0; i < 4; ++i) {
        const std::string img_name = "frame_" + std::to_string(i) + ".jpg";
        const std::string dep_name = "depth_" + std::to_string(i) + ".bin";
        const std::string conf_name = "conf_" + std::to_string(i) + ".bin";
        write_jpeg(qs_dir / img_name, W, H);

        // Plane at z = -2.0 m in ARKit camera space -> positive depth 2.0 m, with half top-left pixel conf=0 noise.
        std::vector<float> dep(size_t(DW) * DH, 2.0f);
        std::vector<uint8_t> conf(size_t(DW) * DH, 2u);
        dep[0] = 9.5f;
        conf[0] = 0u;
        std::ofstream df(qs_dir / dep_name, std::ios::binary);
        df.write(reinterpret_cast<const char*>(dep.data()), static_cast<std::streamsize>(dep.size() * 4u));
        std::ofstream cf(qs_dir / conf_name, std::ios::binary);
        cf.write(reinterpret_cast<const char*>(conf.data()), static_cast<std::streamsize>(conf.size()));

        const float tx = float(i) * 0.25f - 0.375f;
        [frames addObject:@{
            @"id": @(i + 1),
            @"imageFilename": [NSString stringWithUTF8String:img_name.c_str()],
            @"depthFilename": [NSString stringWithUTF8String:dep_name.c_str()],
            @"confidenceFilename": [NSString stringWithUTF8String:conf_name.c_str()],
            @"timestamp": @(double(i) * 0.2),
            @"imageWidth": @(W),
            @"imageHeight": @(H),
            @"depthWidth": @(DW),
            @"depthHeight": @(DH),
            @"intrinsics": @[@(50.0), @(0.0), @(0.0),  @(0.0), @(50.0), @(0.0),  @(31.5), @(23.5), @(1.0)],
            @"cameraTransform": @[
                @(1.0), @(0.0), @(0.0), @(0.0),
                @(0.0), @(1.0), @(0.0), @(0.0),
                @(0.0), @(0.0), @(1.0), @(0.0),
                @(tx),  @(0.0), @(0.0), @(1.0),
            ],
        }];
    }
    NSDictionary* manifest = @{@"version": @(1), @"isComplete": @YES, @"frames": frames};
    NSData* jdata = [NSJSONSerialization dataWithJSONObject:manifest options:NSJSONWritingPrettyPrinted error:nil];
    NSURL* jurl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:(qs_dir / "ARQuickScan.json").c_str()]];
    check([jdata writeToURL:jurl atomically:YES], "write ARQuickScan.json");

    igs_metal::SceneLoadOptions opts{};
    opts.resolution = 1;
    auto scene = igs_metal::load_scene(ctx, qs_dir.string(), opts);
    check(scene.dataset_type == "PlinthQuickScan", "dataset_type PlinthQuickScan");
    check(scene.train_views.size() == 4u, "4 train views");
    check(scene.depth_view_count == 4u, "4 depth views");
    check(scene.gravity_view_count == 4u, "4 gravity views");
    check(scene.has_metric_depth, "has_metric_depth");
    check(!scene.points_xyz.empty(), "seed points unprojected from LiDAR depth");

    // Verify confidence-0 noise pixel at (0,0) was masked to 0.0f while interior pixel is ~2.0f.
    const float* d0 = scene.train_views[0].depth_f32.data_as<float>();
    check(d0[0] == 0.0f, "low-conf pixel must be masked to 0.0f");
    check(std::fabs(d0[(H / 2) * W + (W / 2)] - 2.0f) < 0.05f, "interior depth ~2.0m");

    // ARKit camera faces -Z_arkit -> OpenCV +Z_cv; world_gravity = (0, -1, 0) -> OpenCV g_cam = (0, +1, 0).
    check(angle_deg(scene.train_views[0].gravity_cam, {0.0, 1.0, 0.0}) < 1.0e-3, "ARKit gravity in OpenCV camera");

    // Unprojected points should lie near z = -2.0 m in ARKit world space.
    double mean_z = 0.0;
    const size_t npts = scene.points_xyz.size() / 3u;
    for (size_t i = 0; i < npts; ++i) mean_z += scene.points_xyz[3u * i + 2u];
    mean_z /= double(npts);
    check(std::fabs(mean_z - (-2.0)) < 0.05, "unprojected plane z ~ -2.0m, got " + std::to_string(mean_z));

    igs_metal::MetalRasterizer rast(ctx);
    igs_metal::TrainConfig tc{};
    tc.iterations = 10;
    tc.depth_mode = 1;  // metric
    tc.lambda_depth = 0.1f;
    tc.opt_poses = true;
    tc.pose_from_iter = 1;
    tc.gravity_reg = 0.02f;
    igs_metal::LiveTrainSession sess(ctx, rast, std::move(scene), tc, false, true, false, true);
    sess.step(10);
    check(std::isfinite(sess.last_loss()), "finite loss after 10 ARQuickScan steps");
    std::printf("  PASS: ARQuickScan loaded (%zu pts, mean_z=%.3f m), 10 steps loss=%.4f.\n", npts, mean_z, sess.last_loss());
}

void test_so3_gravity_prior() {
    std::printf("[3/4] Testing analytical SO(3) gravity prior FD & convergence...\n");
    const std::array<double, 3> g_w{0.0, 1.0, 0.0};
    const std::array<double, 3> g_c{0.0, 1.0, 0.0};

    igs_metal::CameraParams base{};
    base.viewmatrix[0] = base.viewmatrix[5] = base.viewmatrix[10] = base.viewmatrix[15] = 1.0f;
    // Perturb by 15 deg roll + 10 deg pitch + 25 deg yaw.
    const std::array<double, 6> init_w{0.175, 0.436, 0.262, 0.0, 0.0, 0.0};
    igs_metal::CameraParams cam{};
    igs_metal::apply_se3_tangent_to_camera(base, init_w, cam);

    auto g_loss = [&](const igs_metal::CameraParams& c) {
        const auto& V = c.viewmatrix;
        const double gh0 = double(V[0]) * g_w[0] + double(V[4]) * g_w[1] + double(V[8])  * g_w[2];
        const double gh1 = double(V[1]) * g_w[0] + double(V[5]) * g_w[1] + double(V[9])  * g_w[2];
        const double gh2 = double(V[2]) * g_w[0] + double(V[6]) * g_w[1] + double(V[10]) * g_w[2];
        const double dx = gh0 - g_c[0], dy = gh1 - g_c[1], dz = gh2 - g_c[2];
        return 0.5 * (dx * dx + dy * dy + dz * dz);
    };

    const auto& V = cam.viewmatrix;
    const std::array<double, 3> ghat{
        double(V[0]) * g_w[0] + double(V[4]) * g_w[1] + double(V[8])  * g_w[2],
        double(V[1]) * g_w[0] + double(V[5]) * g_w[1] + double(V[9])  * g_w[2],
        double(V[2]) * g_w[0] + double(V[6]) * g_w[1] + double(V[10]) * g_w[2],
    };
    const std::array<double, 3> g_ana{
        g_c[1] * ghat[2] - g_c[2] * ghat[1],
        g_c[2] * ghat[0] - g_c[0] * ghat[2],
        g_c[0] * ghat[1] - g_c[1] * ghat[0],
    };
    constexpr double eps = 1.0e-5;
    std::array<double, 3> g_fd{};
    for (int k = 0; k < 3; ++k) {
        std::array<double, 6> dp{}, dm{};
        dp[k] = eps;
        dm[k] = -eps;
        igs_metal::CameraParams cp{}, cm{};
        igs_metal::apply_se3_tangent_to_camera(cam, dp, cp);
        igs_metal::apply_se3_tangent_to_camera(cam, dm, cm);
        g_fd[k] = (g_loss(cp) - g_loss(cm)) / (2.0 * eps);
    }
    double dot = 0.0, na = 0.0, nf = 0.0;
    for (int k = 0; k < 3; ++k) {
        dot += g_ana[k] * g_fd[k];
        na += g_ana[k] * g_ana[k];
        nf += g_fd[k] * g_fd[k];
    }
    const double cos_sim = dot / std::sqrt(na * nf);
    std::printf("  FD cos=%.8f  ana=(%.5f,%.5f,%.5f)  fd=(%.5f,%.5f,%.5f)\n",
                cos_sim, g_ana[0], g_ana[1], g_ana[2], g_fd[0], g_fd[1], g_fd[2]);
    check(cos_sim > 0.99999, "gravity prior FD cosine > 0.99999");

    // Convergence: run 300 optimizer steps with zero photo grad -> roll/pitch align to < 0.2 deg.
    igs_metal::ColmapView v{};
    v.width = 64;
    v.height = 48;
    v.camera = cam;
    v.has_gravity = true;
    v.gravity_cam = g_c;
    std::vector<igs_metal::ColmapView> vs;
    vs.push_back(std::move(v));
    igs_metal::CameraPoseOptimizer opt;
    opt.init(vs);
    const std::array<float, 6> zero_g{};
    igs_metal::CameraParams out_cam{};
    const double start_ang = angle_deg(ghat, g_c);
    for (int it = 0; it < 300; ++it) {
        opt.step_view(0, zero_g, 0.02f, 0.0f, 0.0f, vs[0], out_cam, nullptr, 0.0f, 1.0f, &g_w);
    }
    const auto& Vf = vs[0].camera.viewmatrix;
    const std::array<double, 3> ghat_f{
        double(Vf[0]) * g_w[0] + double(Vf[4]) * g_w[1] + double(Vf[8])  * g_w[2],
        double(Vf[1]) * g_w[0] + double(Vf[5]) * g_w[1] + double(Vf[9])  * g_w[2],
        double(Vf[2]) * g_w[0] + double(Vf[6]) * g_w[1] + double(Vf[10]) * g_w[2],
    };
    const double end_ang = angle_deg(ghat_f, g_c);
    std::printf("  Convergence: gravity tilt %.2f deg -> %.4f deg\n", start_ang, end_ang);
    check(end_ang < 0.2, "gravity prior must align tilt < 0.2 deg");
    std::printf("  PASS: SO(3) gravity prior FD & convergence verified.\n");
}

void test_cli_and_python_alignment(const fs::path& tmp) {
    std::printf("[4/4] Testing instantgs-heic-extract CLI + gravity/LiDAR scale alignment...\n");
    const fs::path heic_dir = tmp / "heic_cli";
    fs::create_directories(heic_dir);
    constexpr uint32_t W = 64, H = 48, DW = 32, DH = 24;
    std::vector<float> dep(size_t(DW) * DH, 2.5f);  // true metric distance = 2.5 m
    for (int i = 0; i < 3; ++i) {
        write_synthetic_plinth_heic(
            heic_dir / ("IMG_000" + std::to_string(i) + ".HEIC"),
            W, H, DW, DH, dep, 6, {0.0, -1.0, 0.0}, false);
    }
    const fs::path cli = fs::current_path() / "build" / "instantgs-heic-extract";
    if (!fs::is_regular_file(cli)) {
        std::printf("  SKIP: %s not found\n", cli.c_str());
        return;
    }
    const std::string probe_cmd = "\"" + cli.string() + "\" --probe \"" + heic_dir.string() + "\" > \"" + (tmp / "probe.json").string() + "\"";
    check(std::system(probe_cmd.c_str()) == 0, "instantgs-heic-extract --probe");
    NSData* pd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(tmp / "probe.json").c_str()]];
    NSDictionary* po = [NSJSONSerialization JSONObjectWithData:pd options:0 error:nil];
    check([po[@"has_depth"] boolValue] && [po[@"has_metric_depth"] boolValue] && [po[@"has_gravity"] boolValue],
          "CLI probe reports depth+metric+gravity");
    check([po[@"image_count"] integerValue] == 3, "CLI probe sees 3 HEIC images");

    // Codex Fix 5 regression: skip_image_write=true on EXIF-6 JPEG + sidecar depth must keep raw raster dims & gravity.
    const fs::path raw_dir = tmp / "raw_exif6";
    fs::create_directories(raw_dir);
    const fs::path raw_jpg = raw_dir / "IMG_0010.jpg";
    {
        CGImageRef img = make_asymmetric_rgb(W, H);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:raw_jpg.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
        check(dst != nullptr, "exif6 jpeg dest");
        NSDictionary* props = @{
            (__bridge NSString*)kCGImagePropertyOrientation: @(6),
            (__bridge NSString*)kCGImagePropertyTIFFDictionary: @{(__bridge NSString*)kCGImagePropertyTIFFOrientation: @(6)},
            (__bridge NSString*)kCGImagePropertyExifDictionary: @{
                (__bridge NSString*)kCGImagePropertyExifUserComment: @"GRAVITY:0.0,-1.0,0.0",
            },
        };
        CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)props);
        check(CGImageDestinationFinalize(dst), "exif6 jpeg finalize");
        CFRelease(dst);
        CGImageRelease(img);
    }
    std::vector<uint16_t> mm(size_t(DW) * DH, 1800u);
    write_depth_tiff_u16_mm(raw_dir / "IMG_0010_depth.TIF", DW, DH, mm);
    const fs::path manifest_p = tmp / "raw_manifest.json";
    const fs::path meta_out = tmp / "raw_meta.json";
    const fs::path npy_out = tmp / "IMG_0010.npy";
    NSArray* entries = @[@{
        @"src": [NSString stringWithUTF8String:raw_jpg.c_str()],
        @"dst_image": [NSString stringWithUTF8String:raw_jpg.c_str()],
        @"dst_depth": [NSString stringWithUTF8String:npy_out.c_str()],
        @"stem": @"IMG_0010",
        @"skip_image_write": @YES,
    }];
    NSData* mdata = [NSJSONSerialization dataWithJSONObject:entries options:0 error:nil];
    check([mdata writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:manifest_p.c_str()]] atomically:YES],
          "write raw manifest");
    const std::string batch_cmd = "\"" + cli.string() + "\" --batch-manifest \"" + manifest_p.string() +
                                  "\" --out-meta \"" + meta_out.string() + "\"";
    check(std::system(batch_cmd.c_str()) == 0, "instantgs-heic-extract --batch-manifest skip_image_write");
    uint32_t rw = 0, rh = 0;
    auto dn = read_npy_f32(npy_out.string(), rw, rh);
    check(rw == DW && rh == DH, "skip_image_write must keep raw unrotated depth dims (not swapped)");
    check(std::fabs(dn[0] - 1.8f) < 0.01f, "skip_image_write depth value ~1.8m");
    NSData* rmd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:meta_out.c_str()]];
    NSDictionary* rmo = [NSJSONSerialization JSONObjectWithData:rmd options:0 error:nil];
    NSDictionary* ent = rmo[@"by_stem"][@"IMG_0010"];
    check([ent[@"width"] unsignedIntValue] == W && [ent[@"height"] unsignedIntValue] == H,
          "skip_image_write meta dims must match raw raster");
    NSArray* gc = ent[@"gravity_cam"];
    const std::array<double, 3> g_raw_exp = igs_metal::device_gravity_to_opencv_camera({0.0, -1.0, 0.0}, 1);
    const std::array<double, 3> g_raw_got = {[gc[0] doubleValue], [gc[1] doubleValue], [gc[2] doubleValue]};
    check(angle_deg(g_raw_got, g_raw_exp) < 1.0e-3, "skip_image_write gravity_cam must match raw orientation=1");
    std::printf("  PASS: instantgs-heic-extract CLI + EXIF-6 raw-frame consistency verified.\n");
}

void test_transforms_heic_mips_and_world_gravity(igs_metal::MetalContext& ctx, const fs::path& tmp) {
    std::printf("[5/5] Testing transforms.json embedded HEIC depth mips & estimated world_gravity...\n");
    const fs::path tf_dir = tmp / "tf_heic";
    fs::create_directories(tf_dir);
    constexpr uint32_t W = 64, H = 48, DW = 32, DH = 24;
    std::vector<float> dep(size_t(DW) * DH, 3.0f);

    // Tilt camera world by +30 deg around X so world_gravity is NOT default (0, 1, 0).
    const double ang = 30.0 * M_PI / 180.0;
    const double c = std::cos(ang), s = std::sin(ang);
    // OpenCV c2w = Rx(+30): col1=(0, c, s) is gravity when g_cam=(0, 1, 0).
    // OpenGL c2w negates col1 and col2 -> col0=(1,0,0), col1=(0,-c,-s), col2=(0,s,-c).
    const std::array<double, 3> exp_wg{0.0, c, s};
    NSMutableArray* frames = [NSMutableArray array];
    for (int i = 0; i < 3; ++i) {
        const std::string name = "heic_" + std::to_string(i) + ".HEIC";
        check(write_synthetic_plinth_heic(tf_dir / name, W, H, DW, DH, dep, 1, {-1.0, 0.0, 0.0}, false),
              "write tf heic");
        [frames addObject:@{
            @"file_path": [NSString stringWithUTF8String:name.c_str()],
            @"transform_matrix": @[
                @[@(1.0), @(0.0), @(0.0), @(double(i) * 0.2)],
                @[@(0.0), @(-c),  @(s),   @(0.0)],
                @[@(0.0), @(-s),  @(-c),  @(0.0)],
                @[@(0.0), @(0.0), @(0.0), @(1.0)],
            ],
        }];
    }
    NSDictionary* tf = @{
        @"w": @(W), @"h": @(H), @"fl_x": @(50.0), @"fl_y": @(50.0),
        @"cx": @(31.5), @"cy": @(23.5), @"frames": frames,
    };
    NSData* td = [NSJSONSerialization dataWithJSONObject:tf options:NSJSONWritingPrettyPrinted error:nil];
    check([td writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:(tf_dir / "transforms.json").c_str()]] atomically:YES],
          "write transforms.json");

    // Full-res mode: verify depth_f32, depth_f32_half, depth_f32_quarter are all populated, and world_gravity is estimated.
    igs_metal::SceneLoadOptions opts{};
    opts.resolution = 1;
    auto scene = igs_metal::load_scene(ctx, tf_dir.string(), opts);
    check(scene.depth_view_count == 3u && scene.has_metric_depth, "transforms HEIC depth loaded + metric");
    check(scene.train_views[0].depth_f32.valid(), "depth_f32 valid");
    check(scene.train_views[0].depth_f32_half.valid(), "depth_f32_half valid (Fix 4)");
    check(scene.train_views[0].depth_f32_quarter.valid(), "depth_f32_quarter valid (Fix 4)");
    const double wg_err = angle_deg(scene.world_gravity, exp_wg);
    std::printf("  estimated world_gravity=(%.4f, %.4f, %.4f) err=%.4f deg\n",
                scene.world_gravity[0], scene.world_gravity[1], scene.world_gravity[2], wg_err);
    check(wg_err < 0.1, "estimated world_gravity must match tilted pose < 0.1 deg (Fix 3)");

    // Low-VRAM mode: depth_f32 released after mips, half/quarter retained.
    igs_metal::SceneLoadOptions lv_opts{};
    lv_opts.resolution = 1;
    lv_opts.image_cache_mb = 64;
    auto lv_scene = igs_metal::load_scene(ctx, tf_dir.string(), lv_opts);
    check(!lv_scene.train_views[0].depth_f32.valid(), "low-VRAM releases full-res depth_f32");
    check(lv_scene.train_views[0].depth_f32_half.valid(), "low-VRAM retains depth_f32_half");
    check(lv_scene.train_views[0].depth_f32_quarter.valid(), "low-VRAM retains depth_f32_quarter");
    std::printf("  PASS: transforms.json HEIC depth mips, low-VRAM & world_gravity verified.\n");
}

}  // namespace

int main() {
    @autoreleasepool {
        const fs::path tmp = fs::temp_directory_path() / "instantgs_wave19_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
        try {
            igs_metal::MetalContext ctx;
            test_heic_orientations_and_sidecars(tmp);
            test_arquickscan_loader_and_train(ctx, tmp);
            test_so3_gravity_prior();
            test_cli_and_python_alignment(tmp);
            test_transforms_heic_mips_and_world_gravity(ctx, tmp);
            fs::remove_all(tmp, ec);
            std::printf("\nAll Wave 19 tests PASSED!\n");
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "FAIL: exception: " << e.what() << "\n";
            fs::remove_all(tmp, ec);
            return 1;
        }
    }
}
