#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#import "metal/studio/Bridge/IGSStudioEngine.h"

#include "metal/cli/colmap_loader.h"
#include "metal/cli/heic_capture.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

static bool test_visual_hull_culling() {
    std::printf("[1/3] Testing visual-hull floater culling (100 interior + 100 background floaters)...\n");
    igs_metal::MetalContext ctx("build/instantgs_metal.metallib");
    igs_metal::MetalRasterizer rast(ctx);

    const uint32_t P = 200;
    std::vector<float> means(P * 3, 0.0f);
    std::vector<float> scales(P * 3, -3.5f);
    std::vector<float> rots(P * 4, 0.0f);
    std::vector<float> ops(P, 2.0f);
    std::vector<float> dc(P * 3, 0.5f);
    for (uint32_t i = 0; i < P; ++i) {
        rots[i * 4 + 0] = 1.0f;
        if (i < 100) {
            // Interior object near origin (0, 0, 0)
            means[i * 3 + 0] = -0.15f + 0.03f * float(i % 10);
            means[i * 3 + 1] = -0.15f + 0.03f * float(i / 10);
            means[i * 3 + 2] = 0.0f;
        } else {
            // Background floaters far outside central silhouette in X
            const uint32_t k = i - 100;
            means[i * 3 + 0] = (k % 2 == 0 ? 1.8f : -1.8f) + 0.02f * float(k % 10);
            means[i * 3 + 1] = -0.15f + 0.03f * float(k / 10);
            means[i * 3 + 2] = 0.0f;
        }
    }
    igs_metal::GaussianScene gs{};
    gs.count = P;
    gs.sh_degree = 0;
    gs.means3D = means.data();
    gs.scales_raw = scales.data();
    gs.rotations = rots.data();
    gs.opacities = ops.data();
    gs.sh_dc = dc.data();
    rast.upload_gaussians(gs);

    igs_metal::MetalTrainer trainer(ctx, rast);
    trainer.reset_optimizer();
    igs_metal::DensityManager density(ctx, rast, trainer);

    // 4 identical cameras at z = -4 looking along +Z with centered 32x32 mask inside 128x128 frame.
    const uint32_t W = 128, H = 128;
    std::vector<uint8_t> mask_data(W * H, 0u);
    for (uint32_t y = 44; y < 84; ++y)
        for (uint32_t x = 44; x < 84; ++x)
            mask_data[y * W + x] = 255u;

    std::vector<igs_metal::ColmapView> views;
    for (int v = 0; v < 4; ++v) {
        igs_metal::ColmapView cv{};
        cv.width = W;
        cv.height = H;
        cv.has_mask = true;
        cv.camera.tan_fovx = 0.7f;
        cv.camera.tan_fovy = 0.7f;
        // Row-major W2C^T translating world origin to (0, 0, +4)
        cv.camera.viewmatrix[0] = 1.0f;
        cv.camera.viewmatrix[5] = 1.0f;
        cv.camera.viewmatrix[10] = 1.0f;
        cv.camera.viewmatrix[14] = 4.0f;
        cv.camera.viewmatrix[15] = 1.0f;
        cv.mask_chw = ctx.make_buffer(mask_data.size());
        std::memcpy(cv.mask_chw.data(), mask_data.data(), mask_data.size());
        views.push_back(std::move(cv));
    }

    const auto stats = density.run_visual_hull_prune(views, nullptr, 4, 0.5f, 4.0f);
    if (stats.count_before != 200 || stats.count_after != 100 || stats.pruned != 100) {
        std::cerr << "  Unexpected prune stats: before=" << stats.count_before
                  << " after=" << stats.count_after << " pruned=" << stats.pruned << "\n";
        return false;
    }
    std::printf("  PASS: visual-hull pruned %u/%u background floaters, kept all %u interior splats.\n",
                stats.pruned, stats.count_before, stats.count_after);
    return true;
}

static bool write_jpeg_with_exif(const fs::path& path, uint8_t gray_val, double exp_time, double f_num, double iso) {
    const int W = 32, H = 32;
    std::vector<uint8_t> rgba(W * H * 4, 255);
    for (int i = 0; i < W * H; ++i) {
        rgba[i * 4 + 0] = gray_val;
        rgba[i * 4 + 1] = gray_val;
        rgba[i * 4 + 2] = gray_val;
    }
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGImageRef cg = CGImageCreate(W, H, 8, 32, W * 4, cs,
                                  static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big),
                                  prov, nullptr, false, kCGRenderingIntentDefault);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
    NSDictionary* exif = @{
        (__bridge NSString*)kCGImagePropertyExifExposureTime: @(exp_time),
        (__bridge NSString*)kCGImagePropertyExifFNumber: @(f_num),
        (__bridge NSString*)kCGImagePropertyExifISOSpeedRatings: @[@(static_cast<int>(std::lround(iso)))],
    };
    NSDictionary* props = @{
        (__bridge NSString*)kCGImagePropertyExifDictionary: exif,
        (__bridge NSString*)kCGImageDestinationLossyCompressionQuality: @1.0,
    };
    CGImageDestinationAddImage(dst, cg, (__bridge CFDictionaryRef)props);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(cg);
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(prov);
    return ok;
}

static uint8_t lin_to_srgb_u8(float lin) {
    const float s = (lin <= 0.0031308f) ? (12.92f * lin) : (1.055f * std::pow(lin, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
}

static bool test_exif_exposure_compensation() {
    std::printf("[2/3] Testing iOS EXIF EV100 extraction & linear exposure normalization...\n");
    const fs::path dir = fs::temp_directory_path() / "instantgs_wave23_exif_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    // Base linear luminance = 0.25 at EV100(1/100, f/2.0, ISO100) = log2(400) = 8.643856
    const uint8_t s_mid = lin_to_srgb_u8(0.25f);
    const uint8_t s_dark = lin_to_srgb_u8(0.125f);  // 1 stop faster shutter (1/200)
    const uint8_t s_bright = lin_to_srgb_u8(0.50f); // 1 stop slower shutter (1/50)
    const fs::path p0 = dir / "v0.jpg", p1 = dir / "v1.jpg", p2 = dir / "v2.jpg", pt = dir / "vt.jpg";
    const fs::path pn_lo = dir / "pn_lo.jpg", pn_hi = dir / "pn_hi.jpg";
    if (!write_jpeg_with_exif(p0, s_mid, 1.0 / 100.0, 2.0, 100.0) ||
        !write_jpeg_with_exif(p1, s_dark, 1.0 / 200.0, 2.0, 100.0) ||
        !write_jpeg_with_exif(p2, s_bright, 1.0 / 50.0, 2.0, 100.0) ||
        !write_jpeg_with_exif(pt, s_dark, 1.0 / 200.0, 2.0, 100.0) ||
        !write_jpeg_with_exif(pn_lo, 250, 1.0 / 99.9, 2.0, 100.0) ||
        !write_jpeg_with_exif(pn_hi, 250, 1.0 / 100.1, 2.0, 100.0)) return false;

    const auto m0 = igs_metal::probe_heic_capture(p0.string());
    const auto m1 = igs_metal::probe_heic_capture(p1.string());
    const auto m2 = igs_metal::probe_heic_capture(p2.string());
    if (!m0.has_exposure || !m1.has_exposure || !m2.has_exposure) {
        std::cerr << "  Missing EXIF exposure: " << m0.has_exposure << "," << m1.has_exposure << "," << m2.has_exposure
                  << " (t=" << m0.exposure_time << " f=" << m0.f_number << " iso=" << m0.iso << ")\n";
        return false;
    }
    if (std::abs((m1.ev100 - m0.ev100) - 1.0) > 0.02 || std::abs((m2.ev100 - m0.ev100) + 1.0) > 0.02) {
        std::cerr << "  EXIF EV100 delta mismatch: " << m0.ev100 << ", " << m1.ev100 << ", " << m2.ev100 << "\n";
        return false;
    }

    igs_metal::MetalContext ctx("build/instantgs_metal.metallib");
    igs_metal::ColmapScene scene;
    const uint8_t vals[3] = {s_mid, s_dark, s_bright};
    const fs::path paths[3] = {p0, p1, p2};
    for (int i = 0; i < 3; ++i) {
        igs_metal::ColmapView cv{};
        cv.image_path = paths[i].string();
        cv.width = 8; cv.height = 8;
        cv.image_chw = ctx.make_buffer(3 * 64);
        std::memset(cv.image_chw.data(), vals[i], 3 * 64);
        scene.train_views.push_back(std::move(cv));
    }
    // Held-out test view at +1 EV (should normalize to match train reference),
    // plus near-unit gain views checking highlight continuity on both sides of 1.0 at u8=250.
    {
        igs_metal::ColmapView tv{};
        tv.image_path = pt.string();
        tv.width = 8; tv.height = 8;
        tv.image_chw = ctx.make_buffer(3 * 64);
        std::memset(tv.image_chw.data(), s_dark, 3 * 64);
        scene.test_views.push_back(std::move(tv));
    }
    {
        igs_metal::ColmapView tv{};
        tv.image_path = pn_lo.string();
        tv.width = 8; tv.height = 8;
        tv.image_chw = ctx.make_buffer(3 * 64);
        std::memset(tv.image_chw.data(), 250, 3 * 64);
        scene.test_views.push_back(std::move(tv));
    }
    {
        igs_metal::ColmapView tv{};
        tv.image_path = pn_hi.string();
        tv.width = 8; tv.height = 8;
        tv.image_chw = ctx.make_buffer(3 * 64);
        std::memset(tv.image_chw.data(), 250, 3 * 64);
        scene.test_views.push_back(std::move(tv));
    }

    const auto ex = igs_metal::apply_exif_exposure_normalization(scene);
    if (!ex.applied || ex.views_with_ev != 6) {
        std::cerr << "  EXIF norm not applied: applied=" << ex.applied << " views=" << ex.views_with_ev << "\n";
        return false;
    }
    const int o0 = scene.train_views[0].image_chw.data_as<uint8_t>()[0];
    const int o1 = scene.train_views[1].image_chw.data_as<uint8_t>()[0];
    const int o2 = scene.train_views[2].image_chw.data_as<uint8_t>()[0];
    const int ot = scene.test_views[0].image_chw.data_as<uint8_t>()[0];
    const int olo = scene.test_views[1].image_chw.data_as<uint8_t>()[0];
    const int ohi = scene.test_views[2].image_chw.data_as<uint8_t>()[0];
    if (std::abs(o1 - o0) > 3 || std::abs(o2 - o0) > 3 || std::abs(ot - o0) > 3) {
        std::cerr << "  Normalized intensities diverged: " << o0 << ", " << o1 << ", " << o2 << ", test=" << ot << "\n";
        return false;
    }
    if (std::abs(olo - 250) > 1 || std::abs(ohi - 250) > 1) {
        std::cerr << "  Highlight discontinuity near unit gain: lo=" << olo
                  << " (gain=" << scene.test_views[1].exif_exposure_gain << ") hi=" << ohi
                  << " (gain=" << scene.test_views[2].exif_exposure_gain << ")\n";
        return false;
    }
    fs::remove_all(dir, ec);
    std::printf("  PASS: EXIF EV100 gains=(%.2f, %.2f, %.2f, test=%.2f) -> matched u8=(%d, %d, %d, %d), near-unit 250->(%d, %d)\n",
                scene.train_views[0].exif_exposure_gain,
                scene.train_views[1].exif_exposure_gain,
                scene.train_views[2].exif_exposure_gain,
                scene.test_views[0].exif_exposure_gain,
                o0, o1, o2, ot, olo, ohi);
    return true;
}

static bool test_turntable_mp4_export() {
    std::printf("[3/3] Testing native AVAssetWriter 360-deg turntable MP4 export...\n");
    const fs::path ply = fs::temp_directory_path() / "instantgs_wave23_scene.ply";
    const fs::path mp4 = fs::temp_directory_path() / "instantgs_wave23_orbit.mp4";
    std::error_code ec;
    fs::remove(mp4, ec);
    NSError* err = nil;
    IGSStudioEngine* eng = [[IGSStudioEngine alloc] initWithMetallibPath:@"build/instantgs_metal.metallib" error:&err];
    if (!eng || err) return false;
    // Load existing playroom sample if available, otherwise skip gracefully.
    NSString* ds = @"build/datasets/playroom";
    if (!fs::is_directory([ds UTF8String])) {
        std::printf("  SKIP: build/datasets/playroom absent\n");
        return true;
    }
    IGSTrainConfig* cfg = [[IGSTrainConfig alloc] init];
    cfg.sourcePath = ds;
    cfg.iterations = 10;
    cfg.resolution = 4;
    if (![eng startTrainingWithConfig:cfg error:&err]) return false;
    [eng stepTraining:10];
    IGSExportResult* r = [eng exportTurntableMP4ToPath:[NSString stringWithUTF8String:mp4.c_str()]
                                                 width:320 height:180 frames:12 fps:30 error:&err];
    if (!r || err || r.fileSizeBytes == 0) {
        std::cerr << "  MP4 export failed: " << (err ? err.localizedDescription.UTF8String : "empty") << "\n";
        return false;
    }
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mp4.c_str()]] options:nil];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block double dur = 0.0;
    [asset loadValuesAsynchronouslyForKeys:@[@"duration"] completionHandler:^{
        dur = CMTimeGetSeconds(asset.duration);
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    fs::remove(mp4, ec);
    fs::remove(ply, ec);
    if (std::abs(dur - 0.4) > 0.1) {
        std::cerr << "  Unexpected MP4 duration: " << dur << "\n";
        return false;
    }
    std::printf("  PASS: native MP4 exported (%llu B, dur=%.2fs, %s)\n",
                (unsigned long long)r.fileSizeBytes, dur, r.summary.UTF8String);
    return true;
}

int main() {
    @autoreleasepool {
        if (!test_visual_hull_culling()) return 1;
        if (!test_exif_exposure_compensation()) return 1;
        if (!test_turntable_mp4_export()) return 1;
        std::printf("\nAll Wave 23 tests PASSED!\n");
        return 0;
    }
}
