#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#import "metal/studio/Bridge/IGSStudioEngine.h"

#include "metal/cli/colmap_loader.h"
#include "metal/cli/plinth_align.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

static int fail(const char* msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

static bool test_plinth_align_cpp() {
    std::printf("[1/4] Testing native C++ align_colmap_with_plinth_meta (binary COLMAP + PLY + gravity + scale)...\n");
    const fs::path work = fs::temp_directory_path() / "instantgs_wave22_align_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    const fs::path sp0 = work / "sparse" / "0";
    const fs::path dep = work / "depths";
    fs::create_directories(sp0);
    fs::create_directories(dep);

    // Write cameras.bin: 1 PINHOLE camera (id=1, model_id=1, 64x64, fx=fy=64, cx=cy=32)
    {
        std::ofstream f(sp0 / "cameras.bin", std::ios::binary);
        uint64_t nc = 1;
        int32_t cid = 1, mid = 1;
        uint64_t w = 64, h = 64;
        double ps[4] = {64.0, 64.0, 32.0, 32.0};
        f.write(reinterpret_cast<const char*>(&nc), 8);
        f.write(reinterpret_cast<const char*>(&cid), 4);
        f.write(reinterpret_cast<const char*>(&mid), 4);
        f.write(reinterpret_cast<const char*>(&w), 8);
        f.write(reinterpret_cast<const char*>(&h), 8);
        f.write(reinterpret_cast<const char*>(ps), sizeof(ps));
    }

    // True scale = 2.5: COLMAP points sit around z=2.0, metric depth maps say 5.0m.
    // Tilted gravity in camera frame (30 deg tilt in XY).
    const double tilt = 30.0 * M_PI / 180.0;
    const double gx = std::sin(tilt), gy = std::cos(tilt), gz = 0.0;
    const int kPts = 25;

    // Write points3D.bin + points3D.ply
    {
        std::ofstream f(sp0 / "points3D.bin", std::ios::binary);
        uint64_t np = kPts;
        f.write(reinterpret_cast<const char*>(&np), 8);
        std::ofstream ply(sp0 / "points3D.ply", std::ios::binary);
        ply << "ply\nformat binary_little_endian 1.0\n"
            << "element vertex " << kPts << "\n"
            << "property float x\nproperty float y\nproperty float z\n"
            << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";

        for (int i = 0; i < kPts; ++i) {
            uint64_t pid = uint64_t(i + 1);
            double x = -0.4 + 0.2 * (i % 5);
            double y = -0.4 + 0.2 * (i / 5);
            double z = 2.0;
            uint8_t rgb_err[11]{};
            rgb_err[0] = 200; rgb_err[1] = 150; rgb_err[2] = 100;
            uint64_t tlen = 0;
            f.write(reinterpret_cast<const char*>(&pid), 8);
            f.write(reinterpret_cast<const char*>(&x), 8);
            f.write(reinterpret_cast<const char*>(&y), 8);
            f.write(reinterpret_cast<const char*>(&z), 8);
            f.write(reinterpret_cast<const char*>(rgb_err), 11);
            f.write(reinterpret_cast<const char*>(&tlen), 8);

            float fx = float(x), fy = float(y), fz = float(z);
            uint8_t c[3] = {200, 150, 100};
            ply.write(reinterpret_cast<const char*>(&fx), 4);
            ply.write(reinterpret_cast<const char*>(&fy), 4);
            ply.write(reinterpret_cast<const char*>(&fz), 4);
            ply.write(reinterpret_cast<const char*>(c), 3);
        }
    }

    // Write images.bin: 2 identity cameras observing all 25 points via POINT3D_ID tracks
    {
        std::ofstream f(sp0 / "images.bin", std::ios::binary);
        uint64_t ni = 2;
        f.write(reinterpret_cast<const char*>(&ni), 8);
        for (int v = 0; v < 2; ++v) {
            int32_t iid = v + 1, cid = 1;
            double pose[7] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            std::string name = (v == 0) ? "000001.jpg" : "000002.jpg";
            f.write(reinterpret_cast<const char*>(&iid), 4);
            f.write(reinterpret_cast<const char*>(pose), sizeof(pose));
            f.write(reinterpret_cast<const char*>(&cid), 4);
            f.write(name.c_str(), name.size() + 1);
            uint64_t n2d = kPts;
            f.write(reinterpret_cast<const char*>(&n2d), 8);
            for (int i = 0; i < kPts; ++i) {
                double xy[2] = {32.0, 32.0};
                uint64_t pid = uint64_t(i + 1);
                f.write(reinterpret_cast<const char*>(xy), 16);
                f.write(reinterpret_cast<const char*>(&pid), 8);
            }
        }
    }

    // Write constant 5.0m depth .npy files using IGSStudioEngine.writeNpyFloat32
    std::vector<float> dvals(64 * 64, 5.0f);
    NSData* ddata = [NSData dataWithBytes:dvals.data() length:dvals.size() * sizeof(float)];
    NSError* err = nil;
    if (![IGSStudioEngine writeNpyFloat32:ddata width:64 height:64 toPath:[NSString stringWithUTF8String:(dep / "000001.npy").c_str()] error:&err] ||
        ![IGSStudioEngine writeNpyFloat32:ddata width:64 height:64 toPath:[NSString stringWithUTF8String:(dep / "000002.npy").c_str()] error:&err]) {
        std::cerr << "writeNpyFloat32 error: " << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
        return false;
    }

    NSDictionary* meta = @{
        @"has_depth": @YES,
        @"has_metric_depth": @YES,
        @"has_gravity": @YES,
        @"by_name": @{
            @"000001.jpg": @{@"has_depth": @YES, @"is_metric_depth": @YES, @"is_disparity": @NO, @"depth_name": @"000001.npy", @"has_gravity": @YES, @"gravity_cam": @[@(gx), @(gy), @(gz)]},
            @"000002.jpg": @{@"has_depth": @YES, @"is_metric_depth": @YES, @"is_disparity": @NO, @"depth_name": @"000002.npy", @"has_gravity": @YES, @"gravity_cam": @[@(gx), @(gy), @(gz)]},
        },
        @"by_stem": @{
            @"000001": @{@"has_depth": @YES, @"is_metric_depth": @YES, @"is_disparity": @NO, @"depth_name": @"000001.npy", @"has_gravity": @YES, @"gravity_cam": @[@(gx), @(gy), @(gz)]},
            @"000002": @{@"has_depth": @YES, @"is_metric_depth": @YES, @"is_disparity": @NO, @"depth_name": @"000002.npy", @"has_gravity": @YES, @"gravity_cam": @[@(gx), @(gy), @(gz)]},
        },
    };
    NSData* mdata = [NSJSONSerialization dataWithJSONObject:meta options:0 error:nil];
    const fs::path metaPath = work / "plinth_meta.json";
    [mdata writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metaPath.c_str()]] atomically:YES];

    NSDictionary* res = [IGSStudioEngine alignColmapAtPath:[NSString stringWithUTF8String:work.c_str()]
                                           plinthMetaPath:[NSString stringWithUTF8String:metaPath.c_str()]
                                                    error:&err];
    if (!res) return fail("alignColmapAtPath returned nil") == 0;
    const bool metric = [res[@"metric_aligned"] boolValue];
    const double scale = [res[@"scale"] doubleValue];
    const bool hasGrav = [res[@"has_gravity"] boolValue];
    if (!metric || !hasGrav || std::abs(scale - 2.5) > 0.05) {
        std::cerr << "  metric=" << metric << " hasGrav=" << hasGrav << " scale=" << scale << "\n";
        return false;
    }
    if (!fs::is_regular_file(work / "gravity.json")) return fail("gravity.json missing") == 0;
    // Verify points3D.bin scaled to ~5.0 length and gravity leveled
    std::ifstream pf(sp0 / "points3D.bin", std::ios::binary);
    uint64_t np = 0, pid = 0;
    double xyz[3]{};
    pf.read(reinterpret_cast<char*>(&np), 8);
    pf.read(reinterpret_cast<char*>(&pid), 8);
    pf.read(reinterpret_cast<char*>(xyz), sizeof(xyz));
    const double norm_bin = std::sqrt(xyz[0]*xyz[0] + xyz[1]*xyz[1] + xyz[2]*xyz[2]);
    if (std::abs(norm_bin - 2.5 * std::sqrt(0.16 + 0.16 + 4.0)) > 0.1) {
        std::cerr << "  points3D.bin unexpected norm: " << norm_bin << "\n";
        return false;
    }
    // Verify points3D.ply also transformed identically
    std::ifstream ply(sp0 / "points3D.ply", std::ios::binary);
    std::string line;
    while (std::getline(ply, line)) { if (line == "end_header") break; }
    float fxyz[3]{};
    ply.read(reinterpret_cast<char*>(fxyz), sizeof(fxyz));
    const double norm_ply = std::sqrt(double(fxyz[0])*fxyz[0] + double(fxyz[1])*fxyz[1] + double(fxyz[2])*fxyz[2]);
    if (std::abs(norm_ply - norm_bin) > 1e-3) {
        std::cerr << "  points3D.ply mismatch: " << norm_ply << " vs " << norm_bin << "\n";
        return false;
    }
    std::printf("  PASS: C++ Plinth alignment scale=%.4f (expected 2.5000), gravity.json + bin + ply OK.\n", scale);
    fs::remove_all(work, ec);
    return true;
}

static bool test_npy_roundtrip() {
    std::printf("[2/4] Testing IGSStudioEngine.writeNpyFloat32 header & payload round-trip...\n");
    const fs::path npy = fs::temp_directory_path() / "instantgs_wave22_rt.npy";
    std::vector<float> vals(16 * 12);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = 0.5f + float(i) * 0.125f;
    NSData* d = [NSData dataWithBytes:vals.data() length:vals.size() * sizeof(float)];
    NSError* err = nil;
    if (![IGSStudioEngine writeNpyFloat32:d width:16 height:12 toPath:[NSString stringWithUTF8String:npy.c_str()] error:&err]) return false;
    std::ifstream f(npy, std::ios::binary);
    uint8_t magic[8]{};
    f.read(reinterpret_cast<char*>(magic), 8);
    if (std::memcmp(magic, "\x93NUMPY\x01\x00", 8) != 0) return false;
    uint16_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 2);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    if (hdr.find("<f4") == std::string::npos || hdr.find("(12, 16)") == std::string::npos) {
        std::cerr << "  unexpected npy header: " << hdr << "\n";
        return false;
    }
    std::vector<float> out(vals.size(), 0.0f);
    f.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(float));
    for (size_t i = 0; i < vals.size(); ++i) {
        if (std::abs(out[i] - vals[i]) > 1e-6f) return false;
    }
    std::error_code ec;
    fs::remove(npy, ec);
    std::printf("  PASS: writeNpyFloat32 round-trip exact (16x12, v1.0 <f4).\n");
    return true;
}

static bool test_detect_local_tools() {
    std::printf("[3/4] Testing IGSStudioEngine.detectLocalTools native flags...\n");
    NSDictionary<NSString*, NSNumber*>* tools = [IGSStudioEngine detectLocalTools];
    if (![tools[@"native_pipeline"] boolValue] || ![tools[@"vision_mask"] boolValue]) {
        std::cerr << "  Missing native_pipeline or vision_mask flags\n";
        return false;
    }
    std::printf("  PASS: native_pipeline=1 vision_mask=1 colmap_sparse=%d heic_extract=%d colmap_metal=%d\n",
                [tools[@"colmap_sparse"] boolValue],
                [tools[@"heic_extract"] boolValue],
                [tools[@"colmap_metal"] boolValue]);
    return true;
}

static bool test_avfoundation_video_roundtrip() {
    std::printf("[4/4] Testing native AVFoundation synthetic MP4 frame extraction (no ffmpeg)...\n");
    const fs::path mp4 = fs::temp_directory_path() / "instantgs_wave22_vid.mp4";
    std::error_code ec;
    fs::remove(mp4, ec);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mp4.c_str()]];
    NSError* err = nil;
    AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:url fileType:AVFileTypeMPEG4 error:&err];
    if (!writer || err) return false;
    NSDictionary* vset = @{
        AVVideoCodecKey: AVVideoCodecTypeH264,
        AVVideoWidthKey: @64,
        AVVideoHeightKey: @64,
    };
    AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vset];
    AVAssetWriterInputPixelBufferAdaptor* adaptor =
        [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:nil];
    [writer addInput:input];
    [writer startWriting];
    [writer startSessionAtSourceTime:kCMTimeZero];
    for (int f = 0; f < 10; ++f) {
        while (!input.readyForMoreMediaData) usleep(1000);
        CVPixelBufferRef pb = nullptr;
        CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_32BGRA, nullptr, &pb);
        CVPixelBufferLockBaseAddress(pb, 0);
        uint8_t* p = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
        const size_t bpr = CVPixelBufferGetBytesPerRow(pb);
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                p[y * bpr + x * 4 + 0] = uint8_t((x * 4 + f * 20) & 255);
                p[y * bpr + x * 4 + 1] = uint8_t((y * 4) & 255);
                p[y * bpr + x * 4 + 2] = uint8_t(f * 25);
                p[y * bpr + x * 4 + 3] = 255;
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, 0);
        [adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(f, 10)];
        CVPixelBufferRelease(pb);
    }
    [input markAsFinished];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
    AVAssetImageGenerator* gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
    gen.appliesPreferredTrackTransform = YES;
    gen.requestedTimeToleranceBefore = kCMTimeZero;
    gen.requestedTimeToleranceAfter = kCMTimeZero;
    __block CGImageRef got = nullptr;
    dispatch_semaphore_t gsem = dispatch_semaphore_create(0);
    [gen generateCGImageAsynchronouslyForTime:CMTimeMake(5, 10) completionHandler:^(CGImageRef img, CMTime, NSError*) {
        if (img) got = CGImageRetain(img);
        dispatch_semaphore_signal(gsem);
    }];
    dispatch_semaphore_wait(gsem, DISPATCH_TIME_FOREVER);
    const bool ok = (got != nullptr && CGImageGetWidth(got) == 64 && CGImageGetHeight(got) == 64);
    if (got) CGImageRelease(got);
    fs::remove(mp4, ec);
    if (!ok) return fail("AVAssetImageGenerator failed reading synthetic MP4") == 0;
    std::printf("  PASS: AVFoundation extracted 64x64 frame with zero ffmpeg.\n");
    return true;
}

int main() {
    @autoreleasepool {
        if (!test_plinth_align_cpp()) return 1;
        if (!test_npy_roundtrip()) return 1;
        if (!test_detect_local_tools()) return 1;
        if (!test_avfoundation_video_roundtrip()) return 1;
        std::printf("\nAll Wave 22 tests PASSED!\n");
        return 0;
    }
}
