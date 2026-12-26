#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <Vision/Vision.h>

#import "metal/studio/Bridge/IGSStudioEngine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

static bool write_test_jpeg(const fs::path& path, int W, int H, int variant) {
    std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            uint8_t r = 0, g = 0, b = 0;
            if (variant == 0 || variant == 1) {
                // High-contrast vertical stripes + warm circle (variant 1 shifted slightly)
                const int sx = x + (variant == 1 ? 6 : 0);
                const bool stripe = ((sx / 12) % 2) == 0;
                const int dx = sx - W / 2, dy = y - H / 2;
                const bool circle = (dx * dx + dy * dy) < (W / 5) * (W / 5);
                r = circle ? 240 : (stripe ? 210 : 30);
                g = circle ? 180 : (stripe ? 40 : 25);
                b = circle ? 40  : (stripe ? 35 : 40);
            } else {
                // Checkerboard cool blue/cyan pattern (visually distinct)
                const bool chk = (((x / 16) + (y / 16)) % 2) == 0;
                r = chk ? 20 : 10;
                g = chk ? 190 : 50;
                b = chk ? 245 : 140;
            }
            const size_t idx = (size_t(y) * W + x) * 4u;
            rgba[idx + 0] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255;
        }
    }
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGImageRef cg = CGImageCreate(W, H, 8, 32, W * 4, cs,
                                  static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big),
                                  prov, nullptr, false, kCGRenderingIntentDefault);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
    CGImageDestinationAddImage(dst, cg, (__bridge CFDictionaryRef)@{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality: @0.95});
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst); CGImageRelease(cg); CGColorSpaceRelease(cs); CGDataProviderRelease(prov);
    return ok;
}

static bool test_colmap_diagnostics() {
    std::printf("[1/4] Testing per-photo COLMAP diagnostics (used / few_points / exposure / no_detail / no_overlap)...\n");
    const fs::path root = fs::temp_directory_path() / "plinth_wave24_diag";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "sparse" / "0");
    fs::create_directories(root / "images");

    // 7 input images: img0..img2 normal used, img3 few_points (<40), img4 exposure (>2x gain),
    // img5 unregistered no_detail, img6 unregistered no_overlap.
    for (int i = 0; i < 7; ++i) {
        write_test_jpeg(root / "images" / ("img" + std::to_string(i) + ".jpg"), 64, 48, i % 3);
    }

    // Write cameras.txt
    {
        std::ofstream f(root / "sparse" / "0" / "cameras.txt");
        f << "1 PINHOLE 64 48 60 60 32 24\n";
    }
    // Write images.txt with 5 registered images (0..4)
    {
        std::ofstream f(root / "sparse" / "0" / "images.txt");
        const int supCounts[5] = {120, 95, 80, 15, 90};
        for (int i = 0; i < 5; ++i) {
            f << (i + 1) << " 1 0 0 0 " << (i * 0.5 - 1.0) << " 0 3 1 img" << i << ".jpg\n";
            for (int k = 0; k < supCounts[i]; ++k) {
                f << (10.0 + k * 0.1) << " 20.0 " << (k + 1) << " ";
            }
            f << "\n";
        }
    }
    // Write points3D.txt (40 sparse points around origin)
    {
        std::ofstream f(root / "sparse" / "0" / "points3D.txt");
        for (int i = 1; i <= 40; ++i) {
            const double x = -0.8 + 0.04 * i;
            const double y = ((i % 2) ? 0.25 : -0.25);
            f << i << " " << x << " " << y << " 0.0 220 180 90 0.3 1 0\n";
        }
    }
    // Write plinth_meta.json giving img4 a +1.5 EV shift (gain ~= 2.83x -> doubtful exposure)
    {
        NSDictionary* pm = @{
            @"by_name": @{
                @"img0.jpg": @{@"has_exposure": @YES, @"ev100": @8.0},
                @"img1.jpg": @{@"has_exposure": @YES, @"ev100": @8.0},
                @"img2.jpg": @{@"has_exposure": @YES, @"ev100": @8.0},
                @"img3.jpg": @{@"has_exposure": @YES, @"ev100": @8.0},
                @"img4.jpg": @{@"has_exposure": @YES, @"ev100": @9.5},
            }
        };
        NSData* data = [NSJSONSerialization dataWithJSONObject:pm options:0 error:nil];
        [data writeToFile:[NSString stringWithUTF8String:(root / "plinth_meta.json").c_str()] atomically:YES];
    }

    NSDictionary* sharp = @{@"img5.jpg": @4.0, @"img6.jpg": @120.0};
    NSDictionary* minDist = @{@"img5.jpg": @0.4, @"img6.jpg": @1.25};
    NSArray<IGSPhotoDiagnostic*>* diags = [IGSStudioEngine
        inspectColmapDiagnosticsAtPath:[NSString stringWithUTF8String:root.c_str()]
                       inputImagePaths:nil
                       sharpnessByName:sharp
                  minFeatureDistByName:minDist];

    if (diags.count != 7) {
        std::cerr << "  Expected 7 diagnostics, got " << diags.count << "\n";
        return false;
    }
    int used = 0, few = 0, exp = 0, nd = 0, no = 0;
    for (IGSPhotoDiagnostic* d in diags) {
        if (d.status == 1) ++used;
        else if (d.status == 2 && [d.reason isEqualToString:@"few_points"]) ++few;
        else if (d.status == 2 && [d.reason isEqualToString:@"exposure"]) ++exp;
        else if (d.status == 3 && [d.reason isEqualToString:@"no_detail"]) ++nd;
        else if (d.status == 3 && [d.reason isEqualToString:@"no_overlap"]) ++no;
    }
    if (used != 3 || few != 1 || exp != 1 || nd != 1 || no != 1) {
        std::cerr << "  Diagnostic bucket mismatch: used=" << used << " few=" << few
                  << " exp=" << exp << " no_detail=" << nd << " no_overlap=" << no << "\n";
        return false;
    }
    std::printf("  PASS: diagnostics classified (used=%d, few_points=%d, exposure=%d, no_detail=%d, no_overlap=%d)\n",
                used, few, exp, nd, no);
    return true;
}

static bool test_sparse_preview_overlays_and_pick() {
    std::printf("[2/4] Testing sparse COLMAP preview, 3D frustum overlay render & camera picking...\n");
    const fs::path root = fs::temp_directory_path() / "plinth_wave24_diag";
    NSError* err = nil;
    IGSStudioEngine* eng = [[IGSStudioEngine alloc] initWithMetallibPath:@"build/instantgs_metal.metallib" error:&err];
    if (!eng || err) {
        std::cerr << "  Engine init failed: " << (err ? err.localizedDescription.UTF8String : "nil") << "\n";
        return false;
    }
    if (![eng loadSparsePreviewAtColmapDir:[NSString stringWithUTF8String:root.c_str()] error:&err]) {
        std::cerr << "  loadSparsePreview failed: " << (err ? err.localizedDescription.UTF8String : "nil") << "\n";
        return false;
    }
    if (!eng.isSparsePreviewOnly || eng.currentSnapshot.cameraCount != 5) {
        std::cerr << "  Unexpected preview state: sparse=" << eng.isSparsePreviewOnly
                  << " cams=" << eng.currentSnapshot.cameraCount << "\n";
        return false;
    }

    const uint32_t W = 320, H = 180;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [eng.device newTextureWithDescriptor:td];
    id<MTLCommandBuffer> cb = [eng.commandQueue commandBuffer];
    const BOOL drew = [eng renderOverlaysToCommandBuffer:cb texture:tex width:W height:H
                                         clearBackground:YES showCameras:YES showSparsePoints:YES selectedCamera:2];
    [cb commit];
    [cb waitUntilCompleted];
    if (!drew) {
        std::cerr << "  renderOverlaysToCommandBuffer returned NO\n";
        return false;
    }
    std::vector<uint8_t> bgra(size_t(W) * H * 4u, 0);
    [tex getBytes:bgra.data() bytesPerRow:W * 4u fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int brightPx = 0, cyanPx = 0;
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        const uint8_t b = bgra[4*i + 0], g = bgra[4*i + 1], r = bgra[4*i + 2];
        if (r > 60 || g > 60 || b > 60) ++brightPx;
        if (b > 200 && g > 150 && r < 100) ++cyanPx;
    }
    if (brightPx == 0 || cyanPx == 0) {
        std::cerr << "  Overlay pixels missing: bright=" << brightPx << " cyan_selected=" << cyanPx << "\n";
        return false;
    }

    // Far miss should return -1; sweep a coarse grid to verify camera frustums are pickable.
    const NSInteger miss = [eng pickCameraAtScreenX:1.0f y:1.0f width:W height:H radiusPx:2.0f];
    if (miss != -1) {
        std::cerr << "  Expected miss (-1) at corner, got " << miss << "\n";
        return false;
    }
    bool foundAny = false;
    for (uint32_t y = 0; y < H && !foundAny; y += 6) {
        for (uint32_t x = 0; x < W && !foundAny; x += 6) {
            if ([eng pickCameraAtScreenX:float(x) y:float(y) width:W height:H radiusPx:16.0f] >= 0) {
                foundAny = true;
            }
        }
    }
    if (!foundAny) {
        std::cerr << "  Expected at least one pickable camera in viewport\n";
        return false;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("  PASS: sparse preview rendered (bright=%d px, cyan_selected=%d px), camera pick HIT & MISS OK\n",
                brightPx, cyanPx);
    return true;
}

static bool test_motion_spaced_video_scan() {
    std::printf("[3/4] Testing motion-spaced video Y-plane scan (pan -> pause -> pan)...\n");
    const fs::path mp4 = fs::temp_directory_path() / "plinth_wave24_motion.mp4";
    std::error_code ec;
    fs::remove(mp4, ec);
    const int W = 128, H = 72, FPS = 15, TOTAL = 30;
    NSError* err = nil;
    AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mp4.c_str()]]
                                                      fileType:AVFileTypeMPEG4 error:&err];
    NSDictionary* vset = @{
        AVVideoCodecKey: AVVideoCodecTypeH264,
        AVVideoWidthKey: @(W),
        AVVideoHeightKey: @(H),
    };
    AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vset];
    NSDictionary* pbAttrs = @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                              (id)kCVPixelBufferWidthKey: @(W),
                              (id)kCVPixelBufferHeightKey: @(H)};
    AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:pbAttrs];
    [writer addInput:input];
    [writer startWriting];
    [writer startSessionAtSourceTime:kCMTimeZero];

    int shiftX = 0;
    for (int f = 0; f < TOTAL; ++f) {
        // Pan right for frames 0..9, pause 10..19, pan right for 20..29.
        if (f > 0 && (f < 10 || f >= 20)) shiftX += 4;
        while (!input.isReadyForMoreMediaData) usleep(1000);
        CVPixelBufferRef pb = nullptr;
        CVPixelBufferCreate(kCFAllocatorDefault, W, H, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)pbAttrs, &pb);
        CVPixelBufferLockBaseAddress(pb, 0);
        uint8_t* dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
        const size_t bpr = CVPixelBufferGetBytesPerRow(pb);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int px = (x + shiftX) % W;
                const bool bar = ((px / 16) % 2) == 0 && (y > 10 && y < H - 10);
                const bool dot = ((px - 32)*(px - 32) + (y - 36)*(y - 36)) < 144;
                uint8_t v = dot ? 245 : (bar ? 210 : 25);
                dst[y * bpr + x * 4 + 0] = v;
                dst[y * bpr + x * 4 + 1] = v;
                dst[y * bpr + x * 4 + 2] = v;
                dst[y * bpr + x * 4 + 3] = 255;
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, 0);
        [adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(f, FPS)];
        CVPixelBufferRelease(pb);
    }
    [input markAsFinished];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    // Read back Y planes and verify pause segment exhibits near-zero SAD vs active panning frames.
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mp4.c_str()]] options:nil];
    __block AVAssetTrack* track = nil;
    dispatch_semaphore_t tsem = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError*) {
        track = tracks.firstObject;
        dispatch_semaphore_signal(tsem);
    }];
    dispatch_semaphore_wait(tsem, DISPATCH_TIME_FOREVER);
    AVAssetReader* reader = [AVAssetReader assetReaderWithAsset:asset error:&err];
    AVAssetReaderTrackOutput* out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:@{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
    }];
    [reader addOutput:out];
    [reader startReading];
    std::vector<std::vector<uint8_t>> yFrames;
    while (CMSampleBufferRef sb = [out copyNextSampleBuffer]) {
        CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sb);
        CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        const uint8_t* p = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
        const size_t w = CVPixelBufferGetWidthOfPlane(pb, 0);
        const size_t h = CVPixelBufferGetHeightOfPlane(pb, 0);
        const size_t s = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
        std::vector<uint8_t> buf(w * h);
        for (size_t y = 0; y < h; ++y) std::memcpy(buf.data() + y * w, p + y * s, w);
        yFrames.push_back(std::move(buf));
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        CFRelease(sb);
    }
    fs::remove(mp4, ec);
    if (yFrames.size() < 25) {
        std::cerr << "  Too few video frames decoded: " << yFrames.size() << "\n";
        return false;
    }
    auto meanDiff = [&](size_t a, size_t b) {
        double sum = 0.0;
        for (size_t i = 0; i < yFrames[a].size(); ++i) sum += std::abs(int(yFrames[a][i]) - int(yFrames[b][i]));
        return sum / double(yFrames[a].size());
    };
    const double panDiff = meanDiff(2, 3);
    const double pauseDiff = meanDiff(13, 14);
    if (!(panDiff > 10.0 && pauseDiff < 2.0)) {
        std::cerr << "  Unexpected motion diffs: pan=" << panDiff << " pause=" << pauseDiff << "\n";
        return false;
    }
    std::printf("  PASS: motion video scan OK (%zu frames, pan_diff=%.2f, pause_diff=%.2f)\n",
                yFrames.size(), panDiff, pauseDiff);
    return true;
}

static bool test_vision_featureprint_pairs() {
    std::printf("[4/4] Testing Apple Vision VNFeaturePrintObservation pair similarity...\n");
    const fs::path dir = fs::temp_directory_path() / "plinth_wave24_vision";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path pA = dir / "a.jpg", pB = dir / "b.jpg", pC = dir / "c.jpg";
    if (!write_test_jpeg(pA, 256, 256, 0) ||
        !write_test_jpeg(pB, 256, 256, 1) ||
        !write_test_jpeg(pC, 256, 256, 2)) return false;

    auto embed = [](const fs::path& p) -> VNFeaturePrintObservation* {
        NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)u, nullptr);
        if (!src) return nil;
        CGImageRef cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!cg) return nil;
        VNGenerateImageFeaturePrintRequest* req = [[VNGenerateImageFeaturePrintRequest alloc] init];
        VNImageRequestHandler* h = [[VNImageRequestHandler alloc] initWithCGImage:cg options:@{}];
        NSError* err = nil;
        [h performRequests:@[req] error:&err];
        CGImageRelease(cg);
        return (VNFeaturePrintObservation*)req.results.firstObject;
    };

    VNFeaturePrintObservation* oA = embed(pA);
    VNFeaturePrintObservation* oB = embed(pB);
    VNFeaturePrintObservation* oC = embed(pC);
    fs::remove_all(dir, ec);
    if (!oA || !oB || !oC) {
        std::cerr << "  Vision feature print failed to compute\n";
        return false;
    }
    float dAB = 0.0f, dAC = 0.0f;
    NSError* err = nil;
    [oA computeDistance:&dAB toFeaturePrintObservation:oB error:&err];
    [oA computeDistance:&dAC toFeaturePrintObservation:oC error:&err];
    if (!(dAB < dAC)) {
        std::cerr << "  Expected similar pair distance < dissimilar: dAB=" << dAB << " dAC=" << dAC << "\n";
        return false;
    }
    std::printf("  PASS: Vision FeaturePrint pair distances: similar=%.4f < dissimilar=%.4f\n", dAB, dAC);
    return true;
}

int main() {
    @autoreleasepool {
        if (!test_colmap_diagnostics()) return 1;
        if (!test_sparse_preview_overlays_and_pick()) return 1;
        if (!test_motion_spaced_video_scan()) return 1;
        if (!test_vision_featureprint_pairs()) return 1;
        std::printf("\nAll Wave 24 tests PASSED!\n");
        return 0;
    }
}
