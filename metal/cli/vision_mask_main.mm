// Native macOS Apple Vision foreground masking CLI helper.
// Usage: instantgs-vision-mask --input-list <paths.txt> --out-dir <dir>
//
// Outputs `<out-dir>/<index:06d>.f32` per input line:
//   uint32_t width
//   uint32_t height
//   float32[width * height] in [0, 1] (1 = foreground)

#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr, "Usage: %s --input-list <paths.txt> --out-dir <dir>\n", argv0);
}

struct LoadedImage {
    CGImageRef image = nullptr;
    uint32_t exifOrientation = 1;
};

LoadedImage load_oriented_cgimage(NSString* path) {
    LoadedImage res;
    NSURL* url = [NSURL fileURLWithPath:path];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return res;

    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
        CFNumberRef orientNum = static_cast<CFNumberRef>(CFDictionaryGetValue(props, kCGImagePropertyOrientation));
        if (orientNum) {
            int o = 1;
            if (CFNumberGetValue(orientNum, kCFNumberIntType, &o) && o >= 1 && o <= 8) {
                res.exifOrientation = static_cast<uint32_t>(o);
            }
        }
        CFRelease(props);
    }

    NSDictionary* opts = @{
        (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
        (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform: @YES,
        (__bridge NSString*)kCGImageSourceShouldCacheImmediately: @YES,
        (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize: @(8192),
    };
    CGImageRef cg = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    if (!cg) {
        cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        res.exifOrientation = 1;  // Raw fallback was not orientation-transformed.
    }
    CFRelease(src);
    res.image = cg;
    return res;
}

// Inverse-transforms an upright EXIF-oriented matte back into raw raster coordinates
// so it matches consumers that decode without applying EXIF orientation (e.g. Image.open, colmap_loader.mm).
void inverse_exif_orient_matte(
    const std::vector<float>& upright, uint32_t upW, uint32_t upH,
    uint32_t exifOrientation,
    std::vector<float>& rawOut, uint32_t& rawW, uint32_t& rawH
) {
    if (exifOrientation <= 1 || exifOrientation > 8) {
        rawW = upW;
        rawH = upH;
        rawOut = upright;
        return;
    }
    const bool swapped = (exifOrientation >= 5 && exifOrientation <= 8);
    rawW = swapped ? upH : upW;
    rawH = swapped ? upW : upH;
    rawOut.assign(static_cast<size_t>(rawW) * static_cast<size_t>(rawH), 0.0f);
    for (uint32_t ry = 0; ry < rawH; ++ry) {
        for (uint32_t rx = 0; rx < rawW; ++rx) {
            uint32_t ux = 0, uy = 0;
            switch (exifOrientation) {
                case 2: ux = upW - 1 - rx; uy = ry; break;
                case 3: ux = upW - 1 - rx; uy = upH - 1 - ry; break;
                case 4: ux = rx;           uy = upH - 1 - ry; break;
                case 5: ux = ry;           uy = rx; break;
                case 6: ux = upW - 1 - ry; uy = rx; break;
                case 7: ux = upW - 1 - ry; uy = upH - 1 - rx; break;
                case 8: ux = ry;           uy = upH - 1 - rx; break;
                default: ux = rx;          uy = ry; break;
            }
            rawOut[static_cast<size_t>(ry) * rawW + rx] = upright[static_cast<size_t>(uy) * upW + ux];
        }
    }
}

bool write_f32_matte(const std::string& out_path, uint32_t width, uint32_t height, const std::vector<float>& data) {
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[vision_mask] Failed to open output file: %s\n", out_path.c_str());
        return false;
    }
    out.write(reinterpret_cast<const char*>(&width), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&height), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return out.good();
}

}  // namespace

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        std::string list_path;
        std::string out_dir;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--input-list" && i + 1 < argc) {
                list_path = argv[++i];
            } else if (arg == "--out-dir" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::fprintf(stderr, "[vision_mask] Unknown or incomplete option: %s\n", arg.c_str());
                print_usage(argv[0]);
                return 2;
            }
        }

        if (list_path.empty() || out_dir.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* outDirNS = [NSString stringWithUTF8String:out_dir.c_str()];
        NSError* mkdirErr = nil;
        if (![fm createDirectoryAtPath:outDirNS withIntermediateDirectories:YES attributes:nil error:&mkdirErr]) {
            std::fprintf(stderr, "[vision_mask] Failed to create out dir %s: %s\n",
                         out_dir.c_str(),
                         mkdirErr.localizedDescription.UTF8String);
            return 1;
        }

        std::ifstream in(list_path);
        if (!in) {
            std::fprintf(stderr, "[vision_mask] Failed to read input list: %s\n", list_path.c_str());
            return 1;
        }

        std::vector<std::string> paths;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) paths.push_back(line);
        }

        if (paths.empty()) {
            return 0;
        }

        if (@available(macOS 14.0, *)) {
            for (size_t i = 0; i < paths.size(); ++i) {
                @autoreleasepool {
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "%06zu.f32", i);
                    std::string dst = out_dir + "/" + fname;

                    NSString* imgPath = [NSString stringWithUTF8String:paths[i].c_str()];
                    LoadedImage loaded = load_oriented_cgimage(imgPath);
                    CGImageRef cg = loaded.image;
                    if (!cg) {
                        std::fprintf(stderr, "[vision_mask] Failed to decode image: %s\n", paths[i].c_str());
                        return 1;
                    }

                    VNGenerateForegroundInstanceMaskRequest* req = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
                    VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:cg
                                                                                        orientation:kCGImagePropertyOrientationUp
                                                                                            options:@{}];
                    NSError* reqErr = nil;
                    BOOL ok = [handler performRequests:@[req] error:&reqErr];
                    if (!ok) {
                        CGImageRelease(cg);
                        std::fprintf(stderr, "[vision_mask] Vision request failed for %s: %s\n",
                                     paths[i].c_str(),
                                     reqErr ? reqErr.localizedDescription.UTF8String : "unknown error");
                        return 1;
                    }

                    VNInstanceMaskObservation* obs = req.results.firstObject;
                    if (!obs || obs.allInstances.count == 0) {
                        std::fprintf(stderr, "[vision_mask] WARNING: no foreground instances detected in %s; writing all-foreground fallback\n",
                                     paths[i].c_str());
                        CGImageRelease(cg);
                        std::vector<float> fallback(4, 1.0f);
                        if (!write_f32_matte(dst, 2, 2, fallback)) return 1;
                        continue;
                    }

                    NSError* maskErr = nil;
                    CVPixelBufferRef pb = [obs generateScaledMaskForImageForInstances:obs.allInstances
                                                                   fromRequestHandler:handler
                                                                                error:&maskErr];
                    CGImageRelease(cg);
                    if (!pb) {
                        std::fprintf(stderr, "[vision_mask] Failed to generate scaled mask for %s: %s\n",
                                     paths[i].c_str(),
                                     maskErr ? maskErr.localizedDescription.UTF8String : "unknown error");
                        return 1;
                    }

                    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
                    const uint32_t w = static_cast<uint32_t>(CVPixelBufferGetWidth(pb));
                    const uint32_t h = static_cast<uint32_t>(CVPixelBufferGetHeight(pb));
                    const size_t bpr = CVPixelBufferGetBytesPerRow(pb);
                    const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pb));
                    const OSType fmt = CVPixelBufferGetPixelFormatType(pb);

                    std::vector<float> data(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);
                    if (fmt == kCVPixelFormatType_OneComponent32Float) {
                        for (uint32_t y = 0; y < h; ++y) {
                            const float* row = reinterpret_cast<const float*>(base + y * bpr);
                            for (uint32_t x = 0; x < w; ++x) {
                                const float v = row[x];
                                data[static_cast<size_t>(y) * w + x] = std::isfinite(v) ? std::max(0.0f, std::min(1.0f, v)) : 0.0f;
                            }
                        }
                    } else {
                        for (uint32_t y = 0; y < h; ++y) {
                            const uint8_t* row = base + y * bpr;
                            for (uint32_t x = 0; x < w; ++x) {
                                data[static_cast<size_t>(y) * w + x] = static_cast<float>(row[x]) / 255.0f;
                            }
                        }
                    }

                    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
                    CVPixelBufferRelease(pb);

                    std::vector<float> rawData;
                    uint32_t rawW = w, rawH = h;
                    inverse_exif_orient_matte(data, w, h, loaded.exifOrientation, rawData, rawW, rawH);

                    if (!write_f32_matte(dst, rawW, rawH, rawData)) return 1;
                }
            }
            return 0;
        } else {
            std::fprintf(stderr, "[vision_mask] VNGenerateForegroundInstanceMaskRequest requires macOS 14.0 or newer.\n");
            return 1;
        }
    }
}
