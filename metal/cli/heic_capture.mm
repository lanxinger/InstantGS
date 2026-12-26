#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <simd/simd.h>

#include "metal/cli/heic_capture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace igs_metal {
namespace {

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with_ci(const std::string& s, const std::string& prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

std::string ns_obj_to_string(id obj) {
    if (!obj) return "";
    if ([obj isKindOfClass:[NSString class]]) {
        return std::string([(NSString*)obj UTF8String] ?: "");
    }
    if ([obj isKindOfClass:[NSData class]]) {
        NSData* d = (NSData*)obj;
        if (d.length == 0) return "";
        NSString* s = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding];
        if (!s) s = [[NSString alloc] initWithData:d encoding:NSASCIIStringEncoding];
        if (s) return std::string([s UTF8String] ?: "");
        return std::string(reinterpret_cast<const char*>(d.bytes), d.length);
    }
    return "";
}

std::string find_sidecar_file(const fs::path& img_path, const std::vector<std::string>& suffixes) {
    const fs::path dir = img_path.parent_path();
    const std::string stem = img_path.stem().string();
    for (const auto& suf : suffixes) {
        fs::path cand = dir / (stem + suf);
        if (fs::is_regular_file(cand)) return cand.string();
    }
    return "";
}

uint16_t bswap16(uint16_t v) { return static_cast<uint16_t>((v >> 8) | (v << 8)); }
uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
}

float sanitize_depth(float v) {
    return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
}

void transform_raster_exif_f32(
    const std::vector<float>& src,
    uint32_t sw,
    uint32_t sh,
    int orient,
    uint32_t& out_w,
    uint32_t& out_h,
    std::vector<float>& out) {
    if (orient <= 1 || orient > 8) {
        out_w = sw;
        out_h = sh;
        out = src;
        return;
    }
    const bool swap_wh = (orient >= 5 && orient <= 8);
    out_w = swap_wh ? sh : sw;
    out_h = swap_wh ? sw : sh;
    out.assign(size_t(out_w) * out_h, 0.0f);
    for (uint32_t sy = 0; sy < sh; ++sy) {
        for (uint32_t sx = 0; sx < sw; ++sx) {
            uint32_t dx = sx, dy = sy;
            switch (orient) {
                case 2: dx = sw - 1u - sx; dy = sy; break;
                case 3: dx = sw - 1u - sx; dy = sh - 1u - sy; break;
                case 4: dx = sx;           dy = sh - 1u - sy; break;
                case 5: dx = sy;           dy = sx; break;
                case 6: dx = sh - 1u - sy; dy = sx; break;
                case 7: dx = sh - 1u - sy; dy = sw - 1u - sx; break;
                case 8: dx = sy;           dy = sw - 1u - sx; break;
                default: break;
            }
            out[size_t(dy) * out_w + dx] = src[size_t(sy) * sw + sx];
        }
    }
}

bool decode_sidecar_depth_tiff(
    const std::string& path,
    uint32_t& out_w,
    uint32_t& out_h,
    std::vector<float>& out_f32) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) return false;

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
        if (!data || pix_bytes == 0u || W == 0u || H == 0u) {
            if (data) CFRelease(data);
            return false;
        }
        const uint8_t* ptr = CFDataGetBytePtr(data);
        const size_t data_len = static_cast<size_t>(CFDataGetLength(data));

        out_w = static_cast<uint32_t>(W);
        out_h = static_cast<uint32_t>(H);
        out_f32.assign(W * H, 0.0f);

        for (size_t y = 0; y < H; ++y) {
            const size_t row_off = y * bpr;
            if (row_off + W * pix_bytes > data_len) {
                CFRelease(data);
                return false;
            }
            for (size_t x = 0; x < W; ++x) {
                const uint8_t* p = ptr + row_off + x * pix_bytes;
                float val = 0.0f;
                if (bpc == 32 && is_float) {
                    uint32_t b = 0;
                    std::memcpy(&b, p, 4);
                    if (be32) b = bswap32(b);
                    std::memcpy(&val, &b, 4);
                } else if (bpc == 16 && !is_float) {
                    uint16_t b = 0;
                    std::memcpy(&b, p, 2);
                    if (be16) b = bswap16(b);
                    val = float(b) / 1000.0f;  // Plinth 16-bit depth TIFF in mm -> meters
                } else if (bpc == 8 && !is_float) {
                    val = float(p[0]) / 255.0f;
                } else {
                    CFRelease(data);
                    return false;
                }
                out_f32[y * W + x] = sanitize_depth(val);
            }
        }
        CFRelease(data);
        return true;
    }
}

bool read_gravity_from_properties(NSDictionary* props, std::array<double, 3>& out_g_dev) {
    if (!props) return false;
    NSDictionary* exif = props[(__bridge NSString*)kCGImagePropertyExifDictionary];
    NSDictionary* tiff = props[(__bridge NSString*)kCGImagePropertyTIFFDictionary];
    if ([exif isKindOfClass:[NSDictionary class]]) {
        std::string mn = ns_obj_to_string(exif[(__bridge NSString*)kCGImagePropertyExifMakerNote]);
        if (!mn.empty() && parse_plinth_gravity_string(mn, out_g_dev)) return true;
        std::string uc = ns_obj_to_string(exif[(__bridge NSString*)kCGImagePropertyExifUserComment]);
        if (!uc.empty() && parse_plinth_gravity_string(uc, out_g_dev)) return true;
    }
    if ([tiff isKindOfClass:[NSDictionary class]]) {
        std::string desc = ns_obj_to_string(tiff[(__bridge NSString*)kCGImagePropertyTIFFImageDescription]);
        if (!desc.empty() && parse_plinth_gravity_string(desc, out_g_dev)) return true;
    }
    return false;
}

double read_focal_px_from_calibration(AVDepthData* dd, uint32_t raw_w, uint32_t raw_h) {
    if (!dd) return 0.0;
    AVCameraCalibrationData* cal = dd.cameraCalibrationData;
    if (!cal) return 0.0;
    const matrix_float3x3 K = cal.intrinsicMatrix;
    const CGSize ref = cal.intrinsicMatrixReferenceDimensions;
    const double fx_ref = double(K.columns[0][0]);
    const double fy_ref = double(K.columns[1][1]);
    if (!(fx_ref > 0.0) || !(ref.width > 0.0) || !(ref.height > 0.0)) return 0.0;
    if (raw_w > 0u) {
        const double sx = double(raw_w) / double(ref.width);
        const double fx = fx_ref * sx;
        if (std::isfinite(fx) && fx > 1.0) return fx;
    }
    return (std::isfinite(fy_ref) && fy_ref > 1.0) ? fy_ref : fx_ref;
}

void read_exposure_from_exif(NSDictionary* props, HeicCaptureMeta& meta) {
    if (!props) return;
    NSDictionary* exif = props[(__bridge NSString*)kCGImagePropertyExifDictionary];
    if (![exif isKindOfClass:[NSDictionary class]]) return;
    NSNumber* tNum = exif[(__bridge NSString*)kCGImagePropertyExifExposureTime];
    NSNumber* fNum = exif[(__bridge NSString*)kCGImagePropertyExifFNumber];
    id isoObj = exif[(__bridge NSString*)kCGImagePropertyExifISOSpeedRatings];
    if (!isoObj) {
        isoObj = exif[(__bridge NSString*)kCGImagePropertyExifISOSpeed];
    }
    double iso = 0.0;
    if ([isoObj isKindOfClass:[NSNumber class]]) {
        iso = [isoObj doubleValue];
    } else if ([isoObj isKindOfClass:[NSArray class]] && [(NSArray*)isoObj count] > 0) {
        id first = [(NSArray*)isoObj firstObject];
        if ([first isKindOfClass:[NSNumber class]]) iso = [first doubleValue];
    }
    if ([tNum isKindOfClass:[NSNumber class]] && [fNum isKindOfClass:[NSNumber class]] && iso > 0.0) {
        const double t = [tNum doubleValue];
        const double n = [fNum doubleValue];
        if (std::isfinite(t) && t > 1e-7 && std::isfinite(n) && n > 0.1 && std::isfinite(iso)) {
            meta.has_exposure = true;
            meta.exposure_time = t;
            meta.f_number = n;
            meta.iso = iso;
            meta.ev100 = std::log2((n * n) / t) - std::log2(iso / 100.0);
        }
    }
}

double read_focal_px_from_exif(NSDictionary* props, uint32_t raw_w, uint32_t raw_h) {
    if (!props || raw_w == 0u || raw_h == 0u) return 0.0;
    NSDictionary* exif = props[(__bridge NSString*)kCGImagePropertyExifDictionary];
    if (![exif isKindOfClass:[NSDictionary class]]) return 0.0;
    NSNumber* f35 = exif[(__bridge NSString*)kCGImagePropertyExifFocalLenIn35mmFilm];
    if ([f35 isKindOfClass:[NSNumber class]]) {
        const double val = [f35 doubleValue];
        if (std::isfinite(val) && val > 1.0) {
            // 35mm full-frame equivalent sensor width is 36 mm along the long edge.
            const double long_px = double(std::max(raw_w, raw_h));
            return val * long_px / 36.0;
        }
    }
    return 0.0;
}

std::string normalize_lens_token(std::string s) {
    s = trim(to_lower(std::move(s)));
    for (char& ch : s) {
        if (ch == '|') ch = '_';
    }
    return s;
}

void read_lens_meta_from_properties(NSDictionary* props, HeicCaptureMeta& meta) {
    if (!props) return;
    NSDictionary* tiff = props[(__bridge NSString*)kCGImagePropertyTIFFDictionary];
    if ([tiff isKindOfClass:[NSDictionary class]]) {
        meta.camera_make = trim(ns_obj_to_string(tiff[(__bridge NSString*)kCGImagePropertyTIFFMake]));
        meta.camera_model = trim(ns_obj_to_string(tiff[(__bridge NSString*)kCGImagePropertyTIFFModel]));
    }
    NSDictionary* exif = props[(__bridge NSString*)kCGImagePropertyExifDictionary];
    if ([exif isKindOfClass:[NSDictionary class]]) {
        meta.lens_model = trim(ns_obj_to_string(exif[(__bridge NSString*)kCGImagePropertyExifLensModel]));
        NSNumber* fl = exif[(__bridge NSString*)kCGImagePropertyExifFocalLength];
        if ([fl isKindOfClass:[NSNumber class]]) {
            const double v = [fl doubleValue];
            if (std::isfinite(v) && v > 0.0) meta.focal_length_mm = v;
        }
        NSNumber* f35 = exif[(__bridge NSString*)kCGImagePropertyExifFocalLenIn35mmFilm];
        if ([f35 isKindOfClass:[NSNumber class]]) {
            const double v = [f35 doubleValue];
            if (std::isfinite(v) && v > 0.0) meta.focal_length_35mm = v;
        }
    }
}

AVDepthData* load_auxiliary_depth_data(CGImageSourceRef src, bool& out_was_disparity_aux) {
    out_was_disparity_aux = false;
    if (!src) return nil;
    NSDictionary* aux = CFBridgingRelease(
        CGImageSourceCopyAuxiliaryDataInfoAtIndex(src, 0, kCGImageAuxiliaryDataTypeDepth));
    if (!aux) {
        aux = CFBridgingRelease(
            CGImageSourceCopyAuxiliaryDataInfoAtIndex(src, 0, kCGImageAuxiliaryDataTypeDisparity));
        if (aux) out_was_disparity_aux = true;
    }
    if (!aux) return nil;
    NSError* err = nil;
    AVDepthData* dd = [AVDepthData depthDataFromDictionaryRepresentation:aux error:&err];
    if (err || !dd) return nil;
    return dd;
}

bool read_depth_from_avdepth(
    AVDepthData* dd,
    bool was_disparity_aux,
    uint32_t& out_w,
    uint32_t& out_h,
    std::vector<float>& out_f32,
    bool& out_is_metric,
    bool& out_is_disparity) {
    if (!dd) return false;
    const bool accuracy_abs = (dd.depthDataAccuracy == AVDepthDataAccuracyAbsolute);
    AVDepthData* converted = nil;
    out_is_disparity = false;
    out_is_metric = false;

    if (accuracy_abs || !was_disparity_aux) {
        if (dd.depthDataType == kCVPixelFormatType_DepthFloat32) {
            converted = dd;
        } else {
            converted = [dd depthDataByConvertingToDepthDataType:kCVPixelFormatType_DepthFloat32];
        }
        if (converted) {
            out_is_metric = accuracy_abs;
            out_is_disparity = false;
        }
    }
    if (!converted) {
        if (dd.depthDataType == kCVPixelFormatType_DisparityFloat32) {
            converted = dd;
        } else {
            converted = [dd depthDataByConvertingToDepthDataType:kCVPixelFormatType_DisparityFloat32];
        }
        if (converted) {
            out_is_metric = false;
            out_is_disparity = true;
        }
    }
    if (!converted) return false;

    CVPixelBufferRef pb = converted.depthDataMap;
    if (!pb) return false;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return false;
    }
    const size_t w = CVPixelBufferGetWidth(pb);
    const size_t h = CVPixelBufferGetHeight(pb);
    const size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pb));
    bool ok = (base != nullptr && w > 0u && h > 0u && bpr >= w * sizeof(float));
    if (ok) {
        out_w = static_cast<uint32_t>(w);
        out_h = static_cast<uint32_t>(h);
        out_f32.resize(w * h);
        for (size_t y = 0; y < h; ++y) {
            const float* row = reinterpret_cast<const float*>(base + y * bpr);
            float* dst = out_f32.data() + y * w;
            for (size_t x = 0; x < w; ++x) {
                dst[x] = sanitize_depth(row[x]);
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return ok;
}

CGImageRef create_oriented_cgimage(CGImageRef src, int orient) {
    if (!src) return nullptr;
    const size_t sw = CGImageGetWidth(src);
    const size_t sh = CGImageGetHeight(src);
    if (orient <= 1 || orient > 8) {
        CGImageRetain(src);
        return src;
    }
    const bool swap_wh = (orient >= 5 && orient <= 8);
    const size_t dw = swap_wh ? sh : sw;
    const size_t dh = swap_wh ? sw : sh;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef gc = CGBitmapContextCreate(
        nullptr, dw, dh, 8, dw * 4u, cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    if (!gc) return nullptr;

    // CGContext origin is bottom-left. Map top-left EXIF orientations cleanly into CG user space.
    CGAffineTransform tx = CGAffineTransformIdentity;
    switch (orient) {
        case 2: // flip H
            tx = CGAffineTransformMake(-1, 0, 0, 1, double(dw), 0);
            break;
        case 3: // 180 deg
            tx = CGAffineTransformMake(-1, 0, 0, -1, double(dw), double(dh));
            break;
        case 4: // flip V
            tx = CGAffineTransformMake(1, 0, 0, -1, 0, double(dh));
            break;
        case 5: // transpose (swap x,y from top-left): maps (0,0)TL->(0,0)TL, (sw,0)->(0,sw), (0,sh)->(sh,0)
            tx = CGAffineTransformMake(0, -1, -1, 0, double(dw), double(dh));
            break;
        case 6: // 90 deg CW: TL(0,0)->(sh,0), TL(sw,0)->(sh,sw), TL(0,sh)->(0,0)
            tx = CGAffineTransformMake(0, -1, 1, 0, 0, double(dh));
            break;
        case 7: // transverse
            tx = CGAffineTransformMake(0, 1, 1, 0, 0, 0);
            break;
        case 8: // 90 deg CCW: TL(0,0)->(0,sw), TL(sw,0)->(0,0), TL(0,sh)->(sh,sw)
            tx = CGAffineTransformMake(0, 1, -1, 0, double(dw), 0);
            break;
        default:
            break;
    }
    CGContextConcatCTM(gc, tx);
    CGContextDrawImage(gc, CGRectMake(0, 0, double(sw), double(sh)), src);
    CGImageRef out = CGBitmapContextCreateImage(gc);
    CGContextRelease(gc);
    return out;
}

}  // namespace

bool is_plinth_sidecar_depth_file(const std::string& filename) {
    const std::string low = to_lower(fs::path(filename).filename().string());
    return ends_with(low, "_depth.tif") || ends_with(low, "_depth.tiff");
}

bool is_plinth_sidecar_gravity_file(const std::string& filename) {
    const std::string low = to_lower(fs::path(filename).filename().string());
    return ends_with(low, "_gravity.txt");
}

std::array<double, 3> device_gravity_to_opencv_camera(
    const std::array<double, 3>& g_dev_in,
    int exif_orientation) {
    double gx = g_dev_in[0], gy = g_dev_in[1], gz = g_dev_in[2];
    const double n = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (n > 1.0e-12) {
        gx /= n;
        gy /= n;
        gz /= n;
    } else {
        return {0.0, 1.0, 0.0};
    }

    // Raw rear-camera OpenCV sensor frame (EXIF Orientation = 1, landscape-left):
    // +X_cam = -Y_dev, +Y_cam = -X_dev, +Z_cam = -Z_dev.
    const double rx = -gy;
    const double ry = -gx;
    const double rz = -gz;

    std::array<double, 3> out{rx, ry, rz};
    switch (exif_orientation) {
        case 1: out = { rx,  ry, rz}; break;
        case 2: out = {-rx,  ry, rz}; break;
        case 3: out = {-rx, -ry, rz}; break;
        case 4: out = { rx, -ry, rz}; break;
        case 5: out = { ry,  rx, rz}; break;
        case 6: out = {-ry,  rx, rz}; break;
        case 7: out = {-ry, -rx, rz}; break;
        case 8: out = { ry, -rx, rz}; break;
        default: out = {rx, ry, rz}; break;
    }
    const double on = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
    if (on > 1.0e-12) {
        out[0] /= on;
        out[1] /= on;
        out[2] /= on;
    }
    return out;
}

bool parse_plinth_gravity_string(const std::string& raw, std::array<double, 3>& out_g_dev) {
    if (raw.empty()) return false;
    // Strip trailing ";PlinthFocus:..." or other semicolon-delimited metadata segments.
    const size_t semi = raw.find(';');
    std::string seg = trim(semi == std::string::npos ? raw : raw.substr(0, semi));
    // Also tolerate null bytes or embedded newlines inside MakerNote/UserComment.
    const size_t nul = seg.find('\0');
    if (nul != std::string::npos) seg = trim(seg.substr(0, nul));

    if (starts_with_ci(seg, "PlinthGravity:")) {
        seg = trim(seg.substr(14));
    } else if (starts_with_ci(seg, "GRAVITY:")) {
        seg = trim(seg.substr(8));
    }
    // Parse exactly 3 comma-separated finite doubles.
    std::array<double, 3> vals{};
    std::istringstream iss(seg);
    for (int i = 0; i < 3; ++i) {
        std::string tok;
        if (!std::getline(iss, tok, ',')) return false;
        tok = trim(tok);
        if (tok.empty()) return false;
        char* endp = nullptr;
        const double v = std::strtod(tok.c_str(), &endp);
        if (endp == tok.c_str() || *endp != '\0' || !std::isfinite(v)) return false;
        vals[i] = v;
    }
    const double norm = std::sqrt(vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2]);
    if (!(norm >= 0.5 && norm <= 1.5)) return false;
    out_g_dev = {vals[0] / norm, vals[1] / norm, vals[2] / norm};
    return true;
}

std::string make_exif_lens_group_key(
    uint32_t width,
    uint32_t height,
    const std::string& camera_model,
    const std::string& lens_model,
    double focal_length_mm,
    double focal_length_35mm,
    double focal_px) {
    const std::string norm_cam = normalize_lens_token(camera_model);
    const std::string norm_lens = normalize_lens_token(lens_model);
    std::string focal_bucket;
    if (std::isfinite(focal_length_35mm) && focal_length_35mm > 1.0) {
        focal_bucket = "f35_" + std::to_string(static_cast<int>(std::lround(focal_length_35mm)));
    } else if (std::isfinite(focal_length_mm) && focal_length_mm > 0.5) {
        focal_bucket = "fmm_" + std::to_string(static_cast<int>(std::lround(focal_length_mm * 2.0)));
    } else if (std::isfinite(focal_px) && focal_px > 1.0 && std::max(width, height) > 0u) {
        const double rel = focal_px / double(std::max(width, height));
        focal_bucket = "fpx_" + std::to_string(static_cast<int>(std::lround(rel * 50.0)));
    } else {
        focal_bucket = "default";
    }
    return std::to_string(width) + "x" + std::to_string(height) + "|" +
           norm_cam + "|" + norm_lens + "|" + focal_bucket;
}

bool write_npy_f32(const std::string& path, const float* data, uint32_t w, uint32_t h) {
    if (!data || w == 0u || h == 0u) return false;
    const fs::path p(path);
    if (!p.parent_path().empty()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ostringstream dict;
    dict << "{'descr': '<f4', 'fortran_order': False, 'shape': (" << h << ", " << w << "), }";
    std::string hdr = dict.str();
    // Total preamble (10 bytes magic+ver+hdr_len + hdr + newline) must be multiple of 64.
    const size_t base = 10u + hdr.size() + 1u;
    const size_t pad = (64u - (base % 64u)) % 64u;
    hdr.append(pad, ' ');
    hdr.push_back('\n');
    const uint16_t hdr_len = static_cast<uint16_t>(hdr.size());

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    f.write(reinterpret_cast<const char*>(magic), 8);
    f.write(reinterpret_cast<const char*>(&hdr_len), 2);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size_t(w) * h * sizeof(float)));
    return static_cast<bool>(f);
}

HeicCaptureMeta probe_heic_capture(const std::string& image_path) {
    HeicCaptureMeta meta{};
    @autoreleasepool {
        const fs::path p(image_path);
        if (!fs::is_regular_file(p)) return meta;

        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:image_path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return meta;

        NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
        if (props) {
            NSNumber* pw = props[(__bridge NSString*)kCGImagePropertyPixelWidth];
            NSNumber* ph = props[(__bridge NSString*)kCGImagePropertyPixelHeight];
            NSNumber* ori = props[(__bridge NSString*)kCGImagePropertyOrientation];
            if ([pw isKindOfClass:[NSNumber class]]) meta.raw_width = [pw unsignedIntValue];
            if ([ph isKindOfClass:[NSNumber class]]) meta.raw_height = [ph unsignedIntValue];
            if ([ori isKindOfClass:[NSNumber class]]) {
                const int o = [ori intValue];
                meta.exif_orientation = (o >= 1 && o <= 8) ? o : 1;
            }
            const bool swap_wh = (meta.exif_orientation >= 5 && meta.exif_orientation <= 8);
            meta.oriented_width = swap_wh ? meta.raw_height : meta.raw_width;
            meta.oriented_height = swap_wh ? meta.raw_width : meta.raw_height;

            std::array<double, 3> g_dev{};
            if (read_gravity_from_properties(props, g_dev)) {
                meta.has_gravity = true;
                meta.gravity_dev = g_dev;
                meta.gravity_cam = device_gravity_to_opencv_camera(g_dev, meta.exif_orientation);
            }
            meta.focal_px = read_focal_px_from_exif(props, meta.raw_width, meta.raw_height);
            read_lens_meta_from_properties(props, meta);
            read_exposure_from_exif(props, meta);
            meta.lens_group_key = make_exif_lens_group_key(
                meta.oriented_width, meta.oriented_height,
                meta.camera_model, meta.lens_model,
                meta.focal_length_mm, meta.focal_length_35mm, meta.focal_px);
        }

        // Fallback sidecar gravity: <stem>_gravity.TXT / .txt
        if (!meta.has_gravity) {
            const std::string g_sidecar = find_sidecar_file(p, {"_gravity.TXT", "_gravity.txt"});
            if (!g_sidecar.empty()) {
                std::ifstream gf(g_sidecar);
                std::string content((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
                std::array<double, 3> g_dev{};
                if (parse_plinth_gravity_string(content, g_dev)) {
                    meta.has_gravity = true;
                    meta.gravity_dev = g_dev;
                    meta.gravity_cam = device_gravity_to_opencv_camera(g_dev, meta.exif_orientation);
                }
            }
        }

        bool was_disp = false;
        AVDepthData* dd = load_auxiliary_depth_data(src, was_disp);
        if (dd) {
            meta.has_depth = true;
            meta.depth_is_metric = (dd.depthDataAccuracy == AVDepthDataAccuracyAbsolute);
            meta.depth_is_disparity = (!meta.depth_is_metric && was_disp);
            CVPixelBufferRef pb = dd.depthDataMap;
            if (pb) {
                uint32_t dw = static_cast<uint32_t>(CVPixelBufferGetWidth(pb));
                uint32_t dh = static_cast<uint32_t>(CVPixelBufferGetHeight(pb));
                const bool swap_wh = (meta.exif_orientation >= 5 && meta.exif_orientation <= 8);
                const bool matches_raw = (meta.raw_width == 0u || meta.raw_height == 0u) ||
                                         ((meta.raw_width >= meta.raw_height) == (dw >= dh));
                meta.depth_width = (swap_wh && matches_raw) ? dh : dw;
                meta.depth_height = (swap_wh && matches_raw) ? dw : dh;
            }
            const double cal_f = read_focal_px_from_calibration(dd, meta.raw_width, meta.raw_height);
            if (cal_f > 0.0) {
                meta.focal_px = cal_f;
                meta.lens_group_key = make_exif_lens_group_key(
                    meta.oriented_width, meta.oriented_height,
                    meta.camera_model, meta.lens_model,
                    meta.focal_length_mm, meta.focal_length_35mm, meta.focal_px);
            }
        } else {
            const std::string d_sidecar = find_sidecar_file(
                p, {"_depth.TIF", "_depth.tif", "_depth.TIFF", "_depth.tiff"});
            if (!d_sidecar.empty()) {
                meta.has_depth = true;
                meta.depth_is_metric = true;
                meta.depth_is_disparity = false;
                NSURL* durl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:d_sidecar.c_str()]];
                CGImageSourceRef dsrc = CGImageSourceCreateWithURL((__bridge CFURLRef)durl, nullptr);
                if (dsrc) {
                    NSDictionary* dprops = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(dsrc, 0, nullptr));
                    CFRelease(dsrc);
                    if (dprops) {
                        meta.depth_width = [dprops[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntValue];
                        meta.depth_height = [dprops[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntValue];
                    }
                }
            }
        }
        CFRelease(src);
    }
    return meta;
}

bool extract_heic_depth_f32(
    const std::string& image_path,
    bool apply_exif_orientation,
    uint32_t& out_w,
    uint32_t& out_h,
    std::vector<float>& out_f32,
    bool* out_is_metric,
    bool* out_is_disparity) {
    out_w = 0u;
    out_h = 0u;
    out_f32.clear();
    if (out_is_metric) *out_is_metric = false;
    if (out_is_disparity) *out_is_disparity = false;

    @autoreleasepool {
        const fs::path p(image_path);
        if (!fs::is_regular_file(p)) return false;

        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:image_path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;

        uint32_t raw_w = 0u, raw_h = 0u;
        int orient = 1;
        NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
        if (props) {
            raw_w = [props[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntValue];
            raw_h = [props[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntValue];
            const int o = [props[(__bridge NSString*)kCGImagePropertyOrientation] intValue];
            if (o >= 1 && o <= 8) orient = o;
        }

        bool was_disp = false;
        AVDepthData* dd = load_auxiliary_depth_data(src, was_disp);
        CFRelease(src);

        uint32_t dw = 0u, dh = 0u;
        std::vector<float> raw_d;
        bool is_metric = false, is_disp = false;
        bool got = false;
        if (dd) {
            got = read_depth_from_avdepth(dd, was_disp, dw, dh, raw_d, is_metric, is_disp);
        }
        if (!got) {
            const std::string d_sidecar = find_sidecar_file(
                p, {"_depth.TIF", "_depth.tif", "_depth.TIFF", "_depth.tiff"});
            if (!d_sidecar.empty() && decode_sidecar_depth_tiff(d_sidecar, dw, dh, raw_d)) {
                got = true;
                is_metric = true;
                is_disp = false;
            }
        }
        if (!got) return false;

        if (apply_exif_orientation && orient != 1) {
            const bool swap_wh = (orient >= 5 && orient <= 8);
            const bool matches_raw = (raw_w == 0u || raw_h == 0u) ||
                                     ((raw_w >= raw_h) == (dw >= dh));
            if (!swap_wh || matches_raw) {
                transform_raster_exif_f32(raw_d, dw, dh, orient, out_w, out_h, out_f32);
            } else {
                out_w = dw;
                out_h = dh;
                out_f32 = std::move(raw_d);
            }
        } else {
            out_w = dw;
            out_h = dh;
            out_f32 = std::move(raw_d);
        }
        if (out_is_metric) *out_is_metric = is_metric;
        if (out_is_disparity) *out_is_disparity = is_disp;
        return true;
    }
}

bool export_oriented_jpeg_and_depth(
    const std::string& src_path,
    const std::string& dst_jpeg_path,
    const std::string& dst_depth_npy_path,
    HeicCaptureMeta& out_meta,
    int jpeg_quality) {
    out_meta = probe_heic_capture(src_path);
    @autoreleasepool {
        const fs::path sp(src_path);
        if (!fs::is_regular_file(sp)) return false;

        if (!dst_jpeg_path.empty()) {
            const fs::path dp(dst_jpeg_path);
            if (!dp.parent_path().empty()) {
                std::error_code ec;
                fs::create_directories(dp.parent_path(), ec);
            }

            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:src_path.c_str()]];
            CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
            if (!src) return false;
            NSDictionary* src_props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
            CGImageRef raw_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            CFRelease(src);
            if (!raw_img) return false;

            CGImageRef oriented = create_oriented_cgimage(raw_img, out_meta.exif_orientation);
            CGImageRelease(raw_img);
            if (!oriented) return false;

            NSMutableDictionary* dst_props = [NSMutableDictionary dictionary];
            if (src_props) {
                NSDictionary* exif = src_props[(__bridge NSString*)kCGImagePropertyExifDictionary];
                if ([exif isKindOfClass:[NSDictionary class]]) {
                    dst_props[(__bridge NSString*)kCGImagePropertyExifDictionary] = [exif mutableCopy];
                }
                NSDictionary* tiff = src_props[(__bridge NSString*)kCGImagePropertyTIFFDictionary];
                if ([tiff isKindOfClass:[NSDictionary class]]) {
                    NSMutableDictionary* mtiff = [tiff mutableCopy];
                    mtiff[(__bridge NSString*)kCGImagePropertyTIFFOrientation] = @(1);
                    dst_props[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = mtiff;
                }
            }
            dst_props[(__bridge NSString*)kCGImagePropertyOrientation] = @(1);
            dst_props[(__bridge NSString*)kCGImageDestinationLossyCompressionQuality] =
                @(std::clamp(jpeg_quality, 1, 100) / 100.0);

            NSURL* durl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:dst_jpeg_path.c_str()]];
            CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
                (__bridge CFURLRef)durl, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
            if (!dst) {
                CGImageRelease(oriented);
                return false;
            }
            CGImageDestinationAddImage(dst, oriented, (__bridge CFDictionaryRef)dst_props);
            const bool ok = CGImageDestinationFinalize(dst);
            CFRelease(dst);
            CGImageRelease(oriented);
            if (!ok) return false;
        }

        if (!dst_depth_npy_path.empty() && out_meta.has_depth) {
            uint32_t dw = 0u, dh = 0u;
            std::vector<float> df32;
            bool is_metric = false, is_disp = false;
            if (extract_heic_depth_f32(src_path, /*apply_exif_orientation=*/true,
                                       dw, dh, df32, &is_metric, &is_disp)) {
                if (write_npy_f32(dst_depth_npy_path, df32.data(), dw, dh)) {
                    out_meta.depth_width = dw;
                    out_meta.depth_height = dh;
                    out_meta.depth_is_metric = is_metric;
                    out_meta.depth_is_disparity = is_disp;
                } else {
                    out_meta.has_depth = false;
                    out_meta.depth_is_metric = false;
                }
            } else {
                out_meta.has_depth = false;
                out_meta.depth_is_metric = false;
            }
        }
        return true;
    }
}

}  // namespace igs_metal
