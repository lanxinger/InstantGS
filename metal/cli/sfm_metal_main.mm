#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <mach-o/dyld.h>

#include "ColmapSparse.h"
#include "metal/cli/heic_capture.h"
#include "metal/cli/sfm_refine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_cancel_requested{false};
std::atomic<cm_sparse_job*> g_active_job{nullptr};

void handle_signal(int) {
    g_cancel_requested.store(true, std::memory_order_relaxed);
    if (cm_sparse_job* j = g_active_job.load(std::memory_order_relaxed)) {
        cm_sparse_job_cancel(j);
    }
}

const char* stage_name(cm_sparse_stage s) {
    switch (s) {
        case CM_SPARSE_PREPARING: return "preparing";
        case CM_SPARSE_EXTRACTING: return "extracting";
        case CM_SPARSE_MATCHING: return "matching";
        case CM_SPARSE_MAPPING: return "mapping";
        case CM_SPARSE_EXPORTING: return "exporting";
        case CM_SPARSE_FINISHED: return "finished";
    }
    return "working";
}

void emit_sfm_snapshot(const fs::path& sparse_dir, const fs::path& images_dir) {
    @autoreleasepool {
        NSDictionary* payload = @{
            @"dir": [NSString stringWithUTF8String:sparse_dir.c_str()],
            @"images": [NSString stringWithUTF8String:images_dir.c_str()],
        };
        NSData* data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        if (data) {
            std::string json(reinterpret_cast<const char*>(data.bytes), data.length);
            std::printf("SFM_SNAPSHOT %s\n", json.c_str());
            std::fflush(stdout);
        }
    }
}

void on_progress(void*, cm_sparse_stage stage, uint32_t completed, uint32_t total) {
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        if (cm_sparse_job* j = g_active_job.load(std::memory_order_relaxed)) {
            cm_sparse_job_cancel(j);
        }
    }
    std::printf("SFM_PROGRESS stage=%s completed=%u total=%u\n", stage_name(stage), completed, total);
    std::fflush(stdout);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string exe_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return ".";
    return fs::path(buf.c_str()).parent_path().string();
}

std::string find_metallib(const std::string& explicit_path) {
    std::vector<fs::path> cands;
    if (!explicit_path.empty()) cands.emplace_back(explicit_path);
    const fs::path ed(exe_dir());
    cands.push_back(ed / "sift.metallib");
    cands.push_back(ed / ".." / "Resources" / "sift.metallib");
    cands.push_back(fs::current_path() / "build" / "sift.metallib");
    cands.push_back(fs::current_path() / "sift.metallib");
    for (const auto& c : cands) {
        if (fs::is_regular_file(c)) return fs::canonical(c).string();
    }
    return "";
}

bool is_colmap_sparse_native_ext(const std::string& ext) {
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".heic";
}

bool is_input_photo_ext(const std::string& ext) {
    return is_colmap_sparse_native_ext(ext) || ext == ".heif" || ext == ".tif" || ext == ".tiff" || ext == ".webp";
}

cm_sparse_camera_model parse_camera_model(const std::string& name) {
    const std::string up = [&] {
        std::string s = name;
        for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return s;
    }();
    if (up == "PINHOLE") return CM_SPARSE_PINHOLE;
    if (up == "SIMPLE_RADIAL") return CM_SPARSE_SIMPLE_RADIAL;
    if (up == "RADIAL") return CM_SPARSE_RADIAL;
    if (up == "OPENCV") return CM_SPARSE_OPENCV;
    return CM_SPARSE_SIMPLE_RADIAL;
}

bool probe_raw_dims(const fs::path& p, uint32_t& out_w, uint32_t& out_h) {
    @autoreleasepool {
        out_w = out_h = 0u;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
        CFRelease(src);
        if (!props) return false;
        out_w = [props[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntValue];
        out_h = [props[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntValue];
        return out_w > 0u && out_h > 0u;
    }
}

bool transcode_capped_jpeg(const fs::path& src_path, const fs::path& dst_path,
                           uint32_t max_pixels, uint32_t max_edge,
                           uint32_t& out_w, uint32_t& out_h) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:src_path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        NSDictionary* src_props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
        CFRelease(src);
        if (!img) return false;

        const uint32_t sw = static_cast<uint32_t>(CGImageGetWidth(img));
        const uint32_t sh = static_cast<uint32_t>(CGImageGetHeight(img));
        double scale = 1.0;
        const uint64_t pixels = uint64_t(sw) * uint64_t(sh);
        if (pixels > max_pixels) {
            scale = std::min(scale, std::sqrt(double(max_pixels) / double(pixels)) * 0.995);
        }
        if (sw > max_edge || sh > max_edge) {
            scale = std::min(scale, double(max_edge) / double(std::max(sw, sh)));
        }
        const uint32_t dw = std::max(32u, static_cast<uint32_t>(std::floor(double(sw) * scale)));
        const uint32_t dh = std::max(32u, static_cast<uint32_t>(std::floor(double(sh) * scale)));

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(
            nullptr, dw, dh, 8, dw * 4u, cs,
            static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(cs);
        if (!gc) {
            CGImageRelease(img);
            return false;
        }
        CGContextSetInterpolationQuality(gc, kCGInterpolationHigh);
        CGContextDrawImage(gc, CGRectMake(0, 0, double(dw), double(dh)), img);
        CGImageRelease(img);
        CGImageRef out_img = CGBitmapContextCreateImage(gc);
        CGContextRelease(gc);
        if (!out_img) return false;

        NSMutableDictionary* dst_props = [NSMutableDictionary dictionary];
        if (src_props) {
            if (id ori = src_props[(__bridge NSString*)kCGImagePropertyOrientation]) {
                dst_props[(__bridge NSString*)kCGImagePropertyOrientation] = ori;
            }
            if (id exif = src_props[(__bridge NSString*)kCGImagePropertyExifDictionary]) {
                dst_props[(__bridge NSString*)kCGImagePropertyExifDictionary] = exif;
            }
            if (id tiff = src_props[(__bridge NSString*)kCGImagePropertyTIFFDictionary]) {
                dst_props[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = tiff;
            }
        }
        dst_props[(__bridge NSString*)kCGImageDestinationLossyCompressionQuality] = @(0.95);
        NSURL* durl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:dst_path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)durl, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
        if (!dst) {
            CGImageRelease(out_img);
            return false;
        }
        CGImageDestinationAddImage(dst, out_img, (__bridge CFDictionaryRef)dst_props);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(out_img);
        out_w = dw;
        out_h = dh;
        return ok;
    }
}

size_t count_make_pairs(size_t n, uint32_t overlap, uint32_t stride) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t end = std::min(n, i + size_t(overlap) + 1u);
        count += (end > i + 1u) ? (end - i - 1u) : 0u;
    }
    if (stride > 0u) {
        std::vector<size_t> kf;
        for (size_t i = 0; i < n; i += stride) kf.push_back(i);
        if (kf.back() != n - 1u) kf.push_back(n - 1u);
        for (size_t i = 0; i < kf.size(); ++i) {
            for (size_t j = i + 1u; j < kf.size(); ++j) {
                if (kf[j] - kf[i] > overlap) ++count;
            }
        }
    }
    return count;
}

bool load_pairs_file(const std::string& path,
                     const std::vector<fs::path>& inputs,
                     std::vector<cm_sparse_pair>& out_pairs) {
    out_pairs.clear();
    if (path.empty()) return false;
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "instantgs-sfm-metal: failed opening pairs file: " << path << "\n";
        return false;
    }
    std::unordered_map<std::string, uint32_t> by_name;
    std::unordered_map<std::string, uint32_t> by_stem;
    for (size_t i = 0; i < inputs.size(); ++i) {
        by_name[inputs[i].filename().string()] = static_cast<uint32_t>(i);
        by_stem[inputs[i].stem().string()] = static_cast<uint32_t>(i);
    }
    auto resolve = [&](const std::string& tok, uint32_t& idx) -> bool {
        auto it = by_name.find(tok);
        if (it != by_name.end()) { idx = it->second; return true; }
        auto sit = by_stem.find(fs::path(tok).stem().string());
        if (sit != by_stem.end()) { idx = sit->second; return true; }
        char* endp = nullptr;
        unsigned long v = std::strtoul(tok.c_str(), &endp, 10);
        if (endp != tok.c_str() && *endp == '\0' && v < inputs.size()) {
            idx = static_cast<uint32_t>(v);
            return true;
        }
        return false;
    };
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string a, b;
        if (!(iss >> a >> b)) continue;
        if (!a.empty() && a[0] == '#') continue;
        uint32_t ia = 0, ib = 0;
        if (resolve(a, ia) && resolve(b, ib) && ia != ib) {
            out_pairs.push_back({std::min(ia, ib), std::max(ia, ib)});
        }
    }
    std::sort(out_pairs.begin(), out_pairs.end(), [](const cm_sparse_pair& x, const cm_sparse_pair& y) {
        return (x.image_index1 != y.image_index1) ? (x.image_index1 < y.image_index1) : (x.image_index2 < y.image_index2);
    });
    out_pairs.erase(std::unique(out_pairs.begin(), out_pairs.end(), [](const cm_sparse_pair& x, const cm_sparse_pair& y) {
        return x.image_index1 == y.image_index1 && x.image_index2 == y.image_index2;
    }), out_pairs.end());
    return !out_pairs.empty();
}

struct RoughCameraEntry {
    cm_sparse_pose pose{};
    bool has_pose = false;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    bool has_intrinsics = false;
};

bool load_rough_poses_json(const std::string& path,
                           const std::vector<fs::path>& inputs,
                           std::vector<RoughCameraEntry>& out_entries,
                           std::vector<cm_sparse_pair>& out_pairs) {
    out_entries.assign(inputs.size(), RoughCameraEntry{});
    out_pairs.clear();
    if (path.empty()) return false;
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]]];
        if (!data) {
            std::cerr << "instantgs-sfm-metal: failed reading rough poses JSON: " << path << "\n";
            return false;
        }
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) {
            std::cerr << "instantgs-sfm-metal: invalid rough poses JSON root\n";
            return false;
        }
        NSArray* cams = root[@"cameras"];
        if (![cams isKindOfClass:[NSArray class]]) {
            std::cerr << "instantgs-sfm-metal: rough poses JSON missing 'cameras' array\n";
            return false;
        }
        std::unordered_map<std::string, size_t> by_name;
        std::unordered_map<std::string, size_t> by_stem;
        for (size_t i = 0; i < inputs.size(); ++i) {
            by_name[inputs[i].filename().string()] = i;
            by_stem[inputs[i].stem().string()] = i;
        }
        size_t matched = 0;
        std::vector<size_t> cam_to_input(cams.count, inputs.size());
        for (NSUInteger cam_i = 0; cam_i < cams.count; ++cam_i) {
            NSDictionary* entry = cams[cam_i];
            if (![entry isKindOfClass:[NSDictionary class]]) continue;
            NSString* nm = entry[@"name"];
            size_t idx = inputs.size();
            if ([nm isKindOfClass:[NSString class]]) {
                std::string s = [nm UTF8String];
                auto it = by_name.find(s);
                if (it != by_name.end()) idx = it->second;
                else {
                    auto sit = by_stem.find(fs::path(s).stem().string());
                    if (sit != by_stem.end()) idx = sit->second;
                }
            } else if ([entry[@"index"] isKindOfClass:[NSNumber class]]) {
                const long long v = [entry[@"index"] longLongValue];
                if (v >= 0 && size_t(v) < inputs.size()) idx = size_t(v);
            }
            if (idx >= inputs.size()) continue;
            RoughCameraEntry rc;
            NSArray* c2w = entry[@"c2w_colmajor"];
            if ([c2w isKindOfClass:[NSArray class]] && c2w.count == 16) {
                for (int k = 0; k < 16; ++k) rc.pose.camera_to_world[k] = [c2w[k] doubleValue];
                rc.has_pose = true;
            } else if ([entry[@"w2c"] isKindOfClass:[NSArray class]] && [entry[@"w2c"] count] >= 12) {
                NSArray* w2c = entry[@"w2c"];
                double R[9];
                double t[3];
                for (int r = 0; r < 3; ++r) {
                    R[r * 3 + 0] = [w2c[r * 4 + 0] doubleValue];
                    R[r * 3 + 1] = [w2c[r * 4 + 1] doubleValue];
                    R[r * 3 + 2] = [w2c[r * 4 + 2] doubleValue];
                    t[r] = [w2c[r * 4 + 3] doubleValue];
                }
                double c[3] = {
                    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
                    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
                    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
                };
                for (int col = 0; col < 3; ++col) {
                    for (int row = 0; row < 3; ++row) {
                        rc.pose.camera_to_world[col * 4 + row] = R[col * 3 + row];
                    }
                    rc.pose.camera_to_world[col * 4 + 3] = 0.0;
                }
                rc.pose.camera_to_world[12] = c[0];
                rc.pose.camera_to_world[13] = c[1];
                rc.pose.camera_to_world[14] = c[2];
                rc.pose.camera_to_world[15] = 1.0;
                rc.has_pose = true;
            }
            if ([entry[@"fx"] isKindOfClass:[NSNumber class]] && [entry[@"fy"] isKindOfClass:[NSNumber class]]) {
                rc.fx = [entry[@"fx"] doubleValue];
                rc.fy = [entry[@"fy"] doubleValue];
                rc.cx = [entry[@"cx"] isKindOfClass:[NSNumber class]] ? [entry[@"cx"] doubleValue] : 0.0;
                rc.cy = [entry[@"cy"] isKindOfClass:[NSNumber class]] ? [entry[@"cy"] doubleValue] : 0.0;
                rc.has_intrinsics = (rc.fx > 1.0 && rc.fy > 1.0);
            }
            if (rc.has_pose) {
                cam_to_input[cam_i] = idx;
                if (!out_entries[idx].has_pose) ++matched;
                out_entries[idx] = rc;
            }
        }
        const size_t min_matched = (inputs.size() >= 3u) ? 3u : inputs.size();
        if (matched < min_matched) {
            std::cerr << "instantgs-sfm-metal: rough poses JSON matched only " << matched << "/" << inputs.size() << " images (need >= " << min_matched << ")\n";
            return false;
        }
        if (matched < inputs.size()) {
            std::printf("SFM_ROUGH_POSES_PARTIAL matched=%zu total=%zu\n", matched, inputs.size());
            std::fflush(stdout);
        }
        NSArray* pairs = root[@"pairs"];
        if ([pairs isKindOfClass:[NSArray class]]) {
            for (NSArray* p in pairs) {
                if (![p isKindOfClass:[NSArray class]] || p.count != 2) continue;
                const uint32_t raw_a = [p[0] unsignedIntValue];
                const uint32_t raw_b = [p[1] unsignedIntValue];
                if (raw_a >= cam_to_input.size() || raw_b >= cam_to_input.size()) continue;
                const size_t a = cam_to_input[raw_a];
                const size_t b = cam_to_input[raw_b];
                if (a < inputs.size() && b < inputs.size() && a != b) {
                    out_pairs.push_back({static_cast<uint32_t>(std::min(a, b)),
                                         static_cast<uint32_t>(std::max(a, b))});
                }
            }
        }
        return true;
    }
}

struct PlinthPhotoMeta {
    double focal_px = 0.0;
    std::string camera_model;
    std::string lens_model;
    double focal_length_mm = 0.0;
    double focal_length_35mm = 0.0;
    std::string lens_group_key;
};

std::unordered_map<std::string, PlinthPhotoMeta> load_plinth_photo_meta_map(const std::string& path) {
    std::unordered_map<std::string, PlinthPhotoMeta> out;
    if (path.empty() || !fs::is_regular_file(path)) return out;
    auto parse_entry = [](NSDictionary* e) -> PlinthPhotoMeta {
        PlinthPhotoMeta m;
        NSNumber* f = e[@"focal_px"];
        if ([f isKindOfClass:[NSNumber class]] && [f doubleValue] > 1.0) m.focal_px = [f doubleValue];
        NSString* cm = e[@"camera_model"];
        if ([cm isKindOfClass:[NSString class]]) m.camera_model = [cm UTF8String];
        NSString* lm = e[@"lens_model"];
        if ([lm isKindOfClass:[NSString class]]) m.lens_model = [lm UTF8String];
        NSNumber* fl = e[@"focal_length_mm"];
        if ([fl isKindOfClass:[NSNumber class]] && [fl doubleValue] > 0.0) m.focal_length_mm = [fl doubleValue];
        NSNumber* f35 = e[@"focal_length_35mm"];
        if ([f35 isKindOfClass:[NSNumber class]] && [f35 doubleValue] > 0.0) m.focal_length_35mm = [f35 doubleValue];
        NSString* gk = e[@"lens_group_key"];
        if ([gk isKindOfClass:[NSString class]]) m.lens_group_key = [gk UTF8String];
        return m;
    };
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        if (!data) return out;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![obj isKindOfClass:[NSDictionary class]]) return out;
        NSDictionary* by_name = ((NSDictionary*)obj)[@"by_name"];
        if ([by_name isKindOfClass:[NSDictionary class]]) {
            for (NSString* k in by_name) {
                NSDictionary* e = by_name[k];
                if (![e isKindOfClass:[NSDictionary class]]) continue;
                out[[k UTF8String]] = parse_entry(e);
            }
        }
        NSDictionary* by_stem = ((NSDictionary*)obj)[@"by_stem"];
        if ([by_stem isKindOfClass:[NSDictionary class]]) {
            for (NSString* k in by_stem) {
                NSDictionary* e = by_stem[k];
                if (![e isKindOfClass:[NSDictionary class]]) continue;
                out.emplace([k UTF8String], parse_entry(e));
            }
        }
    }
    return out;
}

cm_sparse_camera make_camera(uint32_t cal_id, cm_sparse_camera_model model,
                             uint32_t w, uint32_t h, double f, double cx, double cy) {
    cm_sparse_camera cam{};
    cam.calibration_id = cal_id;
    cam.model = model;
    cam.width = w;
    cam.height = h;
    if (model == CM_SPARSE_PINHOLE) {
        cam.params[0] = f;
        cam.params[1] = f;
        cam.params[2] = cx;
        cam.params[3] = cy;
    } else if (model == CM_SPARSE_SIMPLE_RADIAL) {
        cam.params[0] = f;
        cam.params[1] = cx;
        cam.params[2] = cy;
        cam.params[3] = 0.0;
    } else if (model == CM_SPARSE_RADIAL) {
        cam.params[0] = f;
        cam.params[1] = cx;
        cam.params[2] = cy;
        cam.params[3] = 0.0;
        cam.params[4] = 0.0;
    } else {
        cam.params[0] = f;
        cam.params[1] = f;
        cam.params[2] = cx;
        cam.params[3] = cy;
        cam.params[4] = 0.0;
        cam.params[5] = 0.0;
        cam.params[6] = 0.0;
        cam.params[7] = 0.0;
    }
    return cam;
}

void arkit_toggle_opencv_pose_colmajor(const double in16[16], double out16[16]) {
    // T_cv = T_arkit * diag(1, -1, -1, 1) (involution: negates columns 1 and 2).
    std::memcpy(out16, in16, 16 * sizeof(double));
    for (int r = 0; r < 4; ++r) {
        out16[4 + r] = -out16[4 + r];
        out16[8 + r] = -out16[8 + r];
    }
}

struct TempDirGuard {
    fs::path path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

int run_sparse_reconstruct(
    const std::string& images_dir,
    const std::string& out_dir,
    const std::string& metallib_path,
    const std::string& name_map_path,
    const std::string& plinth_meta_path,
    const std::string& pairs_file_path,
    const std::string& rough_poses_path,
    const std::string& matcher,
    cm_sparse_camera_model model,
    bool shared_intrinsics,
    bool multi_lens,
    bool refine_pp,
    bool refine_pp_per_image,
    bool pose_retry,
    uint32_t max_image_size,
    uint32_t max_features,
    uint32_t req_overlap,
    uint32_t req_stride,
    double min_reg_frac,
    uint32_t threads) {
    if (!fs::is_directory(images_dir)) {
        std::cerr << "instantgs-sfm-metal: images directory not found: " << images_dir << "\n";
        return 1;
    }
    std::vector<fs::path> inputs;
    for (const auto& e : fs::directory_iterator(images_dir)) {
        if (!e.is_regular_file()) continue;
        const std::string fn = e.path().filename().string();
        if (!fn.empty() && fn[0] == '.') continue;
        if (igs_metal::is_plinth_sidecar_depth_file(fn)) continue;
        if (is_input_photo_ext(to_lower(e.path().extension().string()))) {
            inputs.push_back(e.path());
        }
    }
    std::sort(inputs.begin(), inputs.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });
    if (inputs.size() < 2u || inputs.size() > 256u) {
        std::cerr << "instantgs-sfm-metal: expected 2..256 images (got " << inputs.size() << ")\n";
        return 2;
    }

    const fs::path out_p = fs::absolute(out_dir).lexically_normal();
    if (!out_p.parent_path().empty()) {
        std::error_code ec;
        fs::create_directories(out_p.parent_path(), ec);
    }
    if (fs::exists(out_p)) {
        std::cerr << "instantgs-sfm-metal: output directory already exists: " << out_p << "\n";
        return 1;
    }

    TempDirGuard stage_guard;
    const fs::path stage_dir = out_p.parent_path() / (".igs_sfm_stage_" + std::to_string(getpid()));
    const auto meta_map = load_plinth_photo_meta_map(plinth_meta_path);

    struct PrepItem {
        fs::path orig_path;
        fs::path used_path;
        std::string pub_name;
        uint32_t w = 0;
        uint32_t h = 0;
        double scale_x = 1.0;
        double scale_y = 1.0;
        double f = 0.0;
        std::string lens_group_key;
    };
    std::vector<PrepItem> items;
    items.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& p = inputs[i];
        uint32_t w = 0u, h = 0u;
        if (!probe_raw_dims(p, w, h)) {
            std::cerr << "instantgs-sfm-metal: failed probing image dims: " << p << "\n";
            return 1;
        }
        auto mit = meta_map.find(p.filename().string());
        if (mit == meta_map.end()) mit = meta_map.find(p.stem().string());
        PlinthPhotoMeta pm;
        if (mit != meta_map.end()) {
            pm = mit->second;
        } else {
            const auto hm = igs_metal::probe_heic_capture(p.string());
            pm.focal_px = hm.focal_px;
            pm.camera_model = hm.camera_model;
            pm.lens_model = hm.lens_model;
            pm.focal_length_mm = hm.focal_length_mm;
            pm.focal_length_35mm = hm.focal_length_35mm;
            pm.lens_group_key = hm.lens_group_key;
        }

        const std::string ext = to_lower(p.extension().string());
        const bool need_transcode = !is_colmap_sparse_native_ext(ext) ||
                                    (uint64_t(w) * uint64_t(h) > 16000000ull) ||
                                    w > 8192u || h > 8192u || w < 32u || h < 32u;
        PrepItem it;
        it.orig_path = p;
        it.used_path = p;
        std::string out_ext = need_transcode ? ".jpg" : ext;
        if (need_transcode) {
            if (stage_guard.path.empty()) {
                fs::create_directories(stage_dir);
                stage_guard.path = stage_dir;
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "cap_%06zu.jpg", i + 1);
            fs::path dst = stage_dir / buf;
            uint32_t nw = 0u, nh = 0u;
            if (!transcode_capped_jpeg(p, dst, 16000000u, 8192u, nw, nh)) {
                std::cerr << "instantgs-sfm-metal: failed transcoding image: " << p << "\n";
                return 1;
            }
            const double sx = double(nw) / double(std::max(1u, w));
            const double sy = double(nh) / double(std::max(1u, h));
            it.used_path = dst;
            it.scale_x = sx;
            it.scale_y = sy;
            if (pm.focal_px > 1.0) it.f = pm.focal_px * sx;
            w = nw;
            h = nh;
        } else {
            if (pm.focal_px > 1.0) it.f = pm.focal_px;
        }
        if (!(it.f > 1.0)) {
            it.f = 1.2 * double(std::max(w, h));
        }
        it.w = w;
        it.h = h;
        it.lens_group_key = igs_metal::make_exif_lens_group_key(
            it.w, it.h, pm.camera_model, pm.lens_model,
            pm.focal_length_mm, pm.focal_length_35mm, pm.focal_px > 1.0 ? it.f : 0.0);
        char pbuf[32];
        std::snprintf(pbuf, sizeof(pbuf), "%06zu%s", i + 1, out_ext.c_str());
        it.pub_name = pbuf;
        items.push_back(std::move(it));
    }

    std::vector<cm_sparse_pair> custom_pairs;
    std::vector<RoughCameraEntry> rough_entries;
    std::vector<uint8_t> c_pose_valid;
    size_t valid_pose_count = 0;
    const bool use_rough_poses = !rough_poses_path.empty();
    if (use_rough_poses) {
        if (!load_rough_poses_json(rough_poses_path, inputs, rough_entries, custom_pairs)) {
            return 1;
        }
        c_pose_valid.assign(items.size(), 0u);
        for (size_t i = 0; i < items.size() && i < rough_entries.size(); ++i) {
            if (rough_entries[i].has_pose) {
                c_pose_valid[i] = 1u;
                ++valid_pose_count;
            }
        }
        std::printf("SFM_ROUGH_POSES loaded=%zu total=%zu pairs=%zu\n",
                    valid_pose_count, items.size(), custom_pairs.size());
        std::fflush(stdout);
    }
    if (!pairs_file_path.empty()) {
        std::vector<cm_sparse_pair> file_pairs;
        if (!load_pairs_file(pairs_file_path, inputs, file_pairs)) {
            std::cerr << "instantgs-sfm-metal: pairs file produced no valid pairs: " << pairs_file_path << "\n";
            return 1;
        }
        custom_pairs = std::move(file_pairs);
        std::printf("SFM_CUSTOM_PAIRS count=%zu\n", custom_pairs.size());
        std::fflush(stdout);
    }
    if (custom_pairs.size() > 8192u) {
        custom_pairs.resize(8192u);
    }

    // Assign calibration_id: shared per EXIF lens group (when multi_lens=1) or per (width, height).
    std::vector<cm_sparse_image> c_imgs(items.size());
    std::vector<cm_sparse_pose> c_rough_poses(use_rough_poses ? items.size() : 0);
    std::vector<std::string> path_strs(items.size());
    if (use_rough_poses) {
        for (size_t i = 0; i < items.size(); ++i) {
            if (c_pose_valid[i]) {
                c_rough_poses[i] = rough_entries[i].pose;
                if (rough_entries[i].has_intrinsics) {
                    items[i].f = 0.5 * (rough_entries[i].fx * items[i].scale_x +
                                        rough_entries[i].fy * items[i].scale_y);
                }
            }
        }
    }
    if (shared_intrinsics) {
        std::map<std::string, std::vector<double>> f_groups;
        auto group_key_of = [&](const PrepItem& it) -> std::string {
            return multi_lens ? it.lens_group_key : (std::to_string(it.w) + "x" + std::to_string(it.h));
        };
        for (const auto& it : items) f_groups[group_key_of(it)].push_back(it.f);
        std::map<std::string, std::pair<uint32_t, double>> group_cal;
        uint32_t next_id = 1u;
        for (auto& [gk, fs_vec] : f_groups) {
            std::sort(fs_vec.begin(), fs_vec.end());
            group_cal[gk] = {next_id++, fs_vec[fs_vec.size() / 2u]};
        }
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& [cid, med_f] = group_cal.at(group_key_of(items[i]));
            path_strs[i] = items[i].used_path.string();
            c_imgs[i].path = path_strs[i].c_str();
            c_imgs[i].camera = make_camera(cid, model, items[i].w, items[i].h, med_f,
                                           0.5 * double(items[i].w), 0.5 * double(items[i].h));
        }
        std::printf("SFM_LENS_GROUPS count=%zu\n", group_cal.size());
        std::fflush(stdout);
    } else {
        for (size_t i = 0; i < items.size(); ++i) {
            path_strs[i] = items[i].used_path.string();
            c_imgs[i].path = path_strs[i].c_str();
            c_imgs[i].camera = make_camera(static_cast<uint32_t>(i + 1u), model, items[i].w, items[i].h,
                                           items[i].f, 0.5 * double(items[i].w), 0.5 * double(items[i].h));
        }
        std::printf("SFM_LENS_GROUPS count=%zu\n", items.size());
        std::fflush(stdout);
    }

    const size_t N = items.size();
    uint32_t overlap = std::clamp(req_overlap, 1u, static_cast<uint32_t>(std::min<size_t>(30u, N - 1u)));
    uint32_t stride = req_stride;
    if (matcher == "exhaustive" && (N * (N - 1u)) / 2u <= 8192u) {
        overlap = static_cast<uint32_t>(std::min<size_t>(30u, N - 1u));
        stride = 1u;
    } else {
        if (stride == 0u) stride = (N <= 48u) ? 4u : ((N <= 128u) ? 8u : 12u);
        while (count_make_pairs(N, overlap, stride) > 8192u && stride < 256u) {
            ++stride;
        }
        while (count_make_pairs(N, overlap, stride) > 8192u && overlap > 1u) {
            --overlap;
        }
        if (count_make_pairs(N, overlap, stride) > 8192u) {
            stride = 0u;
        }
    }

    cm_sparse_options opts = cm_sparse_default_options();
    opts.max_image_size = std::clamp(max_image_size, 128u, 1600u);
    opts.max_num_features = std::clamp(max_features, 128u, 8192u);
    opts.num_threads = std::clamp(threads, 1u, 4u);
    opts.sequential_overlap = overlap;
    opts.keyframe_stride = stride;
    opts.max_images = 256u;
    opts.max_num_pairs = 8192u;
    opts.max_runtime_seconds = 1800u;
    opts.matching_cache_bytes = 64ull * 1024ull * 1024ull;
    opts.minimum_registered_fraction = std::clamp(min_reg_frac, 0.1, 1.0);
    opts.refine_intrinsics = 1u;

    auto run_once = [&](const fs::path& dst_dir, const cm_sparse_options& run_opts,
                        cm_sparse_result& out_res, std::string& out_err) -> cm_sparse_status {
        char err_buf[1024] = {};
        cm_sparse_job* job = nullptr;
        cm_sparse_status jst = CM_SPARSE_INTERNAL_ERROR;
        if (use_rough_poses) {
            cm_sparse_rough_pose_options ropts = cm_sparse_default_rough_pose_options();
            ropts.refine_intrinsics = 1u;
            ropts.refine_principal_point = refine_pp ? 1u : 0u;
            ropts.ba_passes = 2u;
            ropts.max_ba_iterations = 50u;
            ropts.initial_max_reproj_error = 15.0;
            ropts.min_tri_angle_deg = 1.0;
            ropts.minimum_registered_fraction = std::clamp(min_reg_frac, 0.1, 1.0);
            if (valid_pose_count < c_imgs.size()) {
                jst = cm_sparse_job_create_with_partial_rough_poses(
                    c_imgs.data(), c_rough_poses.data(), c_pose_valid.data(), c_imgs.size(),
                    custom_pairs.empty() ? nullptr : custom_pairs.data(), custom_pairs.size(),
                    &run_opts, &ropts, dst_dir.c_str(), metallib_path.c_str(),
                    &job, err_buf, sizeof(err_buf));
            } else {
                jst = cm_sparse_job_create_with_rough_poses(
                    c_imgs.data(), c_rough_poses.data(), c_imgs.size(),
                    custom_pairs.empty() ? nullptr : custom_pairs.data(), custom_pairs.size(),
                    &run_opts, &ropts, dst_dir.c_str(), metallib_path.c_str(),
                    &job, err_buf, sizeof(err_buf));
            }
        } else if (!custom_pairs.empty()) {
            jst = cm_sparse_job_create_with_pairs(
                c_imgs.data(), c_imgs.size(),
                custom_pairs.data(), custom_pairs.size(),
                &run_opts, dst_dir.c_str(), metallib_path.c_str(),
                &job, err_buf, sizeof(err_buf));
        } else {
            jst = cm_sparse_job_create(
                c_imgs.data(), c_imgs.size(), &run_opts, dst_dir.c_str(), metallib_path.c_str(),
                &job, err_buf, sizeof(err_buf));
        }
        if (jst != CM_SPARSE_SUCCESS || !job) {
            out_err = err_buf;
            return jst == CM_SPARSE_SUCCESS ? CM_SPARSE_INTERNAL_ERROR : jst;
        }
        g_active_job.store(job, std::memory_order_relaxed);
        jst = cm_sparse_job_run(job, on_progress, nullptr, &out_res);
        out_err = cm_sparse_job_error(job) ? cm_sparse_job_error(job) : "";
        g_active_job.store(nullptr, std::memory_order_relaxed);
        cm_sparse_job_destroy(job);
        return jst;
    };

    cm_sparse_result res{};
    std::string run_err;
    cm_sparse_status st = run_once(out_p, opts, res, run_err);
    if (st == CM_SPARSE_CANCELLED) {
        std::cerr << "instantgs-sfm-metal: reconstruction cancelled\n";
        return 130;
    }

    // Automatic single retry with boosted overlap & features if registration failed or < 90%.
    const bool need_retry = pose_retry && !use_rough_poses && custom_pairs.empty() && N >= 4u &&
                            (st != CM_SPARSE_SUCCESS ||
                             (res.registered_images < res.input_images &&
                              double(res.registered_images) < 0.90 * double(res.input_images)));
    if (need_retry && !g_cancel_requested.load(std::memory_order_relaxed)) {
        cm_sparse_options retry_opts = opts;
        retry_opts.max_num_features = 8192u;
        retry_opts.sequential_overlap = std::min<uint32_t>(24u, static_cast<uint32_t>(N - 1u));
        retry_opts.keyframe_stride = (opts.keyframe_stride > 0u) ? std::max<uint32_t>(2u, opts.keyframe_stride / 2u) : 2u;
        while (count_make_pairs(N, retry_opts.sequential_overlap, retry_opts.keyframe_stride) > 8192u &&
               retry_opts.keyframe_stride < 256u) {
            ++retry_opts.keyframe_stride;
        }
        while (count_make_pairs(N, retry_opts.sequential_overlap, retry_opts.keyframe_stride) > 8192u &&
               retry_opts.sequential_overlap > 1u) {
            --retry_opts.sequential_overlap;
        }
        const fs::path retry_dir = out_p.parent_path() / (".igs_sfm_retry_" + std::to_string(getpid()));
        TempDirGuard retry_guard{retry_dir};
        std::printf("SFM_RETRY overlap=%u stride=%u features=%u\n",
                    retry_opts.sequential_overlap, retry_opts.keyframe_stride, retry_opts.max_num_features);
        std::fflush(stdout);
        cm_sparse_result rres{};
        std::string rerr;
        const cm_sparse_status rst = run_once(retry_dir, retry_opts, rres, rerr);
        if (rst == CM_SPARSE_CANCELLED) {
            std::cerr << "instantgs-sfm-metal: reconstruction cancelled\n";
            return 130;
        }
        const bool retry_better = (rst == CM_SPARSE_SUCCESS) &&
            (st != CM_SPARSE_SUCCESS ||
             rres.registered_images > res.registered_images ||
             (rres.registered_images == res.registered_images &&
              rres.mean_reprojection_error < res.mean_reprojection_error));
        if (retry_better) {
            std::error_code ec;
            fs::remove_all(out_p, ec);
            ec.clear();
            fs::rename(retry_dir, out_p, ec);
            if (!ec) {
                retry_guard.path.clear();
                res = rres;
                st = rst;
                run_err.clear();
            }
        }
    }

    if (st != CM_SPARSE_SUCCESS) {
        std::cerr << "instantgs-sfm-metal: reconstruction failed (" << int(st) << "): " << run_err << "\n";
        return (st == CM_SPARSE_CANCELLED) ? 130 : 1;
    }

    // Emit initial sparse snapshot before refinement.
    const fs::path sparse0 = out_p / "sparse" / "0";
    const fs::path out_imgs = out_p / "images";
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        std::cerr << "instantgs-sfm-metal: reconstruction cancelled\n";
        return 130;
    }
    emit_sfm_snapshot(sparse0, out_imgs);

    // Optional in-SfM (cx, cy) optimization + outlier pose retry loop.
    if (refine_pp || pose_retry) {
        std::printf("SFM_PROGRESS stage=refining completed=0 total=1\n");
        std::fflush(stdout);
        igs_metal::SfmRefineOptions ropts;
        ropts.refine_principal_point = refine_pp;
        ropts.per_image_principal_point = refine_pp_per_image;
        ropts.pose_retry = pose_retry;
        ropts.cancel_flag = &g_cancel_requested;
        const auto rr = igs_metal::refine_colmap_sparse_model(sparse0.string(), ropts);
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            std::cerr << "instantgs-sfm-metal: reconstruction cancelled\n";
            return 130;
        }
        std::printf("SFM_REFINE retried=%zu recovered=%zu pruned_obs=%zu retriangulated=%zu reproj_before=%.4f reproj_after=%.4f max_pp_shift=%.3f\n",
                    rr.retried_cameras, rr.recovered_cameras, rr.pruned_observations,
                    rr.retriangulated_points, rr.mean_reproj_before, rr.mean_reproj_after,
                    rr.max_pp_shift_px);
        std::printf("SFM_PROGRESS stage=refining completed=1 total=1\n");
        std::fflush(stdout);
        if (rr.ok && rr.modified) {
            res.mean_reprojection_error = rr.mean_reproj_after;
            res.points = rr.num_points;
            emit_sfm_snapshot(sparse0, out_imgs);
        }
    }

    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        std::cerr << "instantgs-sfm-metal: reconstruction cancelled\n";
        return 130;
    }

    if (!name_map_path.empty()) {
        @autoreleasepool {
            NSMutableDictionary* map = [NSMutableDictionary dictionaryWithCapacity:items.size()];
            for (const auto& it : items) {
                map[[NSString stringWithUTF8String:it.pub_name.c_str()]] = @{
                    @"orig_name": [NSString stringWithUTF8String:it.orig_path.filename().string().c_str()],
                    @"orig_stem": [NSString stringWithUTF8String:it.orig_path.stem().string().c_str()],
                    @"orig_path": [NSString stringWithUTF8String:it.orig_path.string().c_str()],
                };
            }
            NSData* data = [NSJSONSerialization dataWithJSONObject:map
                                                           options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                             error:nil];
            const fs::path np(name_map_path);
            if (!np.parent_path().empty()) {
                std::error_code ec;
                fs::create_directories(np.parent_path(), ec);
            }
            if (data) {
                [data writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:name_map_path.c_str()]]
                      atomically:YES];
            }
        }
    }

    std::printf("SFM_RESULT registered=%u input=%u points=%llu reproj_px=%.4f elapsed=%.3f\n",
                res.registered_images, res.input_images,
                static_cast<unsigned long long>(res.points),
                res.mean_reprojection_error, res.elapsed_seconds);
    std::fflush(stdout);
    return 0;
}

int run_refine_arquickscan(
    const std::string& qs_dir_str,
    const std::string& out_dir_str,
    const std::string& metallib_path,
    uint32_t max_image_size,
    uint32_t max_features,
    uint32_t threads) {
    if (!fs::is_directory(qs_dir_str)) {
        std::cerr << "instantgs-sfm-metal: ARQuickScan directory not found: " << qs_dir_str << "\n";
        return 1;
    }
    const fs::path qs_dir = fs::canonical(qs_dir_str);
    const fs::path manifest_path = qs_dir / "ARQuickScan.json";
    if (!fs::is_regular_file(manifest_path)) {
        std::cerr << "instantgs-sfm-metal: ARQuickScan.json not found in " << qs_dir << "\n";
        return 1;
    }

    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:manifest_path.c_str()]]];
        if (!data) return 1;
        NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSArray* frames = [manifest isKindOfClass:[NSDictionary class]] ? manifest[@"frames"] : nil;
        if (![frames isKindOfClass:[NSArray class]] || frames.count < 3 || frames.count > 256) {
            std::cerr << "instantgs-sfm-metal: ARQuickScan requires 3..256 frames\n";
            return 2;
        }

        const fs::path out_p = fs::absolute(out_dir_str).lexically_normal();
        if (fs::exists(out_p)) {
            std::cerr << "instantgs-sfm-metal: output directory already exists: " << out_p << "\n";
            return 1;
        }
        const fs::path tmp_cs = out_p.parent_path() / (".igs_qs_ba_" + std::to_string(getpid()));
        TempDirGuard tg{tmp_cs};

        std::vector<cm_sparse_image> c_imgs(frames.count);
        std::vector<cm_sparse_pose> c_poses(frames.count);
        std::vector<std::string> path_strs(frames.count);

        for (NSUInteger i = 0; i < frames.count; ++i) {
            NSDictionary* f = frames[i];
            NSString* fn = f[@"imageFilename"];
            NSArray* K = f[@"intrinsics"];
            NSArray* T = f[@"cameraTransform"];
            const uint32_t w = [f[@"imageWidth"] unsignedIntValue];
            const uint32_t h = [f[@"imageHeight"] unsignedIntValue];
            if (!fn || K.count < 9 || T.count < 16 || w < 32u || h < 32u) {
                std::cerr << "instantgs-sfm-metal: invalid ARQuickScan frame " << i << "\n";
                return 1;
            }
            path_strs[i] = (qs_dir / [fn UTF8String]).string();
            c_imgs[i].path = path_strs[i].c_str();
            cm_sparse_camera cam{};
            cam.calibration_id = static_cast<uint32_t>(i + 1u);
            cam.model = CM_SPARSE_PINHOLE;
            cam.width = w;
            cam.height = h;
            cam.params[0] = [K[0] doubleValue];
            cam.params[1] = [K[4] doubleValue];
            cam.params[2] = [K[6] doubleValue];
            cam.params[3] = [K[7] doubleValue];
            c_imgs[i].camera = cam;

            double t_arkit[16]{};
            for (int k = 0; k < 16; ++k) t_arkit[k] = [T[k] doubleValue];
            arkit_toggle_opencv_pose_colmajor(t_arkit, c_poses[i].camera_to_world);
        }

        const size_t N = frames.count;
        uint32_t overlap = static_cast<uint32_t>(std::min<size_t>(10u, N - 1u));
        uint32_t stride = (N <= 48u) ? 4u : ((N <= 128u) ? 8u : 12u);
        while (count_make_pairs(N, overlap, stride) > 8192u && stride < 256u) ++stride;

        cm_sparse_options opts = cm_sparse_default_options();
        opts.max_image_size = std::clamp(max_image_size, 128u, 1600u);
        opts.max_num_features = std::clamp(max_features, 128u, 8192u);
        opts.num_threads = std::clamp(threads, 1u, 4u);
        opts.sequential_overlap = overlap;
        opts.keyframe_stride = stride;
        opts.max_images = 256u;
        opts.max_num_pairs = 8192u;
        opts.max_runtime_seconds = 1800u;
        opts.matching_cache_bytes = 64ull * 1024ull * 1024ull;
        opts.refine_intrinsics = 0u;

        cm_sparse_pose_refinement_options ropts = cm_sparse_default_pose_refinement_options();
        char err_buf[1024] = {};
        cm_sparse_job* job = nullptr;
        cm_sparse_status st = cm_sparse_job_create_with_poses(
            c_imgs.data(), c_poses.data(), c_imgs.size(), &opts, &ropts,
            tmp_cs.c_str(), metallib_path.c_str(), &job, err_buf, sizeof(err_buf));
        if (st != CM_SPARSE_SUCCESS || !job) {
            std::cerr << "instantgs-sfm-metal: refine create failed (" << int(st) << "): " << err_buf << "\n";
            return 1;
        }
        g_active_job.store(job, std::memory_order_relaxed);
        cm_sparse_result res{};
        st = cm_sparse_job_run(job, on_progress, nullptr, &res);
        std::vector<cm_sparse_pose> refined(frames.count);
        if (st == CM_SPARSE_SUCCESS) {
            st = cm_sparse_job_copy_refined_poses(job, refined.data(), refined.size());
        }
        const std::string run_err = cm_sparse_job_error(job) ? cm_sparse_job_error(job) : "";
        g_active_job.store(nullptr, std::memory_order_relaxed);
        cm_sparse_job_destroy(job);

        if (st != CM_SPARSE_SUCCESS) {
            std::cerr << "instantgs-sfm-metal: refine failed (" << int(st) << "): " << run_err << "\n";
            return (st == CM_SPARSE_CANCELLED) ? 130 : 1;
        }

        // Write refined ARQuickScan.json + symlinks to original images & depth/confidence bins.
        fs::create_directories(out_p);
        NSMutableDictionary* new_manifest = [manifest mutableCopy];
        NSMutableArray* new_frames = [NSMutableArray arrayWithCapacity:frames.count];
        for (NSUInteger i = 0; i < frames.count; ++i) {
            NSMutableDictionary* nf = [frames[i] mutableCopy];
            double t_arkit[16]{};
            arkit_toggle_opencv_pose_colmajor(refined[i].camera_to_world, t_arkit);
            NSMutableArray* t_arr = [NSMutableArray arrayWithCapacity:16];
            for (int k = 0; k < 16; ++k) [t_arr addObject:@(t_arkit[k])];
            if (!nf[@"captureTransform"] && nf[@"cameraTransform"]) {
                nf[@"captureTransform"] = nf[@"cameraTransform"];
            }
            nf[@"cameraTransform"] = t_arr;
            [new_frames addObject:nf];

            for (NSString* key in @[@"imageFilename", @"depthFilename", @"confidenceFilename",
                                    @"smoothedDepthFilename", @"smoothedConfidenceFilename"]) {
                NSString* fn = nf[key];
                if (![fn isKindOfClass:[NSString class]] || fn.length == 0) continue;
                fs::path src = qs_dir / [fn UTF8String];
                fs::path dst = out_p / [fn UTF8String];
                if (!fs::is_regular_file(src)) continue;
                if (fs::exists(dst)) continue;
                std::error_code ec;
                if (!dst.parent_path().empty()) {
                    fs::create_directories(dst.parent_path(), ec);
                    if (ec) {
                        std::cerr << "instantgs-sfm-metal: failed creating directory "
                                  << dst.parent_path() << ": " << ec.message() << "\n";
                        return 1;
                    }
                }
                fs::create_symlink(src, dst, ec);
                if (ec) {
                    ec.clear();
                    fs::copy_file(src, dst, ec);
                    if (ec) {
                        std::cerr << "instantgs-sfm-metal: failed staging asset "
                                  << dst << ": " << ec.message() << "\n";
                        return 1;
                    }
                }
            }
        }
        new_manifest[@"frames"] = new_frames;
        NSData* out_data = [NSJSONSerialization dataWithJSONObject:new_manifest
                                                           options:NSJSONWritingPrettyPrinted
                                                             error:nil];
        if (!out_data || ![out_data writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:(out_p / "ARQuickScan.json").c_str()]] atomically:YES]) {
            std::cerr << "instantgs-sfm-metal: failed writing refined ARQuickScan.json\n";
            return 1;
        }
        std::printf("SFM_RESULT registered=%u input=%u points=%llu reproj_px=%.4f elapsed=%.3f\n",
                    res.registered_images, res.input_images,
                    static_cast<unsigned long long>(res.points),
                    res.mean_reprojection_error, res.elapsed_seconds);
        std::fflush(stdout);
        return 0;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::string images_dir, out_dir, metallib_arg, name_map_path, plinth_meta_path, refine_qs_dir;
    std::string pairs_file_path, rough_poses_path;
    std::string camera_model = "SIMPLE_RADIAL";
    std::string matcher = "auto";
    bool shared_intrinsics = true;
    bool multi_lens = true;
    bool refine_pp = true;
    bool refine_pp_per_image = false;
    bool pose_retry = true;
    uint32_t max_image_size = 1600u;
    uint32_t max_features = 8192u;
    uint32_t overlap = 12u;
    uint32_t stride = 0u;
    double min_reg_frac = 0.5;
    uint32_t threads = 4u;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (++i >= argc) {
                std::cerr << "instantgs-sfm-metal: missing value for " << a << "\n";
                std::exit(1);
            }
            return argv[i];
        };
        if (a == "--images") images_dir = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--metallib") metallib_arg = next();
        else if (a == "--name-map") name_map_path = next();
        else if (a == "--plinth-meta") plinth_meta_path = next();
        else if (a == "--pairs-file") pairs_file_path = next();
        else if (a == "--rough-poses") rough_poses_path = next();
        else if (a == "--camera-model") camera_model = next();
        else if (a == "--matcher") matcher = next();
        else if (a == "--shared-intrinsics") shared_intrinsics = (std::stoi(next()) != 0);
        else if (a == "--multi-lens") multi_lens = (std::stoi(next()) != 0);
        else if (a == "--refine-pp") refine_pp = (std::stoi(next()) != 0);
        else if (a == "--refine-pp-per-image") refine_pp_per_image = (std::stoi(next()) != 0);
        else if (a == "--pose-retry") pose_retry = (std::stoi(next()) != 0);
        else if (a == "--max-image-size") max_image_size = static_cast<uint32_t>(std::max(128, std::stoi(next())));
        else if (a == "--max-features") max_features = static_cast<uint32_t>(std::max(128, std::stoi(next())));
        else if (a == "--overlap") overlap = static_cast<uint32_t>(std::max(1, std::stoi(next())));
        else if (a == "--keyframe-stride") stride = static_cast<uint32_t>(std::max(0, std::stoi(next())));
        else if (a == "--min-reg-frac") min_reg_frac = std::stod(next());
        else if (a == "--threads") threads = static_cast<uint32_t>(std::max(1, std::stoi(next())));
        else if (a == "--refine-arquickscan") refine_qs_dir = next();
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage:\n"
                      << "  instantgs-sfm-metal --images <dir> --out <dir> [options]\n"
                      << "  instantgs-sfm-metal --refine-arquickscan <dir> --out <dir> [options]\n";
            return 0;
        }
    }

    const std::string metallib = find_metallib(metallib_arg);
    if (metallib.empty()) {
        std::cerr << "instantgs-sfm-metal: could not locate sift.metallib (pass --metallib)\n";
        return 1;
    }

    if (!refine_qs_dir.empty()) {
        if (out_dir.empty()) {
            std::cerr << "instantgs-sfm-metal: --out is required\n";
            return 1;
        }
        return run_refine_arquickscan(refine_qs_dir, out_dir, metallib, max_image_size, max_features, threads);
    }
    if (images_dir.empty() || out_dir.empty()) {
        std::cerr << "instantgs-sfm-metal: --images and --out are required\n";
        return 1;
    }
    return run_sparse_reconstruct(
        images_dir, out_dir, metallib, name_map_path, plinth_meta_path,
        pairs_file_path, rough_poses_path, matcher,
        parse_camera_model(camera_model), shared_intrinsics, multi_lens,
        refine_pp, refine_pp_per_image, pose_retry,
        max_image_size, max_features, overlap, stride, min_reg_frac, threads);
}
