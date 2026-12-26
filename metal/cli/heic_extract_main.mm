#import <Foundation/Foundation.h>

#include "metal/cli/heic_capture.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_supported_img_ext(const std::string& ext) {
    return ext == ".heic" || ext == ".heif" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".png" || ext == ".webp" || ext == ".tif" || ext == ".tiff";
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

NSDictionary* meta_to_dict(const igs_metal::HeicCaptureMeta& m, NSString* stem, NSString* imageName, NSString* depthName) {
    NSMutableDictionary* d = [NSMutableDictionary dictionary];
    if (stem) d[@"stem"] = stem;
    if (imageName) d[@"image_name"] = imageName;
    d[@"raw_width"] = @(m.raw_width);
    d[@"raw_height"] = @(m.raw_height);
    d[@"width"] = @(m.oriented_width);
    d[@"height"] = @(m.oriented_height);
    d[@"exif_orientation"] = @(m.exif_orientation);
    d[@"has_depth"] = @(m.has_depth);
    d[@"is_metric_depth"] = @(m.depth_is_metric);
    d[@"is_disparity"] = @(m.depth_is_disparity);
    d[@"depth_width"] = @(m.depth_width);
    d[@"depth_height"] = @(m.depth_height);
    if (depthName && m.has_depth) d[@"depth_name"] = depthName;
    d[@"has_gravity"] = @(m.has_gravity);
    if (m.has_gravity) {
        d[@"gravity_dev"] = @[@(m.gravity_dev[0]), @(m.gravity_dev[1]), @(m.gravity_dev[2])];
        d[@"gravity_cam"] = @[@(m.gravity_cam[0]), @(m.gravity_cam[1]), @(m.gravity_cam[2])];
    }
    if (m.focal_px > 0.0) d[@"focal_px"] = @(m.focal_px);
    if (!m.camera_make.empty()) d[@"camera_make"] = [NSString stringWithUTF8String:m.camera_make.c_str()];
    if (!m.camera_model.empty()) d[@"camera_model"] = [NSString stringWithUTF8String:m.camera_model.c_str()];
    if (!m.lens_model.empty()) d[@"lens_model"] = [NSString stringWithUTF8String:m.lens_model.c_str()];
    if (m.focal_length_mm > 0.0) d[@"focal_length_mm"] = @(m.focal_length_mm);
    if (m.focal_length_35mm > 0.0) d[@"focal_length_35mm"] = @(m.focal_length_35mm);
    if (!m.lens_group_key.empty()) d[@"lens_group_key"] = [NSString stringWithUTF8String:m.lens_group_key.c_str()];
    if (m.has_exposure) {
        d[@"has_exposure"] = @YES;
        d[@"exposure_time"] = @(m.exposure_time);
        d[@"f_number"] = @(m.f_number);
        d[@"iso"] = @(m.iso);
        d[@"ev100"] = @(m.ev100);
    }
    return d;
}

bool write_json(const std::string& path, id obj) {
    NSError* err = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:obj
                                                   options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                     error:&err];
    if (!data || err) return false;
    if (path.empty()) {
        std::string s(reinterpret_cast<const char*>(data.bytes), data.length);
        std::cout << s << "\n";
        return true;
    }
    const fs::path p(path);
    if (!p.parent_path().empty()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    return [data writeToURL:url atomically:YES];
}

int run_probe(const std::string& target) {
    const fs::path p(target);
    if (!fs::exists(p)) {
        std::cerr << "instantgs-heic-extract: path not found: " << target << "\n";
        return 1;
    }
    std::vector<fs::path> files;
    if (fs::is_regular_file(p)) {
        files.push_back(p);
    } else if (fs::is_directory(p)) {
        const fs::path search = fs::is_directory(p / "images") ? (p / "images") : p;
        for (const auto& e : fs::directory_iterator(search)) {
            if (!e.is_regular_file()) continue;
            const std::string fn = e.path().filename().string();
            if (!fn.empty() && fn[0] == '.') continue;
            if (igs_metal::is_plinth_sidecar_depth_file(fn)) continue;
            if (is_supported_img_ext(to_lower(e.path().extension().string()))) {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
    }

    size_t depth_count = 0, metric_count = 0, gravity_count = 0;
    NSMutableArray* items = [NSMutableArray arrayWithCapacity:files.size()];
    for (const auto& fp : files) {
        @autoreleasepool {
            const auto m = igs_metal::probe_heic_capture(fp.string());
            if (m.has_depth) ++depth_count;
            if (m.depth_is_metric) ++metric_count;
            if (m.has_gravity) ++gravity_count;
            [items addObject:meta_to_dict(
                m,
                [NSString stringWithUTF8String:fp.stem().string().c_str()],
                [NSString stringWithUTF8String:fp.filename().string().c_str()],
                nil)];
        }
    }
    NSDictionary* out = @{
        @"image_count": @(files.size()),
        @"has_depth": @(depth_count > 0),
        @"has_metric_depth": @(metric_count > 0),
        @"has_gravity": @(gravity_count > 0),
        @"depth_count": @(depth_count),
        @"metric_depth_count": @(metric_count),
        @"gravity_count": @(gravity_count),
        @"files": items,
    };
    return write_json("", out) ? 0 : 1;
}

int run_batch(const std::string& manifest_path, const std::string& out_meta_path, int quality) {
    NSURL* murl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:manifest_path.c_str()]];
    NSData* mdata = [NSData dataWithContentsOfURL:murl];
    if (!mdata) {
        std::cerr << "instantgs-heic-extract: failed to read manifest: " << manifest_path << "\n";
        return 1;
    }
    NSError* err = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
    if (![parsed isKindOfClass:[NSArray class]] || err) {
        std::cerr << "instantgs-heic-extract: manifest must be a JSON array\n";
        return 1;
    }
    NSArray* entries = (NSArray*)parsed;
    NSMutableDictionary* by_stem = [NSMutableDictionary dictionary];
    NSMutableDictionary* by_name = [NSMutableDictionary dictionary];
    size_t ok_count = 0, depth_count = 0, metric_count = 0, gravity_count = 0;

    for (id obj in entries) {
        @autoreleasepool {
            if (![obj isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary* e = (NSDictionary*)obj;
            NSString* srcNS = e[@"src"];
            NSString* dstImgNS = e[@"dst_image"];
            NSString* dstDepNS = e[@"dst_depth"];
            NSString* stemNS = e[@"stem"];
            if (![srcNS isKindOfClass:[NSString class]]) continue;

            const std::string src = [srcNS UTF8String];
            const std::string dst_img = [dstImgNS isKindOfClass:[NSString class]] ? [dstImgNS UTF8String] : "";
            const std::string dst_dep = [dstDepNS isKindOfClass:[NSString class]] ? [dstDepNS UTF8String] : "";
            const bool copy_raw = [e[@"skip_image_write"] boolValue];

            igs_metal::HeicCaptureMeta m{};
            bool ok = false;
            if (copy_raw) {
                m = igs_metal::probe_heic_capture(src);
                // Symlinked JPEG/PNG stays in raw (unrotated) sensor layout when decoded by ImageIO/COLMAP,
                // so keep extracted depth, dimensions, and camera gravity in the exact same raw raster frame.
                if (m.exif_orientation != 1) {
                    m.oriented_width = m.raw_width;
                    m.oriented_height = m.raw_height;
                    if (m.has_gravity) {
                        m.gravity_cam = igs_metal::device_gravity_to_opencv_camera(m.gravity_dev, 1);
                    }
                }
                ok = true;
                if (!dst_dep.empty() && m.has_depth) {
                    uint32_t dw = 0u, dh = 0u;
                    std::vector<float> df32;
                    bool is_metric = false, is_disp = false;
                    if (igs_metal::extract_heic_depth_f32(src, /*apply_exif_orientation=*/false, dw, dh, df32, &is_metric, &is_disp) &&
                        igs_metal::write_npy_f32(dst_dep, df32.data(), dw, dh)) {
                        m.depth_width = dw;
                        m.depth_height = dh;
                        m.depth_is_metric = is_metric;
                        m.depth_is_disparity = is_disp;
                    } else {
                        m.has_depth = false;
                        m.depth_is_metric = false;
                    }
                }
            } else {
                ok = igs_metal::export_oriented_jpeg_and_depth(src, dst_img, dst_dep, m, quality);
            }
            if (!ok) {
                std::cerr << "instantgs-heic-extract: failed processing " << src << "\n";
                return 1;
            }
            ++ok_count;
            if (m.has_depth) ++depth_count;
            if (m.depth_is_metric) ++metric_count;
            if (m.has_gravity) ++gravity_count;

            NSString* finalStem = [stemNS isKindOfClass:[NSString class]]
                ? stemNS
                : [NSString stringWithUTF8String:fs::path(src).stem().string().c_str()];
            NSString* imgName = !dst_img.empty()
                ? [NSString stringWithUTF8String:fs::path(dst_img).filename().string().c_str()]
                : [NSString stringWithUTF8String:fs::path(src).filename().string().c_str()];
            NSString* depName = (!dst_dep.empty() && m.has_depth)
                ? [NSString stringWithUTF8String:fs::path(dst_dep).filename().string().c_str()]
                : nil;
            NSDictionary* entry = meta_to_dict(m, finalStem, imgName, depName);
            by_stem[finalStem] = entry;
            by_name[imgName] = entry;
        }
    }

    NSDictionary* out = @{
        @"image_count": @(ok_count),
        @"has_depth": @(depth_count > 0),
        @"has_metric_depth": @(metric_count > 0),
        @"has_gravity": @(gravity_count > 0),
        @"depth_count": @(depth_count),
        @"metric_depth_count": @(metric_count),
        @"gravity_count": @(gravity_count),
        @"by_stem": by_stem,
        @"by_name": by_name,
    };
    if (!write_json(out_meta_path, out)) {
        std::cerr << "instantgs-heic-extract: failed to write output metadata: " << out_meta_path << "\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string probe_path, manifest_path, out_meta_path;
        int quality = 95;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> const char* {
                if (++i >= argc) {
                    std::cerr << "instantgs-heic-extract: missing value for " << a << "\n";
                    std::exit(1);
                }
                return argv[i];
            };
            if (a == "--probe") {
                probe_path = next();
            } else if (a == "--batch-manifest") {
                manifest_path = next();
            } else if (a == "--out-meta") {
                out_meta_path = next();
            } else if (a == "--quality") {
                quality = std::clamp(std::stoi(next()), 50, 100);
            } else if (a == "-h" || a == "--help") {
                std::cout << "Usage:\n"
                          << "  instantgs-heic-extract --probe <file_or_dir>\n"
                          << "  instantgs-heic-extract --batch-manifest <manifest.json> --out-meta <plinth_meta.json> [--quality 95]\n";
                return 0;
            }
        }
        if (!probe_path.empty()) return run_probe(probe_path);
        if (!manifest_path.empty()) return run_batch(manifest_path, out_meta_path, quality);
        std::cerr << "instantgs-heic-extract: specify --probe or --batch-manifest\n";
        return 1;
    }
}
