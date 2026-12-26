#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/runtime/metal_context.h"

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::vector<fs::path> collect_truck_images(size_t max_count) {
    const fs::path src = fs::current_path() / "build" / "datasets" / "truck" / "images";
    if (!fs::is_directory(src)) return {};
    std::vector<fs::path> all;
    for (const auto& e : fs::directory_iterator(src)) {
        if (!e.is_regular_file()) continue;
        const std::string ext = e.path().extension().string();
        if (ext == ".jpg" || ext == ".JPG" || ext == ".jpeg" || ext == ".png") {
            all.push_back(e.path());
        }
    }
    std::sort(all.begin(), all.end());
    if (all.size() > max_count) all.resize(max_count);
    return all;
}

void write_depth_tiff_u16_mm(const fs::path& path, uint32_t w, uint32_t h, uint16_t mm_val) {
    std::vector<uint16_t> mm(size_t(w) * h, mm_val);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef gc = CGBitmapContextCreate(
        mm.data(), w, h, 16, w * 2u, cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNone) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder16Little));
    CGColorSpaceRelease(cs);
    check(gc != nullptr, "tiff ctx");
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

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

}  // namespace

int main() {
    @autoreleasepool {
        const fs::path tmp = fs::temp_directory_path() / "instantgs_wave20_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);

        try {
            const fs::path sfm_bin = fs::current_path() / "build" / "instantgs-sfm-metal";
            const fs::path py_bin = fs::current_path() / "build" / "venv" / "bin" / "python";
            const fs::path c2s = fs::current_path() / "metal" / "scripts" / "capture_to_splat.py";
            const fs::path colmap_metal_bin = "/Users/markus/GIT/colmap-metal/build-mac/mvs-ON/src/colmap/exe/colmap";

            const auto truck_imgs = collect_truck_images(12);
            check(fs::is_regular_file(sfm_bin), "build/instantgs-sfm-metal must be built");
            if (truck_imgs.size() < 12) {
                std::printf("SKIP: build/datasets/truck/images not available (%zu found)\n", truck_imgs.size());
                return 0;
            }

            // Copy 12 real sequential truck images into a clean unposed directory.
            const fs::path img_dir = tmp / "truck12";
            fs::create_directories(img_dir);
            for (const auto& p : truck_imgs) {
                fs::create_symlink(p, img_dir / p.filename());
            }

            // --- Test 1: Built-in ColmapSparse Metal SfM on 12 real truck images ---
            std::printf("[1/4] Testing built-in instantgs-sfm-metal (ColmapSparse) on 12 real truck images...\n");
            const fs::path cs_out = tmp / "cs_out";
            const fs::path name_map = tmp / "name_map.json";
            const auto t0 = std::chrono::steady_clock::now();
            const std::string cmd1 = "\"" + sfm_bin.string() + "\" --images \"" + img_dir.string() +
                                     "\" --out \"" + cs_out.string() + "\" --name-map \"" + name_map.string() +
                                     "\" --camera-model SIMPLE_RADIAL --max-image-size 1200 --min-reg-frac 0.5";
            check(run_cmd(cmd1) == 0, "instantgs-sfm-metal run failed");
            const double cs_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            check(fs::is_regular_file(cs_out / "sparse" / "0" / "cameras.bin"), "cameras.bin created");
            check(fs::is_regular_file(cs_out / "sparse" / "0" / "images.bin"), "images.bin created");
            check(fs::is_regular_file(cs_out / "sparse" / "0" / "points3D.bin"), "points3D.bin created");
            check(fs::is_regular_file(name_map), "name_map.json created");

            NSData* nmd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:name_map.c_str()]];
            NSDictionary* nmo = [NSJSONSerialization JSONObjectWithData:nmd options:0 error:nil];
            check(nmo.count == 12, "name_map.json has 12 entries");
            check(nmo[@"000001.jpg"] != nil, "name_map maps 000001.jpg");

            igs_metal::MetalContext ctx;
            igs_metal::SceneLoadOptions lo{};
            lo.resolution = 2;
            auto scene = igs_metal::load_scene(ctx, cs_out.string(), lo);
            const size_t npts = scene.points_xyz.size() / 3u;
            std::printf("  PASS: ColmapSparse-Metal registered %zu/12 views, %zu pts in %.2fs\n",
                        scene.train_views.size(), npts, cs_s);
            check(scene.train_views.size() >= 10u, "expected >= 10/12 registered views");
            check(npts > 500u, "expected > 500 sparse points");

            // --- Test 2: capture_to_splat.py --prepare-only --pose-backend colmap-sparse + Plinth sidecars ---
            std::printf("[2/4] Testing capture_to_splat.py colmap-sparse + Plinth gravity/depth remapping...\n");
            const fs::path plinth_dir = tmp / "plinth_truck12";
            fs::create_directories(plinth_dir);
            for (const auto& p : truck_imgs) {
                fs::create_symlink(p, plinth_dir / p.filename());
                const std::string stem = p.stem().string();
                std::ofstream gf(plinth_dir / (stem + "_gravity.TXT"));
                gf << "-1.0, 0.0, 0.0\n";
                write_depth_tiff_u16_mm(plinth_dir / (stem + "_depth.TIF"), 64, 48, 2500u);
            }
            const fs::path c2s_out = tmp / "c2s_cs_out";
            const std::string cmd2 = "\"" + py_bin.string() + "\" \"" + c2s.string() + "\" \"" +
                                     plinth_dir.string() + "\" -o \"" + c2s_out.string() +
                                     "\" --prepare-only --pose-backend colmap-sparse --mono-depth off --camera-model SIMPLE_RADIAL";
            check(run_cmd(cmd2) == 0, "capture_to_splat colmap-sparse failed");
            const fs::path prep_json = c2s_out / "_prepared_dataset.json";
            check(fs::is_regular_file(prep_json), "_prepared_dataset.json created");
            NSData* pjd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:prep_json.c_str()]];
            NSDictionary* pjo = [NSJSONSerialization JSONObjectWithData:pjd options:0 error:nil];
            check([pjo[@"has_gravity"] boolValue], "_prepared_dataset has_gravity == true");
            const std::string ds_dir = [pjo[@"dataset_dir"] UTF8String];
            check(fs::is_regular_file(fs::path(ds_dir) / "gravity.json"), "gravity.json written");
            check(fs::is_regular_file(fs::path(ds_dir) / "depths" / "000001.npy"), "remapped depths/000001.npy exists");
            std::string dm = [pjo[@"depth_mode"] isKindOfClass:[NSString class]] ? [pjo[@"depth_mode"] UTF8String] : "";
            std::printf("  PASS: capture_to_splat colmap-sparse kind=%s depth_mode=%s gravity=yes\n",
                        [pjo[@"capture_kind"] UTF8String], dm.c_str());

            // --- Test 3: Desktop colmap-metal CLI (Metal SIFT + global_mapper) ---
            std::printf("[3/4] Testing desktop colmap-metal CLI (global_mapper)...\n");
            if (fs::is_regular_file(colmap_metal_bin)) {
                const fs::path cm_out = tmp / "c2s_cm_out";
                const auto t1 = std::chrono::steady_clock::now();
                const std::string cmd3 = "\"" + py_bin.string() + "\" \"" + c2s.string() + "\" \"" +
                                         img_dir.string() + "\" -o \"" + cm_out.string() +
                                         "\" --prepare-only --pose-backend colmap-metal --colmap-bin \"" +
                                         colmap_metal_bin.string() + "\" --mono-depth off --camera-model SIMPLE_RADIAL";
                check(run_cmd(cmd3) == 0, "capture_to_splat colmap-metal failed");
                const double cm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                NSData* cmjd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(cm_out / "_prepared_dataset.json").c_str()]];
                NSDictionary* cmjo = [NSJSONSerialization JSONObjectWithData:cmjd options:0 error:nil];
                const std::string kind = [cmjo[@"capture_kind"] UTF8String];
                std::printf("  PASS: %s registered %ld/12 views in %.2fs (vs ColmapSparse %.2fs)\n",
                            kind.c_str(), (long)[cmjo[@"registered_views"] integerValue], cm_s, cs_s);
                check(kind.find("COLMAP-Metal-Global") != std::string::npos, "expected COLMAP-Metal-Global backend");
                check([cmjo[@"registered_views"] integerValue] >= 10, "expected >= 10/12 views from global_mapper");
            } else {
                std::printf("  SKIP: local colmap-metal binary not found\n");
            }

            // --- Test 4: CLI help & error guards ---
            std::printf("[4/4] Testing instantgs-sfm-metal CLI guards...\n");
            check(run_cmd("\"" + sfm_bin.string() + "\" --help > /dev/null") == 0, "--help exit 0");
            check(run_cmd("\"" + sfm_bin.string() + "\" --refine-arquickscan \"" + (tmp / "missing").string() +
                          "\" --out \"" + (tmp / "ref_out").string() + "\" 2>/dev/null") != 0,
                  "missing ARQuickScan fails cleanly");
            std::printf("  PASS: CLI guards OK.\n");

            fs::remove_all(tmp, ec);
            std::printf("\nAll Wave 20 tests PASSED!\n");
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "FAIL: exception: " << e.what() << "\n";
            fs::remove_all(tmp, ec);
            return 1;
        }
    }
}
