#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <mach-o/dyld.h>

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include "imgui.h"
#include "imgui_internal.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_metal.h"

#include "camera.h"
#include "model.h"
#include "metal/cli/colmap_loader.h"
#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/common/sh_rest_codes.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/live_train_session.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

// Lightweight Apple Event open-file queue for double-clicking files into InstantGS.app.
static std::vector<std::string> g_apple_event_open_paths;

@interface InstantGSOpenHandler : NSObject
- (void)handleOpenDocumentsEvent:(NSAppleEventDescriptor*)event withReplyEvent:(NSAppleEventDescriptor*)reply;
@end

@implementation InstantGSOpenHandler
- (void)handleOpenDocumentsEvent:(NSAppleEventDescriptor*)event withReplyEvent:(NSAppleEventDescriptor*)reply {
    (void)reply;
    NSAppleEventDescriptor* list = [event paramDescriptorForKeyword:keyDirectObject];
    if (!list) return;
    const NSInteger count = [list numberOfItems];
    if (count == 0) {
        NSString* p = [[list fileURLValue] path];
        if (p) g_apple_event_open_paths.emplace_back([p UTF8String]);
        return;
    }
    for (NSInteger i = 1; i <= count; ++i) {
        NSAppleEventDescriptor* item = [list descriptorAtIndex:i];
        NSString* p = [[item fileURLValue] path];
        if (p) g_apple_event_open_paths.emplace_back([p UTF8String]);
    }
}
@end

namespace {

constexpr const char* kUsage =
    "instantgs-viewer [-m MODEL_OR_FILE | FILE] [--iteration N] [--headless-png PATH] [--width W] [--height H] "
    "[--mode splats|depth|points|ellipsoids] [--cameras] [--scale S] [--min-opacity A] [--max-scale S] "
    "[--exposure EV] [--gamma G] [--upscale F] [--upscale_mode spatial|temporal] [--keyframes PATH.json] "
    "[--fp16|--no-fp16]\n"
    "  FILE may be a model directory, .sog (v2/v3), SOG meta.json, .spz, .splat, or standalone .ply\n"
    "  Export: [--export-frames DIR] [--export-video PATH.mp4] [--num-frames N] [--video-fps F] [--keyframes PATH.json]\n"
    "Live training: instantgs-viewer --train -s SOURCE_PATH [-m OUT_MODEL] [-i images] [-r RES] "
    "[--iterations N] [--steps-per-frame K] [--split-gt RATIO] [--eval] [--white_background] "
    "[--progressive|--no_progressive] [--fp32_sh_moments] "
    "[--masks DIR|none] [--alpha_masks] [--invert_masks] [--no_undistort] "
    "[--appearance] [--bilagrid] [--bilagrid_lr F] [--bilagrid_tv F] "
    "[--2dgs] [--lambda_normal F] [--normal_from_iter N] [--lambda_distort F] [--distort_from_iter N] "
    "[--mcmc] [--mcmc_cap N] [--mcmc_noise_lr F] [--mcmc_grad_weight F] "
    "[--lambda_opacity_reg F] [--low_vram]";

enum class ViewMode { Splats, Depth, Points, Ellipsoids };
enum class CameraMode { Free, Follow };
enum class UpscaleMode { Spatial = 0, Temporal = 1 };
enum class UiAction {
    None, ToggleCamera, TogglePause, Snap, Previous, Next, Jump,
    ToggleTrainPause, TrainSingleStep, SaveCheckpoint, SaveSpz, SaveSog, SaveSplat,
    CycleStepsPerFrame, ToggleSplitGT, ToggleShMode,
    AddKeyframe, ClearKeyframes, PlayKeyframes, SaveKeyframes, ExportKeyframeVideo,
    OpenFileDialog,
    ToggleEditPanel, EditUndo, EditRedo, EditResetCrop, EditCropInside, EditCropOutside,
    EditAutoLevel, EditRecenter, EditScaleHalf, EditScaleDouble,
    EditExportSog, EditExportSpz, EditExportSplat, EditExportPly,
    ToggleFp16Layout, HandOffLiveToEdit, ExportMeshUsdz, ExportMeshGlb
};

struct PanelState {
    CameraMode camera = CameraMode::Free;
    ViewMode mode = ViewMode::Splats;
    bool hidden = false;
    bool expanded = true;
    bool help = false;
    bool show_cameras = false;
    bool points_available = false;
    bool paused = false;
    size_t camera_index = 0;
    size_t camera_count = 0;
    float scale = 1.0f;
    bool resetting_scale = false;
    double fps = 0.0;
    double frame_ms = 0.0;
    uint32_t pairs = 0;
    int64_t gaussians = 0;
    // Live training state.
    bool live_training = false;
    bool train_paused = false;
    bool train_finished = false;
    uint32_t train_iter = 0;
    uint32_t train_max_iters = 0;
    uint32_t train_sh_deg = 0;
    uint32_t steps_per_frame = 2;
    float train_loss = 0.0f;
    float train_psnr = 0.0f;
    double train_elapsed_s = 0.0;
    std::vector<float> loss_history;
    std::vector<float> psnr_history;
    std::string save_status;
    // Split-screen GT comparison.
    bool split_available = false;
    bool split_gt = false;
    float split_x = 0.5f;
    // SH precision mode, compact FP16 layout, VRAM readout & inspection filters.
    double vram_mb = 0.0;
    bool sh_is_float = false;
    bool sh_toggle_available = false;
    bool compact_fp16 = false;
    bool fp16_toggle_available = false;
    float min_opacity = 0.0f;
    float max_scale = 0.0f;
    bool resetting_min_op = false;
    bool resetting_max_sc = false;
    // Tone controls (exposure EV & gamma).
    float exposure_ev = 0.0f;
    float gamma = 1.0f;
    bool resetting_exp = false;
    bool resetting_gamma = false;
    // 2D Mip/EWA anti-aliasing filter variance & MetalFX spatial/temporal upscaling.
    float filter_2d_var = 0.1f;
    float upscale = 1.0f;
    UpscaleMode upscale_mode = UpscaleMode::Spatial;
    // Camera keyframe editor.
    size_t keyframe_count = 0;
    bool playing_keyframes = false;
    // Welcome screen (when launched with no scene).
    bool welcome_mode = false;
    // Interactive scene cleanup & editing (view mode).
    bool edit_open = false;
    bool edit_available = false;
    bool edit_crop_enabled = false;
    bool edit_crop_sphere = false;
    bool edit_brush_mode = false;
    float edit_brush_radius = 36.0f;
    float edit_scene_min[3] = {-1.0f, -1.0f, -1.0f};
    float edit_scene_max[3] = {1.0f, 1.0f, 1.0f};
    float edit_box_min[3] = {-1.0f, -1.0f, -1.0f};
    float edit_box_max[3] = {1.0f, 1.0f, 1.0f};
    size_t edit_alive_count = 0;
    size_t edit_total_count = 0;
    size_t edit_undo_count = 0;
    size_t edit_redo_count = 0;
};

struct OverlayFonts {
    ImFont* regular = nullptr;
    ImFont* semibold = nullptr;
};

std::filesystem::path executable_dir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) return std::filesystem::current_path();
    return std::filesystem::weakly_canonical(path.c_str()).parent_path();
}

std::string grouped(int64_t value) {
    auto text = std::to_string(value);
    for (size_t i = text.size(); i > 3; i -= 3) text.insert(i - 3, ",");
    return text;
}

const char* mode_name(ViewMode mode) {
    switch (mode) {
        case ViewMode::Depth: return "Depth";
        case ViewMode::Points: return "Initial Points";
        case ViewMode::Ellipsoids: return "Ellipsoids";
        default: return "Splats";
    }
}

void write_png_rgba8(const std::string& path, int width, int height, const uint8_t* rgba, size_t row_bytes) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, rgba, row_bytes * height, nullptr);
    CGImageRef image = CGImageCreate(
        width, height, 8, 32, row_bytes, cs,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast),
        provider, nullptr, false, kCGRenderingIntentDefault);
    CFURLRef url = (__bridge_retained CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(
        url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    if (!dest) {
        CFRelease(url);
        CGImageRelease(image);
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        throw std::runtime_error("Failed to create PNG destination: " + path);
    }
    CGImageDestinationAddImage(dest, image, nullptr);
    const bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CFRelease(url);
    CGImageRelease(image);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    if (!ok) throw std::runtime_error("Failed to write PNG: " + path);
}

id<MTLTexture> upload_gt_texture(
    id<MTLDevice> dev,
    igs_metal::MetalContext& ctx,
    igs_metal::ViewImageCache* cache,
    const igs_metal::ColmapView& view) {
    const uint32_t W = view.width;
    const uint32_t H = view.height;
    if (W == 0u || H == 0u) return nil;
    const igs_metal::MetalBuffer* img_p = view.image_chw.valid() ? &view.image_chw : nullptr;
    igs_metal::MetalBuffer tmp_img, tmp_mask;
    if (!img_p) {
        if (cache) {
            const igs_metal::MetalBuffer* mp = nullptr;
            uint32_t vp = 0u;
            cache->get_full_res(ctx, view, img_p, mp, vp);
        } else {
            uint32_t vp = 0u;
            igs_metal::decode_view_full_res(ctx, view, tmp_img, tmp_mask, vp);
            img_p = &tmp_img;
        }
    }
    if (!img_p || !img_p->data()) return nil;
    const size_t plane = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<uint8_t> rgba(plane * 4u);
    if (img_p->size_bytes() == plane * 3u) {
        const uint8_t* chw = img_p->data_as<uint8_t>();
        for (size_t i = 0; i < plane; ++i) {
            rgba[4u * i + 0u] = chw[0u * plane + i];
            rgba[4u * i + 1u] = chw[1u * plane + i];
            rgba[4u * i + 2u] = chw[2u * plane + i];
            rgba[4u * i + 3u] = 255u;
        }
    } else {
        const float* chw = img_p->data_as<float>();
        for (size_t i = 0; i < plane; ++i) {
            rgba[4u * i + 0u] = static_cast<uint8_t>(std::clamp(std::lround(chw[0u * plane + i] * 255.0f), 0L, 255L));
            rgba[4u * i + 1u] = static_cast<uint8_t>(std::clamp(std::lround(chw[1u * plane + i] * 255.0f), 0L, 255L));
            rgba[4u * i + 2u] = static_cast<uint8_t>(std::clamp(std::lround(chw[2u * plane + i] * 255.0f), 0L, 255L));
            rgba[4u * i + 3u] = 255u;
        }
    }
    MTLTextureDescriptor* td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                     width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    [tex replaceRegion:MTLRegionMake2D(0, 0, W, H)
           mipmapLevel:0
             withBytes:rgba.data()
           bytesPerRow:static_cast<NSUInteger>(W) * 4u];
    return tex;
}

std::string lower_ext(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

void build_orbit_cameras_from_points(
    const float* xyz, uint32_t P, int w, int h, igs::ModelFolder& model) {
    model.train_cameras.clear();
    model.compact_box_mult = 0.25;
    model.background = {0.0f, 0.0f, 0.0f};
    if (P == 0u || !xyz) {
        model.cameras_extent = 4.0;
        igs::CameraEntry e{};
        e.id = 0; e.width = w; e.height = h;
        e.position = {0.0, 0.0, -4.0};
        e.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        e.fx = e.fy = 0.9 * double(w);
        model.train_cameras.push_back(e);
        return;
    }

    // Subsample up to 20k points for robust interquartile (25th-75th) hero framing.
    const uint32_t stride = std::max(1u, P / 20000u);
    std::vector<float> xs, ys, zs;
    xs.reserve(P / stride + 1);
    ys.reserve(P / stride + 1);
    zs.reserve(P / stride + 1);
    for (uint32_t i = 0; i < P; i += stride) {
        xs.push_back(xyz[3u * i + 0u]);
        ys.push_back(xyz[3u * i + 1u]);
        zs.push_back(xyz[3u * i + 2u]);
    }
    auto pct = [](std::vector<float>& v, double q) -> double {
        const size_t idx = std::min(v.size() - 1, static_cast<size_t>(q * double(v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return static_cast<double>(v[idx]);
    };
    const double x25 = pct(xs, 0.25), x75 = pct(xs, 0.75);
    const double y25 = pct(ys, 0.25), y75 = pct(ys, 0.75);
    const double z25 = pct(zs, 0.25), z75 = pct(zs, 0.75);
    const std::array<double, 3> center = {0.5 * (x25 + x75), 0.5 * (y25 + y75), 0.5 * (z25 + z75)};
    const double dx = x75 - x25, dy = y75 - y25, dz = z75 - z25;
    const double radius = std::max(0.5 * std::sqrt(dx * dx + dy * dy + dz * dz), 0.5);
    model.cameras_extent = radius * 2.0;

    auto norm3 = [](std::array<double, 3> a) {
        const double n = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
        if (n > 0.0) { a[0] /= n; a[1] /= n; a[2] /= n; }
        return a;
    };
    auto cross3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::array<double, 3>{
            a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]};
    };

    constexpr int kNumCams = 24;
    const double dist = 1.25 * radius;
    const double elev = -0.10 * radius;
    const std::array<double, 3> down_ref = {0.0, 1.0, 0.0};  // InstantGS +Y is down
    for (int i = 0; i < kNumCams; ++i) {
        const double th = (2.0 * M_PI * double(i)) / double(kNumCams);
        const std::array<double, 3> pos = {
            center[0] + dist * std::sin(th),
            center[1] + elev,
            center[2] - dist * std::cos(th)};
        const auto fwd = norm3({center[0] - pos[0], center[1] - pos[1], center[2] - pos[2]});
        const auto right = norm3(cross3(down_ref, fwd));
        const auto down = cross3(fwd, right);

        igs::CameraEntry e{};
        e.id = i;
        e.width = w;
        e.height = h;
        e.position = pos;
        e.rotation = {
            right[0], down[0], fwd[0],
            right[1], down[1], fwd[1],
            right[2], down[2], fwd[2]};
        e.fx = e.fy = 0.9 * double(w);
        model.train_cameras.push_back(e);
    }
}

void build_frustum(OverlayVertex* out, const igs::CameraEntry& camera) {
    OverlayVertex corners[5]{};
    for (int i = 0; i < 5; ++i) {
        const double x = (i == 1 || i == 2 ? 1.0 : -1.0) * camera.width / (2.0 * camera.fx);
        const double y = (i >= 2 ? 1.0 : -1.0) * camera.height / (2.0 * camera.fy);
        corners[i].x = static_cast<float>(camera.position[0]);
        corners[i].y = static_cast<float>(camera.position[1]);
        corners[i].z = static_cast<float>(camera.position[2]);
        if (i != 4) {
            const double* r0 = camera.rotation.data();
            const double* r1 = camera.rotation.data() + 3;
            const double* r2 = camera.rotation.data() + 6;
            corners[i].r = static_cast<float>(r0[0] * x + r0[1] * y + r0[2]);
            corners[i].g = static_cast<float>(r1[0] * x + r1[1] * y + r1[2]);
            corners[i].b = static_cast<float>(r2[0] * x + r2[1] * y + r2[2]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        *out++ = corners[4];
        *out++ = corners[i];
        *out++ = corners[i];
        *out++ = corners[(i + 1) % 4];
    }
}

void apply_gt_view_fov(IgsCamera& cam, const igs_metal::ColmapView& gt_view) {
    if (gt_view.camera.tan_fovx > 0.0f && gt_view.camera.tan_fovy > 0.0f) {
        cam.tan_fovx = gt_view.camera.tan_fovx;
        cam.tan_fovy = gt_view.camera.tan_fovy;
        cam.projection[0] = 1.0f / cam.tan_fovx;
        cam.projection[5] = 1.0f / cam.tan_fovy;
    }
}

struct ScopedDirRemover {
    std::string path;
    bool active = false;
    ~ScopedDirRemover() {
        if (active && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

void run_process_no_shell(const std::string& exe, const std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int spawn_rc = posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ);
    if (spawn_rc != 0) {
        throw std::runtime_error("Failed to launch " + exe + ": " + std::strerror(spawn_rc));
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("waitpid failed for " + exe + ": " + std::strerror(errno));
        }
    }
    if (WIFSIGNALED(status)) {
        throw std::runtime_error(exe + " terminated by signal " + std::to_string(WTERMSIG(status)));
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        throw std::runtime_error(exe + " failed with exit code " + std::to_string(code));
    }
}

void save_keyframes_json(const std::string& path, const std::vector<igs::CameraEntry>& keys) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to open keyframes JSON for writing: " + path);
    out << "[\n";
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& k = keys[i];
        out << "  {\n"
            << "    \"id\": " << i << ",\n"
            << "    \"width\": " << k.width << ",\n"
            << "    \"height\": " << k.height << ",\n"
            << "    \"position\": [" << k.position[0] << ", " << k.position[1] << ", " << k.position[2] << "],\n"
            << "    \"rotation\": [\n"
            << "      [" << k.rotation[0] << ", " << k.rotation[1] << ", " << k.rotation[2] << "],\n"
            << "      [" << k.rotation[3] << ", " << k.rotation[4] << ", " << k.rotation[5] << "],\n"
            << "      [" << k.rotation[6] << ", " << k.rotation[7] << ", " << k.rotation[8] << "]\n"
            << "    ],\n"
            << "    \"fx\": " << k.fx << ",\n"
            << "    \"fy\": " << k.fy << "\n"
            << "  }" << (i + 1 < keys.size() ? "," : "") << "\n";
    }
    out << "]\n";
}

std::vector<igs::CameraEntry> load_keyframes_json(const std::string& path) {
    @autoreleasepool {
        NSString* nspath = [NSString stringWithUTF8String:path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:nspath];
        if (!data) throw std::runtime_error("Failed to read keyframes JSON: " + path);
        NSError* err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!obj || ![obj isKindOfClass:[NSArray class]]) {
            std::string msg = err ? [err.localizedDescription UTF8String] : "expected JSON array";
            throw std::runtime_error("Invalid keyframes JSON (" + path + "): " + msg);
        }
        std::vector<igs::CameraEntry> keys;
        for (id item in (NSArray*)obj) {
            if (![item isKindOfClass:[NSDictionary class]]) {
                throw std::runtime_error("Invalid keyframe entry (expected object) in " + path);
            }
            NSDictionary* d = (NSDictionary*)item;
            igs::CameraEntry e{};
            e.id = d[@"id"] ? [d[@"id"] intValue] : static_cast<int>(keys.size());
            e.width = d[@"width"] ? [d[@"width"] intValue] : 1280;
            e.height = d[@"height"] ? [d[@"height"] intValue] : 720;
            e.fx = d[@"fx"] ? [d[@"fx"] doubleValue] : 0.9 * double(e.width);
            e.fy = d[@"fy"] ? [d[@"fy"] doubleValue] : e.fx;
            NSArray* pos = d[@"position"];
            NSArray* rot = d[@"rotation"];
            if (![pos isKindOfClass:[NSArray class]] || pos.count != 3) {
                throw std::runtime_error("Invalid keyframe position in " + path);
            }
            for (int k = 0; k < 3; ++k) e.position[k] = [pos[k] doubleValue];
            if (![rot isKindOfClass:[NSArray class]] || rot.count != 3) {
                throw std::runtime_error("Invalid keyframe rotation in " + path);
            }
            for (int r = 0; r < 3; ++r) {
                NSArray* row = rot[r];
                if (![row isKindOfClass:[NSArray class]] || row.count != 3) {
                    throw std::runtime_error("Invalid keyframe rotation row in " + path);
                }
                for (int c = 0; c < 3; ++c) e.rotation[3 * r + c] = [row[c] doubleValue];
            }
            if (e.width <= 0 || e.height <= 0 || e.fx <= 0.0 || e.fy <= 0.0) {
                throw std::runtime_error("Invalid keyframe dimensions or focal length in " + path);
            }
            keys.push_back(e);
        }
        if (keys.empty()) {
            throw std::runtime_error("Keyframes JSON is empty: " + path);
        }
        return keys;
    }
}

struct StagedViewerScene {
    igs::ModelFolder model{};
    igs::PlyGaussians ply{};
    std::vector<igs::Point> sfm_points;
    std::vector<int8_t> sh_q;
    std::vector<float> sh_rest_f;
    std::vector<float> opacity_linear;
    uint32_t sh_degree = 0;
    float compact_box_mult = 0.25f;
    bool is_2dgs = false;
    std::string model_tag;
    float sog_filter_2d_var = -1.0f;
    std::string log_msg;
};

struct QuatMat3 {
    double r[9];
};

std::array<float, 4> mat3_to_quat_std(const double m[9]) {
    // Matches quat_to_rot_cols in preprocess.metal (standard column-major rot mat3).
    const double m00 = m[0], m01 = m[1], m02 = m[2];
    const double m10 = m[3], m11 = m[4], m12 = m[5];
    const double m20 = m[6], m21 = m[7], m22 = m[8];
    const double tr = m00 + m11 + m22;
    double qw, qx, qy, qz;
    if (tr > 0.0) {
        const double S = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * S; qx = (m21 - m12) / S; qy = (m02 - m20) / S; qz = (m10 - m01) / S;
    } else if (m00 > m11 && m00 > m22) {
        const double S = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        qw = (m21 - m12) / S; qx = 0.25 * S; qy = (m01 + m10) / S; qz = (m02 + m20) / S;
    } else if (m11 > m22) {
        const double S = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        qw = (m02 - m20) / S; qx = (m01 + m10) / S; qy = 0.25 * S; qz = (m12 + m21) / S;
    } else {
        const double S = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        qw = (m10 - m01) / S; qx = (m02 + m20) / S; qy = (m12 + m21) / S; qz = 0.25 * S;
    }
    const double n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
    const double inv = (n > 0.0) ? ((qw < 0.0 ? -1.0 : 1.0) / n) : 1.0;
    return {float(qw * inv), float(qx * inv), float(qy * inv), float(qz * inv)};
}

std::array<float, 4> quat_mul_wxyz(const std::array<float, 4>& a, const float b[4]) {
    const float aw = a[0], ax = a[1], ay = a[2], az = a[3];
    const float bw = b[0], bx = b[1], by = b[2], bz = b[3];
    return {
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    };
}

void write_binary_ply(const std::string& path, const igs_metal::OwnedGaussianData& d) {
    const uint32_t P = d.count;
    const bool has_rest = (d.sh_degree > 0u && !d.sh_rest_f.empty());
    const float zeros[45] = {};
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open PLY for writing: " + path);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex " << P << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    // Always emit 45 f_rest_* properties so viewer/model.cpp (load_ply) can reopen degree-0 exports.
    for (uint32_t k = 0; k < 45u; ++k) out << "property float f_rest_" << k << "\n";
    out << "property float opacity\n"
        << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        << "end_header\n";
    for (uint32_t i = 0; i < P; ++i) {
        out.write(reinterpret_cast<const char*>(d.means3D.data() + 3u * i), 12);
        out.write(reinterpret_cast<const char*>(d.sh_dc.data() + 3u * i), 12);
        out.write(reinterpret_cast<const char*>(has_rest ? (d.sh_rest_f.data() + 45u * i) : zeros), 45 * 4);
        out.write(reinterpret_cast<const char*>(d.opacities.data() + i), 4);
        out.write(reinterpret_cast<const char*>(d.scales_raw.data() + 3u * i), 12);
        out.write(reinterpret_cast<const char*>(d.rotations.data() + 4u * i), 16);
    }
}

// Builds exact real SH band-rotation matrices M_l (D x D, row-major) matching preprocess.metal's basis:
// rotated_c_l = M_l * orig_c_l such that dot(rotated_c_l, B_l(d')) == dot(orig_c_l, B_l(R^T * d')).
void compute_sh_band_rotations(const double R[9], double M1[3][3], double M2[5][5], double M3[7][7]) {
    constexpr int kSamples = 48;
    constexpr double kGolden = 2.39996322972865332;
    auto eval_basis = [](int deg, double x, double y, double z, double* out) {
        static constexpr double kC2[5] = {
            1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
            -1.0925484305920792, 0.5462742152960396
        };
        static constexpr double kC3[7] = {
            -0.5900435899266435, 2.890611442640554, -0.4570457994644658,
            0.3731763325901154, -0.4570457994644658, 1.445305721320277,
            -0.5900435899266435
        };
        const double xx = x * x, yy = y * y, zz = z * z;
        const double xy = x * y, yz = y * z, xz = x * z;
        if (deg == 1) {
            out[0] = -y; out[1] = z; out[2] = -x;
        } else if (deg == 2) {
            out[0] = kC2[0] * xy;
            out[1] = kC2[1] * yz;
            out[2] = kC2[2] * (2.0 * zz - xx - yy);
            out[3] = kC2[3] * xz;
            out[4] = kC2[4] * (xx - yy);
        } else {
            out[0] = kC3[0] * y * (3.0 * xx - yy);
            out[1] = kC3[1] * xy * z;
            out[2] = kC3[2] * y * (4.0 * zz - xx - yy);
            out[3] = kC3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
            out[4] = kC3[4] * x * (4.0 * zz - xx - yy);
            out[5] = kC3[5] * z * (xx - yy);
            out[6] = kC3[6] * x * (xx - 3.0 * yy);
        }
    };
    auto solve_band = [&](int deg, int D, double* M_out) {
        double A[kSamples][7] = {};
        double C[kSamples][7] = {};
        for (int s = 0; s < kSamples; ++s) {
            const double z = 1.0 - 2.0 * (double(s) + 0.5) / double(kSamples);
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double th = kGolden * double(s);
            const double x = r * std::cos(th), y = r * std::sin(th);
            // d = R^T * d'
            const double ox = R[0]*x + R[3]*y + R[6]*z;
            const double oy = R[1]*x + R[4]*y + R[7]*z;
            const double oz = R[2]*x + R[5]*y + R[8]*z;
            eval_basis(deg, x, y, z, A[s]);
            eval_basis(deg, ox, oy, oz, C[s]);
        }
        // Normal equations (A^T A) M = A^T C, solved via Gauss-Jordan elimination.
        double aug[7][14] = {};
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                double s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < kSamples; ++k) {
                    s1 += A[k][i] * A[k][j];
                    s2 += A[k][i] * C[k][j];
                }
                aug[i][j] = s1;
                aug[i][D + j] = s2;
            }
        }
        for (int col = 0; col < D; ++col) {
            int piv = col;
            for (int row = col + 1; row < D; ++row) {
                if (std::fabs(aug[row][col]) > std::fabs(aug[piv][col])) piv = row;
            }
            if (piv != col) {
                for (int c = 0; c < 2 * D; ++c) std::swap(aug[col][c], aug[piv][c]);
            }
            const double div = aug[col][col];
            if (std::fabs(div) < 1.0e-15) continue;
            for (int c = 0; c < 2 * D; ++c) aug[col][c] /= div;
            for (int row = 0; row < D; ++row) {
                if (row == col) continue;
                const double f = aug[row][col];
                for (int c = 0; c < 2 * D; ++c) aug[row][c] -= f * aug[col][c];
            }
        }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                M_out[i * D + j] = aug[i][D + j];
    };
    solve_band(1, 3, &M1[0][0]);
    solve_band(2, 5, &M2[0][0]);
    solve_band(3, 7, &M3[0][0]);
}

struct EditSnapshot {
    std::vector<uint8_t> alive;
    std::array<float, 9> rot = {1,0,0, 0,1,0, 0,0,1};
    std::array<float, 3> trans = {0,0,0};
    float scale = 1.0f;
};

struct EditState {
    bool has_base = false;
    uint32_t base_count = 0;
    uint32_t sh_degree = 0;
    float compact_box_mult = 0.25f;
    bool is_2dgs = false;
    std::string model_tag;
    std::string source_path;
    std::vector<float> base_xyz;
    std::vector<float> base_scale;
    std::vector<float> base_rot;
    std::vector<float> base_op;
    std::vector<float> base_op_lin;
    std::vector<float> base_dc;
    std::vector<float> base_rest_f;

    EditSnapshot cur;
    std::vector<EditSnapshot> undo_stack;
    std::vector<EditSnapshot> redo_stack;
    std::vector<float> cur_xyz;  // cached transformed positions for fast crop/brush

    void clear() {
        *this = EditState{};
    }

    void init_from_staged(const igs::PlyGaussians& ply,
                          const std::vector<float>& sh_rest_f,
                          const std::vector<float>& op_lin,
                          uint32_t sh_deg,
                          float cbm,
                          bool d2,
                          const std::string& mtag,
                          const std::string& src_path,
                          PanelState& panel) {
        clear();
        const uint32_t P = static_cast<uint32_t>(ply.count);
        if (P == 0u) return;
        has_base = true;
        base_count = P;
        sh_degree = sh_deg;
        compact_box_mult = cbm;
        is_2dgs = d2;
        model_tag = mtag;
        source_path = src_path;
        base_xyz = ply.xyz;
        base_scale = ply.scale;
        base_rot = ply.rotation;
        base_op = ply.opacity;
        base_op_lin = op_lin;
        base_dc = ply.f_dc;
        if (!sh_rest_f.empty()) base_rest_f = sh_rest_f;
        else if (!ply.f_rest.empty()) base_rest_f = ply.f_rest;

        cur.alive.assign(P, 1u);
        cur.rot = {1,0,0, 0,1,0, 0,0,1};
        cur.trans = {0,0,0};
        cur.scale = 1.0f;
        recompute_bounds(panel);
        sync_panel(panel);
    }

    void push_undo() {
        if (!has_base) return;
        undo_stack.push_back(cur);
        if (undo_stack.size() > 10) undo_stack.erase(undo_stack.begin());
        redo_stack.clear();
    }

    void recompute_bounds(PanelState& panel) {
        cur_xyz.resize(size_t(base_count) * 3u);
        float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
        size_t alive_n = 0;
        const auto& R = cur.rot;
        const auto& t = cur.trans;
        const float s = cur.scale;
        for (uint32_t i = 0; i < base_count; ++i) {
            const float x = base_xyz[3u * i + 0u] * s;
            const float y = base_xyz[3u * i + 1u] * s;
            const float z = base_xyz[3u * i + 2u] * s;
            const float tx = R[0]*x + R[1]*y + R[2]*z + t[0];
            const float ty = R[3]*x + R[4]*y + R[5]*z + t[1];
            const float tz = R[6]*x + R[7]*y + R[8]*z + t[2];
            cur_xyz[3u * i + 0u] = tx;
            cur_xyz[3u * i + 1u] = ty;
            cur_xyz[3u * i + 2u] = tz;
            if (cur.alive[i]) {
                mn[0] = std::min(mn[0], tx); mx[0] = std::max(mx[0], tx);
                mn[1] = std::min(mn[1], ty); mx[1] = std::max(mx[1], ty);
                mn[2] = std::min(mn[2], tz); mx[2] = std::max(mx[2], tz);
                ++alive_n;
            }
        }
        if (alive_n == 0) { mn[0] = mn[1] = mn[2] = -1.0f; mx[0] = mx[1] = mx[2] = 1.0f; }
        for (int k = 0; k < 3; ++k) {
            const float pad = std::max(0.1f * (mx[k] - mn[k]), 0.1f);
            panel.edit_scene_min[k] = mn[k] - pad;
            panel.edit_scene_max[k] = mx[k] + pad;
            panel.edit_box_min[k] = mn[k];
            panel.edit_box_max[k] = mx[k];
        }
    }

    size_t alive_count() const {
        size_t n = 0;
        for (uint8_t a : cur.alive) n += a;
        return n;
    }

    void sync_panel(PanelState& panel) const {
        panel.edit_available = has_base;
        panel.edit_alive_count = alive_count();
        panel.edit_total_count = base_count;
        panel.edit_undo_count = undo_stack.size();
        panel.edit_redo_count = redo_stack.size();
    }

    igs_metal::OwnedGaussianData build_compacted() {
        igs_metal::OwnedGaussianData out;
        const size_t n_alive = alive_count();
        out.count = static_cast<uint32_t>(n_alive);
        const bool has_rest = (sh_degree > 0u && base_rest_f.size() >= size_t(base_count) * 45u);
        out.sh_degree = has_rest ? sh_degree : 0u;
        out.model = model_tag;
        out.means3D.resize(n_alive * 3u);
        out.scales_raw.resize(n_alive * 3u);
        out.rotations.resize(n_alive * 4u);
        out.opacities.resize(n_alive);
        out.sh_dc.resize(n_alive * 3u);
        if (has_rest) out.sh_rest_f.resize(n_alive * 45u);
        const bool has_lin = (base_op_lin.size() == base_count);
        if (has_lin) out.opacity_linear.resize(n_alive);

        const auto& R = cur.rot;
        const auto& t = cur.trans;
        const float s = cur.scale;
        const float log_s = std::log(std::max(s, 1.0e-6f));
        const double Rd[9] = {R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]};
        // preprocess.metal computes Cov = R_std(q) * S^2 * R_std(q)^T, so R_world * Cov * R_world^T
        // requires R_std(q') = R_world * R_std(q) -> q' = mat3_to_quat_std(R_world) * q.
        const auto qR = mat3_to_quat_std(Rd);
        const bool is_rot = (std::fabs(R[0] - 1.0f) > 1e-5f || std::fabs(R[4] - 1.0f) > 1e-5f || std::fabs(R[8] - 1.0f) > 1e-5f);
        double M1[3][3] = {}, M2[5][5] = {}, M3[7][7] = {};
        if (is_rot && has_rest) {
            compute_sh_band_rotations(Rd, M1, M2, M3);
        }

        size_t dst = 0;
        for (uint32_t i = 0; i < base_count; ++i) {
            if (!cur.alive[i]) continue;
            const float x = base_xyz[3u * i + 0u] * s;
            const float y = base_xyz[3u * i + 1u] * s;
            const float z = base_xyz[3u * i + 2u] * s;
            out.means3D[3u * dst + 0u] = R[0]*x + R[1]*y + R[2]*z + t[0];
            out.means3D[3u * dst + 1u] = R[3]*x + R[4]*y + R[5]*z + t[1];
            out.means3D[3u * dst + 2u] = R[6]*x + R[7]*y + R[8]*z + t[2];
            out.scales_raw[3u * dst + 0u] = base_scale[3u * i + 0u] + log_s;
            out.scales_raw[3u * dst + 1u] = base_scale[3u * i + 1u] + log_s;
            out.scales_raw[3u * dst + 2u] = base_scale[3u * i + 2u] + log_s;
            if (is_rot) {
                const auto q = quat_mul_wxyz(qR, base_rot.data() + 4u * i);
                std::memcpy(out.rotations.data() + 4u * dst, q.data(), 16);
            } else {
                std::memcpy(out.rotations.data() + 4u * dst, base_rot.data() + 4u * i, 16);
            }
            out.opacities[dst] = base_op[i];
            if (has_lin) out.opacity_linear[dst] = base_op_lin[i];
            std::memcpy(out.sh_dc.data() + 3u * dst, base_dc.data() + 3u * i, 12);
            if (has_rest) {
                const float* src_r = base_rest_f.data() + 45u * i;
                float* dst_r = out.sh_rest_f.data() + 45u * dst;
                if (!is_rot) {
                    std::memcpy(dst_r, src_r, 45 * 4);
                } else {
                    for (int ch = 0; ch < 3; ++ch) {
                        const float* sc = src_r + ch * 15;
                        float* dc = dst_r + ch * 15;
                        for (int r = 0; r < 3; ++r) {
                            double sum = 0.0;
                            for (int c = 0; c < 3; ++c) sum += M1[r][c] * double(sc[c]);
                            dc[r] = static_cast<float>(sum);
                        }
                        if (out.sh_degree >= 2u) {
                            for (int r = 0; r < 5; ++r) {
                                double sum = 0.0;
                                for (int c = 0; c < 5; ++c) sum += M2[r][c] * double(sc[3 + c]);
                                dc[3 + r] = static_cast<float>(sum);
                            }
                        } else {
                            std::memset(dc + 3, 0, 5 * 4);
                        }
                        if (out.sh_degree >= 3u) {
                            for (int r = 0; r < 7; ++r) {
                                double sum = 0.0;
                                for (int c = 0; c < 7; ++c) sum += M3[r][c] * double(sc[8 + c]);
                                dc[8 + r] = static_cast<float>(sum);
                            }
                        } else {
                            std::memset(dc + 8, 0, 7 * 4);
                        }
                    }
                }
            }
            ++dst;
        }
        return out;
    }

    void upload_to_rasterizer(igs_metal::MetalRasterizer& rast, PanelState& panel, bool compact_fp16 = false) {
        if (!has_base) return;
        const auto d = build_compacted();
        igs_metal::GaussianScene gs{};
        gs.count = d.count;
        gs.sh_degree = d.sh_degree;
        gs.compact_box_mult = compact_box_mult;
        gs.means3D = d.means3D.data();
        gs.scales_raw = d.scales_raw.data();
        gs.rotations = d.rotations.data();
        gs.opacities = d.opacities.data();
        gs.opacity_linear = d.opacity_linear.empty() ? nullptr : d.opacity_linear.data();
        gs.sh_dc = d.sh_dc.data();
        gs.sh_rest_f = d.sh_rest_f.empty() ? nullptr : d.sh_rest_f.data();
        gs.compact_fp16 = compact_fp16;
        rast.set_2dgs(is_2dgs);
        rast.upload_gaussians(gs);
        panel.gaussians = d.count;
        panel.compact_fp16 = rast.is_compact_fp16();
        sync_panel(panel);
    }

    std::string edited_export_path(const std::string& ext) const {
        std::filesystem::path p(source_path);
        if (std::filesystem::is_directory(p)) return (p / ("scene_edited" + ext)).string();
        return (p.parent_path() / (p.stem().string() + "_edited" + ext)).string();
    }
};

void compute_auto_level_rotation(const std::vector<float>& cur_xyz,
                                 const std::vector<uint8_t>& alive,
                                 const std::vector<igs::CameraEntry>& cams,
                                 double out_R[9]) {
    // PCA of alive points -> align smallest-variance axis (floor normal) to scene +Y.
    double mean[3] = {0,0,0};
    size_t cnt = 0;
    const size_t P = alive.size();
    const size_t step = std::max<size_t>(1, P / 25000);
    for (size_t i = 0; i < P; i += step) {
        if (!alive[i]) continue;
        mean[0] += cur_xyz[3*i+0]; mean[1] += cur_xyz[3*i+1]; mean[2] += cur_xyz[3*i+2];
        ++cnt;
    }
    if (cnt < 3) {
        out_R[0]=out_R[4]=out_R[8]=1; out_R[1]=out_R[2]=out_R[3]=out_R[5]=out_R[6]=out_R[7]=0;
        return;
    }
    mean[0] /= cnt; mean[1] /= cnt; mean[2] /= cnt;
    double A[3][3] = {};
    for (size_t i = 0; i < P; i += step) {
        if (!alive[i]) continue;
        const double x = cur_xyz[3*i+0] - mean[0];
        const double y = cur_xyz[3*i+1] - mean[1];
        const double z = cur_xyz[3*i+2] - mean[2];
        A[0][0]+=x*x; A[0][1]+=x*y; A[0][2]+=x*z;
        A[1][1]+=y*y; A[1][2]+=y*z; A[2][2]+=z*z;
    }
    A[1][0]=A[0][1]; A[2][0]=A[0][2]; A[2][1]=A[1][2];
    double V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int it = 0; it < 24; ++it) {
        int p=0, q=1;
        double mx = std::fabs(A[0][1]);
        if (std::fabs(A[0][2]) > mx) { mx = std::fabs(A[0][2]); p=0; q=2; }
        if (std::fabs(A[1][2]) > mx) { mx = std::fabs(A[1][2]); p=1; q=2; }
        if (mx < 1e-12) break;
        const double tau = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau*tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau*tau)));
        const double c = 1.0 / std::sqrt(1.0 + t*t), s = t * c;
        const double app=A[p][p], aqq=A[q][q], apq=A[p][q];
        A[p][p]=app-t*apq; A[q][q]=aqq+t*apq; A[p][q]=A[q][p]=0;
        for (int k=0;k<3;++k) if (k!=p && k!=q) {
            const double akp=A[k][p], akq=A[k][q];
            A[k][p]=A[p][k]=c*akp-s*akq; A[k][q]=A[q][k]=s*akp+c*akq;
        }
        for (int k=0;k<3;++k) {
            const double vkp=V[k][p], vkq=V[k][q];
            V[k][p]=c*vkp-s*vkq; V[k][q]=s*vkp+c*vkq;
        }
    }
    int min_i = 0;
    if (A[1][1] < A[min_i][min_i]) min_i = 1;
    if (A[2][2] < A[min_i][min_i]) min_i = 2;
    double n[3] = {V[0][min_i], V[1][min_i], V[2][min_i]};
    // Choose sign matching average camera down (+Y in InstantGS) vector.
    double ref_y[3] = {0, 1, 0};
    if (!cams.empty()) {
        double sy[3] = {0, 0, 0};
        for (const auto& c : cams) {
            sy[0] += c.rotation[1]; sy[1] += c.rotation[4]; sy[2] += c.rotation[7];
        }
        const double ln = std::sqrt(sy[0]*sy[0]+sy[1]*sy[1]+sy[2]*sy[2]);
        if (ln > 1e-6) { ref_y[0]=sy[0]/ln; ref_y[1]=sy[1]/ln; ref_y[2]=sy[2]/ln; }
    }
    if (n[0]*ref_y[0] + n[1]*ref_y[1] + n[2]*ref_y[2] < 0.0) { n[0]=-n[0]; n[1]=-n[1]; n[2]=-n[2]; }
    // Minimal Rodrigues rotation mapping n -> (0, 1, 0).
    const double tgt[3] = {0, 1, 0};
    const double vx = n[1]*tgt[2] - n[2]*tgt[1];
    const double vy = n[2]*tgt[0] - n[0]*tgt[2];
    const double vz = n[0]*tgt[1] - n[1]*tgt[0];
    const double c = n[0]*tgt[0] + n[1]*tgt[1] + n[2]*tgt[2];
    if (c > 0.999999) {
        out_R[0]=out_R[4]=out_R[8]=1; out_R[1]=out_R[2]=out_R[3]=out_R[5]=out_R[6]=out_R[7]=0;
        return;
    }
    const double k = 1.0 / (1.0 + std::max(c, -0.9999));
    // R = I + [v]_x + [v]_x^2 * k
    out_R[0] = 1.0 - (vz*vz + vy*vy)*k;
    out_R[1] = -vz + vx*vy*k;
    out_R[2] = vy + vx*vz*k;
    out_R[3] = vz + vx*vy*k;
    out_R[4] = 1.0 - (vz*vz + vx*vx)*k;
    out_R[5] = -vx + vy*vz*k;
    out_R[6] = -vy + vx*vz*k;
    out_R[7] = vx + vy*vz*k;
    out_R[8] = 1.0 - (vy*vy + vx*vx)*k;
}

StagedViewerScene stage_viewer_scene(
    const std::string& path,
    int iteration,
    int win_w, int win_h,
    igs_metal::MetalContext& ctx) {
    StagedViewerScene st{};
    const bool is_file = std::filesystem::is_regular_file(path);
    const std::string ext = is_file ? lower_ext(path) : "";
    const std::string fname = std::filesystem::path(path).filename().string();
    const bool is_sog_dir = std::filesystem::is_directory(path) &&
                            std::filesystem::is_regular_file(std::filesystem::path(path) / "meta.json");
    const bool is_sog_file = is_file && (ext == ".sog" || fname == "meta.json");
    if (is_sog_file || is_sog_dir || ext == ".spz" || ext == ".splat") {
        igs_metal::OwnedGaussianData owned;
        if (is_sog_file || is_sog_dir) igs_metal::load_sog(path, owned);
        else if (ext == ".spz") igs_metal::load_spz(path, owned);
        else igs_metal::load_splat(path, owned);

        st.sh_degree = owned.sh_degree;
        st.compact_box_mult = 0.25f;
        st.is_2dgs = (owned.model == "2dgs");
        st.model_tag = owned.model;
        if (owned.model == "antialiased") st.sog_filter_2d_var = 0.1f;
        if (!owned.opacity_linear.empty()) {
            st.opacity_linear = std::move(owned.opacity_linear);
        }
        if (owned.sh_degree > 0u && !owned.sh_rest_f.empty()) {
            st.sh_rest_f = std::move(owned.sh_rest_f);
        }

        st.ply.count = static_cast<int64_t>(owned.count);
        st.ply.sh_degree = static_cast<int>(owned.sh_degree);
        st.ply.xyz = std::move(owned.means3D);
        st.ply.scale = std::move(owned.scales_raw);
        st.ply.rotation = std::move(owned.rotations);
        st.ply.opacity = std::move(owned.opacities);
        st.ply.f_dc = std::move(owned.sh_dc);

        st.model.model_path = path;
        build_orbit_cameras_from_points(st.ply.xyz.data(), static_cast<uint32_t>(st.ply.count), win_w, win_h, st.model);
        const std::string mtag = owned.model.empty() ? "" : (", model=" + owned.model);
        st.log_msg = "InstantGS Metal Viewer loaded " + std::to_string(st.ply.count) +
                     " Gaussians from " + path + " (SH deg " + std::to_string(st.ply.sh_degree) +
                     mtag + ") on " + ctx.device_name() + "\n";
    } else if (ext == ".ply") {
        st.ply = igs::load_ply(path);
        st.model.model_path = path;
        build_orbit_cameras_from_points(st.ply.xyz.data(), static_cast<uint32_t>(st.ply.count), win_w, win_h, st.model);

        const size_t P = static_cast<size_t>(st.ply.count);
        st.sh_q = igs_metal::quantize_sh_rest(st.ply.f_rest.data(), P);
        st.sh_degree = static_cast<uint32_t>(st.ply.sh_degree);
        st.compact_box_mult = static_cast<float>(st.model.compact_box_mult);
        st.log_msg = "InstantGS Metal Viewer loaded " + std::to_string(P) +
                     " Gaussians from standalone PLY " + path + " on " + ctx.device_name() + "\n";
    } else {
        st.model = igs::load_model_folder(path, iteration);
        st.ply = igs::load_ply(st.model.ply_path);
        const auto input_ply = std::filesystem::path(st.model.model_path) / "input.ply";
        if (std::filesystem::is_regular_file(input_ply)) {
            st.sfm_points = igs::load_points(input_ply.string());
        }

        const size_t P = static_cast<size_t>(st.ply.count);
        st.sh_q = igs_metal::quantize_sh_rest(st.ply.f_rest.data(), P);
        st.sh_degree = static_cast<uint32_t>(st.ply.sh_degree);
        st.compact_box_mult = static_cast<float>(st.model.compact_box_mult);
        st.log_msg = "InstantGS Metal Viewer loaded " + std::to_string(P) +
                     " Gaussians on " + ctx.device_name() + "\n";
    }

    if (st.model.train_cameras.empty()) {
        throw std::runtime_error("Loaded scene has no cameras: " + path);
    }
    if (st.model.train_cameras.size() >= 2) {
        igs::FollowCamera chk;
        chk.build(st.model.train_cameras, st.model.cameras_extent);
    }
    return st;
}

void commit_viewer_scene(
    StagedViewerScene&& st,
    igs_metal::MetalRasterizer& rasterizer,
    igs::ModelFolder& model,
    igs::PlyGaussians& ply,
    std::vector<igs::Point>& sfm_points,
    bool compact_fp16 = false) {
    igs_metal::GaussianScene scene{};
    scene.count = static_cast<uint32_t>(st.ply.count);
    scene.sh_degree = st.sh_degree;
    scene.compact_box_mult = st.compact_box_mult;
    scene.means3D = st.ply.xyz.data();
    scene.scales_raw = st.ply.scale.data();
    scene.rotations = st.ply.rotation.data();
    scene.opacities = st.ply.opacity.data();
    scene.opacity_linear = st.opacity_linear.empty() ? nullptr : st.opacity_linear.data();
    scene.sh_dc = st.ply.f_dc.data();
    if (!st.sh_rest_f.empty()) {
        scene.sh_rest_f = st.sh_rest_f.data();
    } else if (!st.sh_q.empty()) {
        scene.sh_rest_q = st.sh_q.data();
        scene.sh_rest_q_bytes = st.sh_q.size();
    }
    scene.compact_fp16 = compact_fp16;
    rasterizer.set_2dgs(st.is_2dgs);
    rasterizer.upload_gaussians(scene);
    model = std::move(st.model);
    ply = std::move(st.ply);
    sfm_points = std::move(st.sfm_points);
    std::cout << st.log_msg;
}

igs_metal::CameraParams to_metal_camera(const IgsCamera& cam) {
    igs_metal::CameraParams out{};
    std::memcpy(out.viewmatrix, cam.view, sizeof(cam.view));
    std::memcpy(out.campos, cam.campos, sizeof(cam.campos));
    out.tan_fovx = cam.tan_fovx;
    out.tan_fovy = cam.tan_fovy;
    return out;
}

void cam_matrices_from_params(const igs_metal::CameraParams& cam, float out_w2c[16], float out_c2w[16]) {
    // cam.viewmatrix is row-major W2C^T -> transpose gives row-major W2C.
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out_w2c[r * 4 + c] = cam.viewmatrix[c * 4 + r];
    // Rigid inverse C2W = [R^T | campos; 0 | 1].
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out_c2w[r * 4 + c] = out_w2c[c * 4 + r];
        out_c2w[r * 4 + 3] = cam.campos[r];
    }
    out_c2w[12] = 0.0f; out_c2w[13] = 0.0f; out_c2w[14] = 0.0f; out_c2w[15] = 1.0f;
}

float halton_seq(uint64_t idx, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (idx > 0u) {
        f /= float(base);
        r += f * float(idx % base);
        idx /= base;
    }
    return r;
}

void halton_jitter_8(uint64_t frame_idx, float& jx, float& jy) {
    const uint64_t i = (frame_idx & 7u) + 1u;
    jx = halton_seq(i, 2u) - 0.5f;
    jy = halton_seq(i, 3u) - 0.5f;
}

class OverlayRenderer {
public:
    OverlayRenderer(igs_metal::MetalContext& ctx, MTLPixelFormat color_fmt,
                    const igs::ModelFolder& model, const igs::PlyGaussians& ply,
                    const std::vector<igs::Point>& points)
        : ctx_(ctx), color_fmt_(color_fmt), model_(model), ply_(ply), points_(points) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx_.mtl_device();
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)ctx_.mtl_library();

        auto make_pso = [&](NSString* vs_name, NSString* fs_name, bool depth_test, bool write_depth) -> id<MTLRenderPipelineState> {
            id<MTLFunction> vs = [lib newFunctionWithName:vs_name];
            id<MTLFunction> fs = [lib newFunctionWithName:fs_name];
            if (!vs || !fs) {
                throw std::runtime_error("Missing overlay shader function in metallib");
            }
            MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
            desc.vertexFunction = vs;
            desc.fragmentFunction = fs;
            desc.colorAttachments[0].pixelFormat = color_fmt_;
            if (depth_test) desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            NSError* err = nil;
            id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
            if (!pso) {
                std::string msg = err ? [err.localizedDescription UTF8String] : "unknown";
                throw std::runtime_error("Failed to create render pipeline: " + msg);
            }
            (void)write_depth;
            return pso;
        };

        blit_pso_ = make_pso(@"blit_vert", @"blit_frag", false, false);
        blit_split_pso_ = make_pso(@"blit_vert", @"blit_split_frag", false, false);
        camera_pso_ = make_pso(@"camera_vert", @"color_frag", true, true);
        point_pso_ = make_pso(@"point_vert", @"color_frag", true, true);
        ellipsoid_pso_ = make_pso(@"ellipsoid_vert", @"ellipsoid_frag", true, true);

        MTLDepthStencilDescriptor* ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        ds.depthWriteEnabled = YES;
        depth_state_ = [dev newDepthStencilStateWithDescriptor:ds];
    }

    void ensure_depth(int width, int height) {
        if (depth_tex_ && (int)depth_tex_.width == width && (int)depth_tex_.height == height) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx_.mtl_device();
        MTLTextureDescriptor* td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                         width:width height:height mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        depth_tex_ = [dev newTextureWithDescriptor:td];
    }

    void ensure_buffers(ViewMode mode, bool show_cameras) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx_.mtl_device();
        if (mode == ViewMode::Points && !points_buf_ && !points_.empty()) {
            points_buf_ = [dev newBufferWithBytes:points_.data()
                                           length:points_.size() * sizeof(igs::Point)
                                          options:MTLResourceStorageModeShared];
        }
        if (mode == ViewMode::Ellipsoids && !ellipsoid_buf_ && ply_.count > 0) {
            std::vector<EllipsoidInstance> insts(static_cast<size_t>(ply_.count));
            for (int64_t i = 0; i < ply_.count; ++i) {
                auto& e = insts[static_cast<size_t>(i)];
                e.x = ply_.xyz[3 * i + 0];
                e.y = ply_.xyz[3 * i + 1];
                e.z = ply_.xyz[3 * i + 2];
                e.r = std::clamp(0.5f + 0.282094792f * ply_.f_dc[3 * i + 0], 0.0f, 1.0f);
                e.g = std::clamp(0.5f + 0.282094792f * ply_.f_dc[3 * i + 1], 0.0f, 1.0f);
                e.b = std::clamp(0.5f + 0.282094792f * ply_.f_dc[3 * i + 2], 0.0f, 1.0f);
                e.rx = std::exp(ply_.scale[3 * i + 0]);
                e.ry = std::exp(ply_.scale[3 * i + 1]);
                e.rz = std::exp(ply_.scale[3 * i + 2]);
                const float* q = ply_.rotation.data() + 4 * i;
                const float n = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
                if (n > 0.0f) {
                    e.qw = q[0] / n; e.qx = q[1] / n; e.qy = q[2] / n; e.qz = q[3] / n;
                } else {
                    e.qw = 1.0f; e.qx = e.qy = e.qz = 0.0f;
                }
            }
            ellipsoid_buf_ = [dev newBufferWithBytes:insts.data()
                                              length:insts.size() * sizeof(EllipsoidInstance)
                                             options:MTLResourceStorageModeShared];
        }
        if (show_cameras && !cameras_buf_ && !model_.train_cameras.empty()) {
            std::vector<OverlayVertex> verts(model_.train_cameras.size() * 16);
            for (size_t i = 0; i < model_.train_cameras.size(); ++i) {
                build_frustum(verts.data() + i * 16, model_.train_cameras[i]);
            }
            cameras_buf_ = [dev newBufferWithBytes:verts.data()
                                            length:verts.size() * sizeof(OverlayVertex)
                                           options:MTLResourceStorageModeShared];
        }
    }

    id<MTLTexture> depth_texture() const { return depth_tex_; }

    void invalidate_buffers() {
        points_buf_ = nil;
        ellipsoid_buf_ = nil;
        ellipsoid_count_ = 0;
        cameras_buf_ = nil;
        crop_buf_ = nil;
        crop_vert_count_ = 0;
    }

    void update_crop_wireframe(const PanelState& p) {
        if (!p.edit_crop_enabled) { crop_vert_count_ = 0; return; }
        std::vector<OverlayVertex> v;
        const float r = 0.48f, g = 0.91f, b = 0.80f;
        const float x0 = p.edit_box_min[0], y0 = p.edit_box_min[1], z0 = p.edit_box_min[2];
        const float x1 = p.edit_box_max[0], y1 = p.edit_box_max[1], z1 = p.edit_box_max[2];
        auto line = [&](float ax, float ay, float az, float bx, float by, float bz) {
            v.push_back({ax, ay, az, r, g, b});
            v.push_back({bx, by, bz, r, g, b});
        };
        if (p.edit_crop_sphere) {
            const float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1), cz = 0.5f * (z0 + z1);
            const float rad = 0.5f * std::max({x1 - x0, y1 - y0, z1 - z0, 0.01f});
            constexpr int N = 32;
            for (int i = 0; i < N; ++i) {
                const float a0 = float(2.0 * M_PI * i / N);
                const float a1 = float(2.0 * M_PI * (i + 1) / N);
                line(cx + rad*std::cos(a0), cy + rad*std::sin(a0), cz, cx + rad*std::cos(a1), cy + rad*std::sin(a1), cz);
                line(cx + rad*std::cos(a0), cy, cz + rad*std::sin(a0), cx + rad*std::cos(a1), cy, cz + rad*std::sin(a1));
                line(cx, cy + rad*std::cos(a0), cz + rad*std::sin(a0), cx, cy + rad*std::cos(a1), cz + rad*std::sin(a1));
            }
        } else {
            line(x0,y0,z0, x1,y0,z0); line(x1,y0,z0, x1,y1,z0); line(x1,y1,z0, x0,y1,z0); line(x0,y1,z0, x0,y0,z0);
            line(x0,y0,z1, x1,y0,z1); line(x1,y0,z1, x1,y1,z1); line(x1,y1,z1, x0,y1,z1); line(x0,y1,z1, x0,y0,z1);
            line(x0,y0,z0, x0,y0,z1); line(x1,y0,z0, x1,y0,z1); line(x1,y1,z0, x1,y1,z1); line(x0,y1,z0, x0,y1,z1);
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx_.mtl_device();
        crop_buf_ = [dev newBufferWithBytes:v.data()
                                     length:v.size() * sizeof(OverlayVertex)
                                    options:MTLResourceStorageModeShared];
        crop_vert_count_ = v.size();
    }

    void rebuild_ellipsoids_from_rasterizer(igs_metal::MetalRasterizer& rast) {
        const uint32_t P = rast.gaussian_count();
        if (P == 0u) {
            ellipsoid_buf_ = nil;
            ellipsoid_count_ = 0;
            return;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx_.mtl_device();
        const float* xyz = rast.means3D_buf().data_as<float>();
        std::vector<EllipsoidInstance> insts(static_cast<size_t>(P));
        if (rast.is_compact_fp16()) {
            auto h2f = [](uint16_t bits) -> float {
                __fp16 h;
                std::memcpy(&h, &bits, sizeof(h));
                return static_cast<float>(h);
            };
            const auto* cg = rast.compact_geom_buf().data_as<CompactGaussianHalf>();
            for (uint32_t i = 0; i < P; ++i) {
                auto& e = insts[i];
                e.x = xyz[3 * i + 0]; e.y = xyz[3 * i + 1]; e.z = xyz[3 * i + 2];
                e.r = std::clamp(0.5f + 0.282094792f * h2f(cg[i].dc_r), 0.0f, 1.0f);
                e.g = std::clamp(0.5f + 0.282094792f * h2f(cg[i].dc_g), 0.0f, 1.0f);
                e.b = std::clamp(0.5f + 0.282094792f * h2f(cg[i].dc_b), 0.0f, 1.0f);
                e.rx = std::exp(h2f(cg[i].scale_x));
                e.ry = std::exp(h2f(cg[i].scale_y));
                e.rz = std::exp(h2f(cg[i].scale_z));
                const float qw = h2f(cg[i].rot_w), qx = h2f(cg[i].rot_x),
                            qy = h2f(cg[i].rot_y), qz = h2f(cg[i].rot_z);
                const float n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
                if (n > 0.0f) { e.qw = qw / n; e.qx = qx / n; e.qy = qy / n; e.qz = qz / n; }
                else { e.qw = 1.0f; e.qx = e.qy = e.qz = 0.0f; }
            }
        } else {
            const float* dc = rast.sh_dc_buf().data_as<float>();
            const float* sc = rast.scales_raw_buf().data_as<float>();
            const float* rot = rast.rotations_buf().data_as<float>();
            for (uint32_t i = 0; i < P; ++i) {
                auto& e = insts[i];
                e.x = xyz[3 * i + 0]; e.y = xyz[3 * i + 1]; e.z = xyz[3 * i + 2];
                e.r = std::clamp(0.5f + 0.282094792f * dc[3 * i + 0], 0.0f, 1.0f);
                e.g = std::clamp(0.5f + 0.282094792f * dc[3 * i + 1], 0.0f, 1.0f);
                e.b = std::clamp(0.5f + 0.282094792f * dc[3 * i + 2], 0.0f, 1.0f);
                e.rx = std::exp(sc[3 * i + 0]); e.ry = std::exp(sc[3 * i + 1]); e.rz = std::exp(sc[3 * i + 2]);
                const float* q = rot + 4 * i;
                const float n = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
                if (n > 0.0f) { e.qw = q[0] / n; e.qx = q[1] / n; e.qy = q[2] / n; e.qz = q[3] / n; }
                else { e.qw = 1.0f; e.qx = e.qy = e.qz = 0.0f; }
            }
        }
        ellipsoid_buf_ = [dev newBufferWithBytes:insts.data()
                                          length:insts.size() * sizeof(EllipsoidInstance)
                                         options:MTLResourceStorageModeShared];
        ellipsoid_count_ = P;
    }

    void encode_scene(id<MTLRenderCommandEncoder> enc,
                      id<MTLTexture> splat_tex,
                      const IgsCamera& cam,
                      ViewMode mode,
                      bool show_cameras,
                      float scale,
                      int width, int height,
                      id<MTLTexture> gt_tex = nil,
                      bool split_gt = false,
                      float split_x = 0.5f,
                      float exposure_ev = 0.0f,
                      float gamma = 1.0f) {
        if ((mode == ViewMode::Splats || mode == ViewMode::Depth) && splat_tex) {
            SplitBlitUniforms su{};
            su.split_x = std::clamp(split_x, 0.0f, 1.0f);
            su.enabled = (mode == ViewMode::Splats && split_gt && gt_tex) ? 1u : 0u;
            su.divider_width_uv = 1.5f / static_cast<float>(std::max(width, 1));
            su.exposure_mult = (mode == ViewMode::Depth) ? 1.0f : std::pow(2.0f, exposure_ev);
            su.gamma_inv = (mode == ViewMode::Depth) ? 1.0f : (1.0f / std::max(gamma, 0.1f));
            [enc setRenderPipelineState:blit_split_pso_];
            [enc setFragmentTexture:splat_tex atIndex:0];
            [enc setFragmentTexture:(gt_tex ? gt_tex : splat_tex) atIndex:1];
            [enc setFragmentBytes:&su length:sizeof(su) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }

        ensure_buffers(mode, show_cameras);
        ViewerOverlayUniforms u{};
        std::memcpy(u.view, cam.view, sizeof(cam.view));
        u.proj_x = cam.projection[0];
        u.proj_y = cam.projection[5];
        u.proj_z = cam.projection[10];
        u.proj_w = cam.projection[14];
        u.pixel_x = 2.0f / static_cast<float>(width);
        u.pixel_y = 2.0f / static_cast<float>(height);
        u.point_size = 2.5f;
        u.ellipsoid_scale = scale;
        u.camera_scale = static_cast<float>(0.03 * model_.cameras_extent);

        [enc setDepthStencilState:depth_state_];
        if (mode == ViewMode::Points && points_buf_ && !points_.empty()) {
            [enc setRenderPipelineState:point_pso_];
            [enc setVertexBuffer:points_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip
                    vertexStart:0 vertexCount:4 instanceCount:points_.size()];
        }
        const NSUInteger ell_count = ellipsoid_count_ > 0 ? ellipsoid_count_ : static_cast<NSUInteger>(ply_.count);
        if (mode == ViewMode::Ellipsoids && ellipsoid_buf_ && ell_count > 0) {
            [enc setRenderPipelineState:ellipsoid_pso_];
            [enc setVertexBuffer:ellipsoid_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip
                    vertexStart:0 vertexCount:4 instanceCount:ell_count];
        }
        if (show_cameras && cameras_buf_ && !model_.train_cameras.empty()) {
            [enc setRenderPipelineState:camera_pso_];
            [enc setVertexBuffer:cameras_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeLine
                    vertexStart:0 vertexCount:model_.train_cameras.size() * 16];
        }
        if (crop_buf_ && crop_vert_count_ > 0) {
            [enc setRenderPipelineState:camera_pso_];
            [enc setVertexBuffer:crop_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeLine
                    vertexStart:0 vertexCount:crop_vert_count_];
        }
    }

private:
    igs_metal::MetalContext& ctx_;
    MTLPixelFormat color_fmt_;
    const igs::ModelFolder& model_;
    const igs::PlyGaussians& ply_;
    const std::vector<igs::Point>& points_;
    id<MTLRenderPipelineState> blit_pso_ = nil;
    id<MTLRenderPipelineState> blit_split_pso_ = nil;
    id<MTLRenderPipelineState> camera_pso_ = nil;
    id<MTLRenderPipelineState> point_pso_ = nil;
    id<MTLRenderPipelineState> ellipsoid_pso_ = nil;
    id<MTLDepthStencilState> depth_state_ = nil;
    id<MTLTexture> depth_tex_ = nil;
    id<MTLBuffer> points_buf_ = nil;
    id<MTLBuffer> ellipsoid_buf_ = nil;
    NSUInteger ellipsoid_count_ = 0;
    id<MTLBuffer> cameras_buf_ = nil;
    id<MTLBuffer> crop_buf_ = nil;
    NSUInteger crop_vert_count_ = 0;
};

UiAction draw_overlay_ui(const OverlayFonts& fonts, PanelState& p, int fb_w, int fb_h) {
    using namespace ImGui;
    constexpr ImU32 white = IM_COL32(248, 250, 253, 255);
    constexpr ImU32 grey = IM_COL32(185, 194, 202, 255);
    constexpr ImU32 mint = IM_COL32(123, 233, 205, 255);
    constexpr ImU32 line = IM_COL32(255, 255, 255, 36);
    constexpr ImU32 soft = IM_COL32(255, 255, 255, 19);

    const bool follow = p.camera == CameraMode::Follow;
    const bool show_edit_toggle = (!p.live_training && p.expanded && !p.help && p.edit_available);
    const float edit_extra = show_edit_toggle ? (p.edit_open ? 314.0f : 28.0f) : 0.0f;
    const float train_extra = (p.live_training && p.expanded && !p.help) ? 212.0f : 0.0f;
    const float inspect_extra = (p.expanded && !p.help) ? 304.0f : 0.0f;
    const float h = (!p.expanded ? 107.0f : p.help ? 566.0f : follow ? 365.0f : 306.0f) + train_extra + inspect_extra + edit_extra;
    const auto screen = GetIO().DisplaySize;
    const float k = std::min({1.0f, screen.x / 246.0f, screen.y / (h + 32.0f)});
    const float x = screen.x - 230.0f * k, y = 16.0f * k;
    auto at = [&](float a, float b) { return ImVec2(x + a * k, y + b * k); };

    SetNextWindowPos(at(-6, -6));
    SetNextWindowSize({226 * k, (h + 14) * k});
    PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    Begin("InstantGS (Metal)", nullptr,
          ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
          ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBackground);
    PopStyleVar();
    auto* d = GetWindowDrawList();
    auto button = [&](const char* id, float a, float b, float w, float ht) {
        SetCursorScreenPos(at(a, b));
        return InvisibleButton(id, {w * k, ht * k});
    };
    auto box = [&](float a, float b, float w, float ht, float r, ImU32 c) {
        d->AddRectFilled(at(a, b), at(a + w, b + ht), c, r * k);
    };
    auto text = [&](float a, float b, const std::string& s, float size = 13, ImU32 color = white,
                    int align = 0, bool bold = false) {
        auto* font = bold && fonts.semibold ? fonts.semibold : (fonts.regular ? fonts.regular : ImGui::GetFont());
        const float len = font->CalcTextSizeA(size * k, 999, 0, s.c_str()).x;
        ImVec2 pos = at(a, b - size * 0.5f);
        pos.x = std::round(pos.x - align * len * 0.5f);
        pos.y = std::round(pos.y);
        d->AddText(font, size * k, pos, color, s.c_str());
    };
    auto stroke = [&](float a, float b, float c, float e, ImU32 col = grey, float weight = 1.5f) {
        d->AddLine(at(a, b), at(c, e), col, weight * k);
    };
    auto chevron = [&](float a, float b, int dir) {
        stroke(a - 4, b - dir * 2, a, b + dir * 2);
        stroke(a, b + dir * 2, a + 4, b - dir * 2);
    };
    auto track = [&](float b, float value) {
        box(15, b - 1, 182, 3, 1.5f, line);
        box(15, b - 1, 182 * value, 3, 1.5f, mint);
        d->AddCircleFilled(at(15 + 182 * value, b), 5 * k, white);
    };
    auto dragged = [&] { return std::clamp((GetIO().MousePos.x - x - 15 * k) / (182 * k), 0.0f, 1.0f); };

    UiAction action = UiAction::None;
    for (int i = 6; i > 0; --i) box(-i, 2 - i, 214 + 2 * i, h + 2 * i, 13 + i, IM_COL32(0, 0, 0, 6));
    box(0, 0, 214, h, 13, IM_COL32(15, 19, 25, 231));
    d->AddRect(at(0, 0), at(214, h), line, 13 * k);

    const bool timed = p.mode == ViewMode::Splats && p.fps > 0.0;
    const auto fps = timed ? grouped(std::llround(p.fps)) : "—";
    text(14, 23, fps, fps.size() > 5 ? 19 : 24, white, 0, true);
    text(fps.size() > 5 ? 86 : 78, 26, "Metal FPS", 12, grey);
    box(176, 10, 26, 26, 7, soft);
    chevron(189, 23, p.expanded ? -1 : 1);
    const bool toggle = button("expand", 170, 5, 39, 36);
    text(14, 48, std::to_string(fb_w) + " × " + std::to_string(fb_h), 12, grey);
    text(200, 48, grouped(p.gaussians) + " Gaussians", p.gaussians >= 1000000 ? 11 : 12, grey, 2);

    box(12, 64, 190, 31, 8, soft);
    box(follow ? 107 : 15, 67, 92, 25, 6, line);
    text(61, 79, "Free", 13, follow ? grey : white, 1, true);
    text(153, 79, "Follow", 13, follow ? white : grey, 1, true);
    if (button("free", 12, 64, 95, 31) && follow) action = UiAction::ToggleCamera;
    if (button("follow", 107, 64, 95, 31) && !follow) action = UiAction::ToggleCamera;

    if (p.expanded) stroke(14, 107, 200, 107, line, 1);
    if (p.expanded && p.help) {
        text(14, 130, "Controls", 15, white, 0, true);
        constexpr const char* rows[][2] = {
            {"Move", "W A S D"}, {"Down / up", "Q   E"}, {"Look", "RMB + drag"}, {"Speed", "RMB + wheel"},
            {"Faster", "Shift"}, {"Roll", "U   O"}, {"Free / Follow", "V"}, {"Pause follow", "Space"},
            {"Step camera", "Left / Right"}, {"Snap nearest", "P"}, {"Toggle cameras", "C"}, {"Train pause", "T"},
            {"Split GT view", "G"}, {"SH Quant/FP32", "M"}, {"FP16 / FP32", "F"}, {"Add keyframe", "B"}, {"Save PLY", "K"}, {"Hide UI", "H"}, {"Fullscreen", "F11"}, {"Quit", "Esc"}
        };
        float row = 152;
        for (const auto& pair : rows) {
            text(14, row, pair[0], 12, grey);
            text(200, row, pair[1], 12, white, 2, true);
            row += 18;
        }
        text(14, h - 20, "Back to settings", 12, mint);
        if (button("back", 10, h - 33, 192, 26)) p.help = false;
    } else if (p.expanded) {
        text(14, 133, "Mode", 13, grey);
        box(73, 118, 128, 30, 6, soft);
        text(84, 133, mode_name(p.mode), 13, white, 0, true);
        chevron(187, 133, 1);
        if (button("mode", 73, 118, 128, 30)) OpenPopup("modes");
        SetNextWindowPos(at(73, 149));
        SetNextWindowSize({128 * k, 0});
        PushFont(fonts.regular ? fonts.regular : ImGui::GetFont(), 13 * k);
        PushStyleVar(ImGuiStyleVar_WindowPadding, {8 * k, 8 * k});
        PushStyleVar(ImGuiStyleVar_ItemSpacing, {8 * k, 4 * k});
        if (BeginPopup("modes")) {
            for (auto mode : {ViewMode::Splats, ViewMode::Depth, ViewMode::Points, ViewMode::Ellipsoids}) {
                BeginDisabled(mode == ViewMode::Points && !p.points_available);
                if (Selectable(mode_name(mode), p.mode == mode)) p.mode = mode;
                EndDisabled();
            }
            EndPopup();
        }
        PopStyleVar(2);
        PopFont();

        if (p.mode == ViewMode::Points) {
            text(14, 181, "Initial SfM point cloud", 13, grey);
        } else {
            button("scale", 10, 180, 194, 23);
            if (IsItemActive() && !p.resetting_scale) p.scale = std::max(dragged(), 0.01f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) {
                p.resetting_scale = true;
                p.scale = 1.0f;
            }
            if (!IsMouseDown(0)) p.resetting_scale = false;
            char val[16];
            std::snprintf(val, sizeof(val), "%.2f", p.scale);
            text(14, 169, "Scale", 13, grey);
            text(200, 169, val, 13, white, 2, true);
            track(191, std::clamp(p.scale, 0.0f, 1.0f));
        }
        text(14, 220, "Training cameras");
        if (button("cameras", 12, 205, 190, 30)) p.show_cameras = !p.show_cameras;
        box(169, 211, 31, 18, 9, p.show_cameras ? mint : IM_COL32(255, 255, 255, 53));
        d->AddCircleFilled(at(p.show_cameras ? 191 : 178, 220), 6 * k,
                           p.show_cameras ? IM_COL32(15, 19, 25, 255) : white);
        box(13, 241, 102, 26, 6, soft);
        text(64, 254, "Snap nearest", 12, white, 1, true);
        if (button("snap", 13, 241, 102, 26)) action = UiAction::Snap;
        for (int i : {-1, 1}) {
            const float a = 160 + 21 * i;
            box(a - 18, 241, 36, 26, 6, soft);
            stroke(a - 2 * i, 250, a + 2 * i, 254);
            stroke(a + 2 * i, 254, a - 2 * i, 258);
            if (button(i < 0 ? "prev" : "next", a - 18, 241, 36, 26))
                action = i < 0 ? UiAction::Previous : UiAction::Next;
        }
        if (follow) {
            if (p.paused) {
                box(14, 279, 3, 11, 1, mint);
                box(20, 279, 3, 11, 1, mint);
            } else {
                d->AddTriangleFilled(at(14, 279), at(14, 290), at(23, 284), mint);
            }
            text(30, 284, p.paused ? "Paused" : "Playing", 13, mint);
            text(200, 284, "Camera  " + std::to_string(p.camera_index + 1) + " / " + std::to_string(p.camera_count), 13, white, 2);
            if (button("pause", 10, 272, 192, 22)) action = UiAction::TogglePause;
            button("camera", 10, 296, 194, 23);
            if (IsItemActive() && p.camera_count > 1) {
                const size_t idx = std::lround(dragged() * (p.camera_count - 1));
                if (!p.paused || idx != p.camera_index) action = UiAction::Jump;
                p.camera_index = idx;
            }
            const float frac = p.camera_count > 1 ? float(p.camera_index) / (p.camera_count - 1) : 0.0f;
            track(307, frac);
        }
        if (p.live_training) {
            const float ty = follow ? 324.0f : 276.0f;
            stroke(14, ty, 200, ty, line, 1);
            char hdr[64];
            std::snprintf(hdr, sizeof(hdr), "Live Train  %u / %u", p.train_iter, p.train_max_iters);
            text(14, ty + 16, hdr, 12, mint, 0, true);
            char st[32];
            std::snprintf(st, sizeof(st), "SH %u", p.train_sh_deg);
            text(200, ty + 16, p.train_finished ? "Done" : st, 12, grey, 2);

            const float frac = p.train_max_iters > 0 ? float(p.train_iter) / float(p.train_max_iters) : 0.0f;
            box(14, ty + 29, 186, 4, 2.0f, line);
            box(14, ty + 29, 186 * std::clamp(frac, 0.0f, 1.0f), 4, 2.0f, mint);

            char meta[64];
            std::snprintf(meta, sizeof(meta), "loss %.4f  %.1fdB  %.1fs",
                          p.train_loss, p.train_psnr, p.train_elapsed_s);
            text(14, ty + 45, meta, 11, grey);

            // Live Loss (orange) & PSNR (mint) sparkline canvas.
            const float gx = 14.0f, gy = ty + 55.0f, gw = 186.0f, gh = 42.0f;
            box(gx, gy, gw, gh, 5.0f, IM_COL32(8, 11, 15, 220));
            d->AddRect(at(gx, gy), at(gx + gw, gy + gh), line, 5.0f * k);
            if (p.loss_history.size() >= 2) {
                float l_min = p.loss_history[0], l_max = p.loss_history[0];
                for (float v : p.loss_history) { l_min = std::min(l_min, v); l_max = std::max(l_max, v); }
                const float l_span = std::max(l_max - l_min, 1e-4f);
                std::vector<ImVec2> pts(p.loss_history.size());
                for (size_t i = 0; i < p.loss_history.size(); ++i) {
                    const float fx = float(i) / float(p.loss_history.size() - 1);
                    const float fy = std::clamp((p.loss_history[i] - l_min) / l_span, 0.0f, 1.0f);
                    pts[i] = at(gx + 3.0f + fx * (gw - 6.0f), gy + gh - 3.0f - fy * (gh - 6.0f));
                }
                d->AddPolyline(pts.data(), int(pts.size()), IM_COL32(255, 160, 64, 240), 0, 1.4f * k);
            }
            if (p.psnr_history.size() >= 2) {
                float p_min = p.psnr_history[0], p_max = p.psnr_history[0];
                for (float v : p.psnr_history) { p_min = std::min(p_min, v); p_max = std::max(p_max, v); }
                const float p_span = std::max(p_max - p_min, 0.5f);
                std::vector<ImVec2> pts(p.psnr_history.size());
                for (size_t i = 0; i < p.psnr_history.size(); ++i) {
                    const float fx = float(i) / float(p.psnr_history.size() - 1);
                    const float fy = std::clamp((p.psnr_history[i] - p_min) / p_span, 0.0f, 1.0f);
                    pts[i] = at(gx + 3.0f + fx * (gw - 6.0f), gy + gh - 3.0f - fy * (gh - 6.0f));
                }
                d->AddPolyline(pts.data(), int(pts.size()), mint, 0, 1.4f * k);
            }
            text(gx + 4.0f, gy + 7.0f, "Loss", 9, IM_COL32(255, 160, 64, 220));
            text(gx + gw - 4.0f, gy + 7.0f, "PSNR", 9, mint, 2);

            const float by = ty + 104.0f;
            box(13, by, 62, 24, 6, soft);
            text(44, by + 12, p.train_finished ? "Done" : (p.train_paused ? "Resume" : "Pause"), 11, white, 1, true);
            if (button("tr_pause", 13, by, 62, 24) && !p.train_finished) action = UiAction::ToggleTrainPause;

            box(79, by, 42, 24, 6, soft);
            text(100, by + 12, "+1", 11, white, 1, true);
            if (button("tr_step", 79, by, 42, 24) && !p.train_finished) action = UiAction::TrainSingleStep;

            char ipf[16];
            std::snprintf(ipf, sizeof(ipf), "%u/f", p.steps_per_frame);
            box(125, by, 36, 24, 6, soft);
            text(143, by + 12, ipf, 11, white, 1, true);
            if (button("tr_ipf", 125, by, 36, 24)) action = UiAction::CycleStepsPerFrame;

            box(165, by, 36, 24, 6, soft);
            text(183, by + 12, "PLY", 11, mint, 1, true);
            if (button("tr_save", 165, by, 36, 24)) action = UiAction::SaveCheckpoint;

            // Compressed exports + Split-screen GT toggle row.
            const float by2 = by + 28.0f;
            box(13, by2, 42, 22, 6, soft);
            text(34, by2 + 11, "SPZ", 10, mint, 1, true);
            if (button("tr_spz", 13, by2, 42, 22)) action = UiAction::SaveSpz;

            box(58, by2, 42, 22, 6, soft);
            text(79, by2 + 11, "SOG", 10, mint, 1, true);
            if (button("tr_sog", 58, by2, 42, 22)) action = UiAction::SaveSog;

            box(103, by2, 44, 22, 6, soft);
            text(125, by2 + 11, "Splat", 10, mint, 1, true);
            if (button("tr_splat", 103, by2, 44, 22)) action = UiAction::SaveSplat;

            box(150, by2, 51, 22, 6, p.split_gt ? IM_COL32(123, 233, 205, 55) : soft);
            text(175.5f, by2 + 11, p.split_gt ? "GT [G]" : "Split", 10,
                 p.split_available ? (p.split_gt ? mint : white) : grey, 1, true);
            if (button("tr_split", 150, by2, 51, 22) && p.split_available) action = UiAction::ToggleSplitGT;

            // Live Training -> Edit handoff & one-click textured TSDF mesh export.
            const float by3 = by2 + 26.0f;
            box(13, by3, 66, 22, 6, IM_COL32(123, 233, 205, 42));
            text(46, by3 + 11, "Edit", 10, mint, 1, true);
            if (button("tr_edit", 13, by3, 66, 22)) action = UiAction::HandOffLiveToEdit;

            box(83, by3, 57, 22, 6, soft);
            text(111.5f, by3 + 11, "USDZ", 10, mint, 1, true);
            if (button("tr_usdz", 83, by3, 57, 22)) action = UiAction::ExportMeshUsdz;

            box(144, by3, 57, 22, 6, soft);
            text(172.5f, by3 + 11, "GLB", 10, mint, 1, true);
            if (button("tr_glb", 144, by3, 57, 22)) action = UiAction::ExportMeshGlb;

            if (!p.save_status.empty()) {
                text(14, by3 + 30.0f, p.save_status, 10, mint);
            }
        }
        // Inspection filters, tone controls, keyframe path editor & VRAM readout.
        {
            const float iy = (follow ? 324.0f : 276.0f) + (p.live_training ? 208.0f : 0.0f);
            stroke(14, iy, 200, iy, line, 1);
            char vbuf[64];
            std::snprintf(vbuf, sizeof(vbuf), "VRAM %.1f MB (%s %s)",
                          p.vram_mb, p.compact_fp16 ? "FP16" : "FP32", p.sh_is_float ? "SH32" : "SH8");
            text(14, iy + 13, vbuf, 10, grey);

            box(13, iy + 24, 92, 18, 5, p.compact_fp16 ? IM_COL32(123, 233, 205, 50) : soft);
            text(59, iy + 33, p.compact_fp16 ? "FP16 [F]" : "FP32 [F]", 9,
                 p.fp16_toggle_available ? mint : grey, 1, true);
            if (button("fp16_mode", 13, iy + 24, 92, 18) && p.fp16_toggle_available) action = UiAction::ToggleFp16Layout;

            box(109, iy + 24, 92, 18, 5, (p.sh_toggle_available && !p.sh_is_float) ? IM_COL32(123, 233, 205, 50) : soft);
            text(155, iy + 33, p.sh_is_float ? "SH FP32 [M]" : "SH Quant [M]", 9,
                 p.sh_toggle_available ? mint : grey, 1, true);
            if (button("sh_mode", 109, iy + 24, 92, 18) && p.sh_toggle_available) action = UiAction::ToggleShMode;

            button("min_op", 10, iy + 56, 194, 20);
            if (IsItemActive() && !p.resetting_min_op) p.min_opacity = std::clamp(dragged() * 0.95f, 0.0f, 0.95f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) { p.resetting_min_op = true; p.min_opacity = 0.0f; }
            if (!IsMouseDown(0)) p.resetting_min_op = false;
            char ob[24];
            std::snprintf(ob, sizeof(ob), "%.2f", p.min_opacity);
            text(14, iy + 52, "Min α", 11, grey);
            text(200, iy + 52, p.min_opacity > 0.0f ? ob : "off", 11, white, 2, true);
            track(iy + 66, p.min_opacity / 0.95f);

            button("max_sc", 10, iy + 88, 194, 20);
            if (IsItemActive() && !p.resetting_max_sc) p.max_scale = std::clamp(dragged() * 2.0f, 0.0f, 2.0f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) { p.resetting_max_sc = true; p.max_scale = 0.0f; }
            if (!IsMouseDown(0)) p.resetting_max_sc = false;
            char sb[24];
            std::snprintf(sb, sizeof(sb), "%.2f", p.max_scale);
            text(14, iy + 84, "Max scale", 11, grey);
            text(200, iy + 84, p.max_scale > 0.0f ? sb : "off", 11, white, 2, true);
            track(iy + 98, p.max_scale / 2.0f);

            button("exp_ev", 10, iy + 120, 194, 20);
            if (IsItemActive() && !p.resetting_exp) p.exposure_ev = std::clamp((dragged() - 0.5f) * 8.0f, -4.0f, 4.0f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) { p.resetting_exp = true; p.exposure_ev = 0.0f; }
            if (!IsMouseDown(0)) p.resetting_exp = false;
            char eb[24];
            std::snprintf(eb, sizeof(eb), "%+.2f EV", p.exposure_ev);
            text(14, iy + 116, "Exposure", 11, grey);
            text(200, iy + 116, eb, 11, white, 2, true);
            track(iy + 130, (p.exposure_ev + 4.0f) / 8.0f);

            button("gamma_s", 10, iy + 152, 194, 20);
            if (IsItemActive() && !p.resetting_gamma) p.gamma = std::clamp(0.5f + dragged() * 2.0f, 0.5f, 2.5f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) { p.resetting_gamma = true; p.gamma = 1.0f; }
            if (!IsMouseDown(0)) p.resetting_gamma = false;
            char gb[24];
            std::snprintf(gb, sizeof(gb), "%.2f", p.gamma);
            text(14, iy + 148, "Gamma", 11, grey);
            text(200, iy + 148, gb, 11, white, 2, true);
            track(iy + 162, (p.gamma - 0.5f) / 2.0f);

            // 2D Mip / EWA anti-aliasing filter selector.
            const float my = iy + 178.0f;
            text(14, my + 10, "2D Filter", 10, grey);
            const struct { const char* lbl; float val; float bx; } fopts[3] = {
                {"Mip 0.1", 0.1f, 68.0f}, {"EWA 0.3", 0.3f, 114.0f}, {"Off", 0.0f, 160.0f}};
            for (int fi = 0; fi < 3; ++fi) {
                const bool sel = std::fabs(p.filter_2d_var - fopts[fi].val) < 0.02f;
                const float bw = (fi == 2) ? 41.0f : 43.0f;
                box(fopts[fi].bx, my, bw, 20, 5, sel ? IM_COL32(123, 233, 205, 55) : soft);
                text(fopts[fi].bx + bw * 0.5f, my + 10, fopts[fi].lbl, 9, sel ? mint : white, 1, true);
                char bid[16];
                std::snprintf(bid, sizeof(bid), "f2d_%d", fi);
                if (button(bid, fopts[fi].bx, my, bw, 20)) p.filter_2d_var = fopts[fi].val;
            }

            // MetalFX spatial / temporal upscaling selector.
            const float fxy = iy + 204.0f;
            text(14, fxy + 10, "FX Spat", 10, grey);
            const struct { const char* lbl; float val; float bx; } uopts[3] = {
                {"Off", 1.0f, 68.0f}, {"0.67x", 0.67f, 114.0f}, {"0.5x", 0.5f, 160.0f}};
            for (int ui = 0; ui < 3; ++ui) {
                const bool is_off = (uopts[ui].val >= 0.99f);
                const bool sel = is_off ? (p.upscale >= 0.99f)
                                        : (p.upscale_mode == UpscaleMode::Spatial && std::fabs(p.upscale - uopts[ui].val) < 0.05f);
                const float bw = (ui == 2) ? 41.0f : 43.0f;
                box(uopts[ui].bx, fxy, bw, 20, 5, sel ? IM_COL32(123, 233, 205, 55) : soft);
                text(uopts[ui].bx + bw * 0.5f, fxy + 10, uopts[ui].lbl, 9, sel ? mint : white, 1, true);
                char bid[16];
                std::snprintf(bid, sizeof(bid), "mfx_%d", ui);
                if (button(bid, uopts[ui].bx, fxy, bw, 20)) {
                    p.upscale = uopts[ui].val;
                    p.upscale_mode = UpscaleMode::Spatial;
                }
            }
            const float txy = iy + 228.0f;
            text(14, txy + 10, "FX Temp", 10, grey);
            const struct { const char* lbl; float val; float bx; float bw; } topts[2] = {
                {"0.67x", 0.67f, 68.0f, 64.0f}, {"0.5x", 0.5f, 136.0f, 65.0f}};
            for (int ti = 0; ti < 2; ++ti) {
                const bool sel = (p.upscale_mode == UpscaleMode::Temporal && std::fabs(p.upscale - topts[ti].val) < 0.05f);
                box(topts[ti].bx, txy, topts[ti].bw, 20, 5, sel ? IM_COL32(123, 233, 205, 55) : soft);
                text(topts[ti].bx + topts[ti].bw * 0.5f, txy + 10, topts[ti].lbl, 9, sel ? mint : white, 1, true);
                char bid[16];
                std::snprintf(bid, sizeof(bid), "mfxt_%d", ti);
                if (button(bid, topts[ti].bx, txy, topts[ti].bw, 20)) {
                    p.upscale = topts[ti].val;
                    p.upscale_mode = UpscaleMode::Temporal;
                }
            }

            // Keyframe path editor.
            const float ky = iy + 258.0f;
            char kb[48];
            std::snprintf(kb, sizeof(kb), "Path Keys: %zu", p.keyframe_count);
            text(14, ky + 10, kb, 11, grey);
            box(106, ky, 50, 20, 5, soft);
            text(131, ky + 10, "Add [B]", 10, mint, 1, true);
            if (button("kf_add", 106, ky, 50, 20)) action = UiAction::AddKeyframe;
            box(160, ky, 41, 20, 5, soft);
            text(180, ky + 10, "Clear", 10, white, 1, true);
            if (button("kf_clr", 160, ky, 41, 20)) action = UiAction::ClearKeyframes;

            const float ky2 = ky + 24.0f;
            box(13, ky2, 54, 20, 5, p.playing_keyframes ? IM_COL32(123, 233, 205, 55) : soft);
            text(40, ky2 + 10, p.playing_keyframes ? "Stop" : "Play", 10,
                 p.keyframe_count >= 2 ? mint : grey, 1, true);
            if (button("kf_play", 13, ky2, 54, 20) && p.keyframe_count >= 2) action = UiAction::PlayKeyframes;

            box(71, ky2, 62, 20, 5, soft);
            text(102, ky2 + 10, "Save JSON", 10, p.keyframe_count >= 1 ? white : grey, 1, true);
            if (button("kf_save", 71, ky2, 62, 20) && p.keyframe_count >= 1) action = UiAction::SaveKeyframes;

            box(137, ky2, 64, 20, 5, soft);
            text(169, ky2 + 10, "Export MP4", 10, p.keyframe_count >= 2 ? mint : grey, 1, true);
            if (button("kf_mp4", 137, ky2, 64, 20) && p.keyframe_count >= 2) action = UiAction::ExportKeyframeVideo;

            if (!p.live_training && !p.save_status.empty() && !p.edit_open) {
                text(14, ky2 + 27.0f, p.save_status, 10, mint);
            }
        }
        // Collapsible interactive Edit section (view mode only).
        if (show_edit_toggle) {
            const float ey = (follow ? 324.0f : 276.0f) + 312.0f;
            stroke(14, ey, 200, ey, line, 1);
            text(14, ey + 15.0f, p.edit_open ? "Edit Scene" : "Edit Scene...", 12, mint, 0, true);
            chevron(192, ey + 15.0f, p.edit_open ? -1 : 1);
            if (button("edit_toggle", 10, ey + 3.0f, 194, 24)) action = UiAction::ToggleEditPanel;

            if (p.edit_open) {
                char cntb[64];
                std::snprintf(cntb, sizeof(cntb), "%zu / %zu alive", p.edit_alive_count, p.edit_total_count);
                text(14, ey + 35.0f, cntb, 10, grey);
                box(116, ey + 26.0f, 41, 19, 5, p.edit_undo_count > 0 ? soft : IM_COL32(255,255,255,8));
                text(136.5f, ey + 35.5f, "Undo", 9, p.edit_undo_count > 0 ? white : grey, 1, true);
                if (button("ed_undo", 116, ey + 26.0f, 41, 19) && p.edit_undo_count > 0) action = UiAction::EditUndo;
                box(160, ey + 26.0f, 41, 19, 5, p.edit_redo_count > 0 ? soft : IM_COL32(255,255,255,8));
                text(180.5f, ey + 35.5f, "Redo", 9, p.edit_redo_count > 0 ? white : grey, 1, true);
                if (button("ed_redo", 160, ey + 26.0f, 41, 19) && p.edit_redo_count > 0) action = UiAction::EditRedo;

                // Crop toggle & Box/Sphere switch.
                const float cy = ey + 52.0f;
                box(13, cy, 56, 20, 5, p.edit_crop_enabled ? IM_COL32(123,233,205,55) : soft);
                text(41, cy + 10, p.edit_crop_enabled ? "Crop On" : "Crop Off", 9, p.edit_crop_enabled ? mint : white, 1, true);
                if (button("ed_crop_en", 13, cy, 56, 20)) p.edit_crop_enabled = !p.edit_crop_enabled;
                box(73, cy, 42, 20, 5, !p.edit_crop_sphere ? IM_COL32(123,233,205,45) : soft);
                text(94, cy + 10, "Box", 9, !p.edit_crop_sphere ? mint : white, 1, true);
                if (button("ed_box", 73, cy, 42, 20)) p.edit_crop_sphere = false;
                box(119, cy, 42, 20, 5, p.edit_crop_sphere ? IM_COL32(123,233,205,45) : soft);
                text(140, cy + 10, "Sphere", 9, p.edit_crop_sphere ? mint : white, 1, true);
                if (button("ed_sph", 119, cy, 42, 20)) p.edit_crop_sphere = true;
                box(165, cy, 36, 20, 5, soft);
                text(183, cy + 10, "Reset", 9, white, 1, true);
                if (button("ed_rst", 165, cy, 36, 20)) action = UiAction::EditResetCrop;

                // Compact X/Y/Z min & max sliders (ImGui native SliderFloat for precision).
                SetCursorScreenPos(at(14, cy + 25.0f));
                PushItemWidth(86 * k);
                PushStyleVar(ImGuiStyleVar_FramePadding, {3 * k, 2 * k});
                PushStyleVar(ImGuiStyleVar_ItemSpacing, {4 * k, 3 * k});
                PushFont(fonts.regular ? fonts.regular : ImGui::GetFont(), 10 * k);
                const char* axes[3] = {"X", "Y", "Z"};
                for (int ax = 0; ax < 3; ++ax) {
                    const float lo = p.edit_scene_min[ax], hi = p.edit_scene_max[ax];
                    char id0[16], id1[16];
                    std::snprintf(id0, sizeof(id0), "##mn%d", ax);
                    std::snprintf(id1, sizeof(id1), "##mx%d", ax);
                    SetCursorScreenPos(at(14, cy + 25.0f + ax * 20.0f));
                    TextColored(ImVec4(0.73f, 0.76f, 0.79f, 1.0f), "%s", axes[ax]);
                    SetCursorScreenPos(at(26, cy + 23.0f + ax * 20.0f));
                    if (SliderFloat(id0, &p.edit_box_min[ax], lo, hi, "%.2f")) {
                        p.edit_box_min[ax] = std::min(p.edit_box_min[ax], p.edit_box_max[ax]);
                        p.edit_crop_enabled = true;
                    }
                    SetCursorScreenPos(at(115, cy + 23.0f + ax * 20.0f));
                    if (SliderFloat(id1, &p.edit_box_max[ax], lo, hi, "%.2f")) {
                        p.edit_box_max[ax] = std::max(p.edit_box_max[ax], p.edit_box_min[ax]);
                        p.edit_crop_enabled = true;
                    }
                }
                PopFont();
                PopStyleVar(2);
                PopItemWidth();

                const float cby = cy + 88.0f;
                box(13, cby, 91, 20, 5, soft);
                text(58.5f, cby + 10, "Crop Inside", 10, mint, 1, true);
                if (button("ed_cin", 13, cby, 91, 20)) action = UiAction::EditCropInside;
                box(108, cby, 93, 20, 5, soft);
                text(154.5f, cby + 10, "Crop Outside", 10, white, 1, true);
                if (button("ed_cout", 108, cby, 93, 20)) action = UiAction::EditCropOutside;

                // Brush Delete toggle + radius slider.
                const float bry = cby + 26.0f;
                box(13, bry, 92, 20, 5, p.edit_brush_mode ? IM_COL32(255,110,90,90) : soft);
                text(59, bry + 10, p.edit_brush_mode ? "Brush: Shift+LMB" : "Brush Delete", 9,
                     p.edit_brush_mode ? white : grey, 1, true);
                if (button("ed_br_en", 13, bry, 92, 20)) p.edit_brush_mode = !p.edit_brush_mode;
                SetCursorScreenPos(at(110, bry + 1.0f));
                PushItemWidth(90 * k);
                PushStyleVar(ImGuiStyleVar_FramePadding, {3 * k, 2 * k});
                PushFont(fonts.regular ? fonts.regular : ImGui::GetFont(), 10 * k);
                SliderFloat("##brad", &p.edit_brush_radius, 8.0f, 120.0f, "r=%.0fpx");
                PopFont();
                PopStyleVar();
                PopItemWidth();

                // Orientation & scale transforms.
                const float xfy = bry + 26.0f;
                box(13, xfy, 61, 20, 5, soft);
                text(43.5f, xfy + 10, "Auto-Level", 9, white, 1, true);
                if (button("ed_lvl", 13, xfy, 61, 20)) action = UiAction::EditAutoLevel;
                box(77, xfy, 54, 20, 5, soft);
                text(104, xfy + 10, "Recenter", 9, white, 1, true);
                if (button("ed_rec", 77, xfy, 54, 20)) action = UiAction::EditRecenter;
                box(134, xfy, 32, 20, 5, soft);
                text(150, xfy + 10, "0.5x", 9, white, 1, true);
                if (button("ed_sh", 134, xfy, 32, 20)) action = UiAction::EditScaleHalf;
                box(169, xfy, 32, 20, 5, soft);
                text(185, xfy + 10, "2x", 9, white, 1, true);
                if (button("ed_sd", 169, xfy, 32, 20)) action = UiAction::EditScaleDouble;

                // Export edited scene buttons.
                const float exy = xfy + 26.0f;
                text(14, exy - 4.0f, "Export Edited", 9, grey);
                const float eby = exy + 6.0f;
                box(13, eby, 44, 20, 5, soft);
                text(35, eby + 10, "SOG", 9, mint, 1, true);
                if (button("ed_sog", 13, eby, 44, 20)) action = UiAction::EditExportSog;
                box(60, eby, 44, 20, 5, soft);
                text(82, eby + 10, "SPZ", 9, mint, 1, true);
                if (button("ed_spz", 60, eby, 44, 20)) action = UiAction::EditExportSpz;
                box(107, eby, 46, 20, 5, soft);
                text(130, eby + 10, "Splat", 9, white, 1, true);
                if (button("ed_spl", 107, eby, 46, 20)) action = UiAction::EditExportSplat;
                box(156, eby, 45, 20, 5, soft);
                text(178.5f, eby + 10, "PLY", 9, white, 1, true);
                if (button("ed_ply", 156, eby, 45, 20)) action = UiAction::EditExportPly;

                const float mby = eby + 24.0f;
                box(13, mby, 92, 20, 5, soft);
                text(59, mby + 10, "Mesh USDZ", 9, mint, 1, true);
                if (button("ed_usdz", 13, mby, 92, 20)) action = UiAction::ExportMeshUsdz;
                box(109, mby, 92, 20, 5, soft);
                text(155, mby + 10, "Mesh GLB", 9, mint, 1, true);
                if (button("ed_glb", 109, mby, 92, 20)) action = UiAction::ExportMeshGlb;

                if (!p.save_status.empty()) {
                    text(14, mby + 30.0f, p.save_status, 10, mint);
                }
            }
        }
        text(14, h - 20, "Controls", 13, mint);
        text(200, h - 20, "?", 13, grey, 2, true);
        if (button("controls", 10, h - 33, 192, 26)) p.help = true;
    }
    if (toggle) {
        p.expanded = !p.expanded;
        p.help = false;
    }
    End();
    return action;
}

struct InputState {
    double x = 0, y = 0, wheel = 0;
    std::vector<int> keys;
    std::vector<std::string> dropped_paths;
    bool cmd_undo = false;
    bool cmd_redo = false;
};

int parse_int(const std::string& opt, const std::string& text) {
    int v = 0;
    const char* end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || v < 0)
        throw std::runtime_error("Invalid integer for " + opt + ": " + text);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string source_path;
        std::string images_dir = "images";
        std::string headless_png;
        std::string export_frames_dir;
        std::string export_video_path;
        std::string keyframes_path;
        int num_frames = 120;
        int video_fps = 30;
        float min_opacity = 0.0f;
        float max_scale = 0.0f;
        float exposure_ev = 0.0f;
        float gamma = 1.0f;
        float upscale = 1.0f;
        UpscaleMode upscale_mode = UpscaleMode::Spatial;
        bool lambda_normal_explicit = false;
        bool lambda_distort_explicit = false;
        bool opacity_reg_explicit = false;
        bool mip_explicit = false;
        int iteration = -1;
        int resolution = -1;
        int req_w = 0, req_h = 0;
        bool live_train = false;
        bool eval_split = false;
        int progressive_override = -1;
        bool fp16_sh = true;
        bool use_fp16 = true;
        uint32_t steps_per_frame = 2;
        bool initial_split_gt = false;
        float initial_split_x = 0.5f;
        bool lambda_depth_explicit = false;
        bool filter_2d_explicit = false;
        igs_metal::SceneLoadOptions load_opts{};
        igs_metal::TrainConfig tcfg{};
        ViewMode initial_mode = ViewMode::Splats;
        bool initial_cameras = false;
        float initial_scale = 1.0f;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[i];
            };
            if (arg == "-h" || arg == "--help") {
                std::cout << kUsage << "\n";
                return 0;
            } else if (arg == "--train") {
                live_train = true;
            } else if (arg == "-s" || arg == "--source_path") {
                source_path = next();
                live_train = true;
            } else if (arg == "-i" || arg == "--images") {
                images_dir = next();
                load_opts.images_dir = images_dir;
            } else if (arg == "-r" || arg == "--resolution") {
                resolution = std::stoi(next());
                load_opts.resolution = resolution;
            } else if (arg == "--masks") {
                load_opts.masks_dir = next();
            } else if (arg == "--alpha_masks") {
                load_opts.alpha_masks = true;
            } else if (arg == "--invert_masks") {
                load_opts.invert_masks = true;
            } else if (arg == "--no_undistort") {
                load_opts.undistort = false;
            } else if (arg == "--low_vram") {
                load_opts.image_cache_mb = 384;
            } else if (arg == "--appearance") {
                tcfg.use_appearance = true;
            } else if (arg == "--bilagrid") {
                tcfg.use_bilagrid = true;
            } else if (arg == "--bilagrid_lr") {
                tcfg.bilagrid_lr = std::max(0.0f, std::stof(next()));
            } else if (arg == "--bilagrid_tv") {
                tcfg.bilagrid_tv = std::max(0.0f, std::stof(next()));
            } else if (arg == "--2dgs") {
                tcfg.use_2dgs = true;
            } else if (arg == "--lambda_normal") {
                tcfg.lambda_normal = std::max(0.0f, std::stof(next()));
                lambda_normal_explicit = true;
            } else if (arg == "--normal_from_iter") {
                tcfg.normal_from_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (arg == "--lambda_opacity_reg") {
                tcfg.lambda_opacity_reg = std::max(0.0f, std::stof(next()));
                opacity_reg_explicit = true;
            } else if (arg == "--lambda_scale_reg") {
                tcfg.lambda_scale_reg = std::max(0.0f, std::stof(next()));
            } else if (arg == "--mcmc") {
                tcfg.use_mcmc = true;
            } else if (arg == "--mcmc_cap") {
                tcfg.mcmc_cap = static_cast<uint32_t>(std::max(1, std::stoi(next())));
            } else if (arg == "--mcmc_noise_lr") {
                tcfg.mcmc_noise_lr = std::max(0.0f, std::stof(next()));
            } else if (arg == "--mcmc_grad_weight") {
                tcfg.mcmc_grad_weight = std::max(0.0f, std::stof(next()));
            } else if (arg == "--lambda_distort") {
                tcfg.lambda_distort = std::max(0.0f, std::stof(next()));
                lambda_distort_explicit = true;
            } else if (arg == "--distort_from_iter") {
                tcfg.distort_from_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (arg == "--mip_splatting") {
                tcfg.use_mip_splatting = true;
                mip_explicit = true;
            } else if (arg == "--no_mip_splatting") {
                tcfg.use_mip_splatting = false;
                mip_explicit = true;
            } else if (arg == "--quality") {
                tcfg.quality_preset = igs_metal::QualityPreset::Quality;
            } else if (arg == "--fast_preset") {
                tcfg.quality_preset = igs_metal::QualityPreset::Fast;
            } else if (arg == "--fast_ssim") {
                tcfg.use_ssim_11x11 = false;
            } else if (arg == "--mip_3d_filter_size") {
                tcfg.mip_3d_filter_size = std::max(0.0f, std::stof(next()));
            } else if (arg == "--filter_2d_var") {
                tcfg.filter_2d_var = std::max(0.0f, std::stof(next()));
                filter_2d_explicit = true;
            } else if (arg == "--depths") {
                load_opts.depths_dir = next();
            } else if (arg == "--depth_mode") {
                const std::string dm = next();
                if (dm == "inv") tcfg.depth_mode = 0u;
                else if (dm == "metric") tcfg.depth_mode = 1u;
                else if (dm == "pearson") tcfg.depth_mode = 2u;
                else if (dm == "pearson_disp") tcfg.depth_mode = 3u;
                else throw std::runtime_error("Unknown --depth_mode: " + dm);
            } else if (arg == "--lambda_depth") {
                tcfg.lambda_depth = std::max(0.0f, std::stof(next()));
                lambda_depth_explicit = true;
            } else if (arg == "--depth_decay") {
                tcfg.depth_decay = std::clamp(std::stof(next()), 0.0f, 1.0f);
            } else if (arg == "--depth_scale") {
                load_opts.depth_scale = std::max(0.0f, std::stof(next()));
            } else if (arg == "--async_pipeline") {
                tcfg.async_pipeline = true;
            } else if (arg == "--no_async_pipeline") {
                tcfg.async_pipeline = false;
            } else if (arg == "--iterations") {
                tcfg.iterations = static_cast<uint32_t>(std::max(1, std::stoi(next())));
            } else if (arg == "--steps-per-frame") {
                steps_per_frame = static_cast<uint32_t>(std::clamp(std::stoi(next()), 1, 16));
            } else if (arg == "--split-gt") {
                initial_split_gt = true;
                initial_split_x = std::clamp(std::stof(next()), 0.02f, 0.98f);
            } else if (arg == "--eval") {
                eval_split = true;
                load_opts.eval_split = true;
            } else if (arg == "--white_background" || arg == "-w") {
                tcfg.white_background = true;
            } else if (arg == "--progressive") {
                progressive_override = 1;
            } else if (arg == "--no_progressive") {
                progressive_override = 0;
            } else if (arg == "--fp32_sh_moments") {
                fp16_sh = false;
            } else if (arg == "--fp16") {
                use_fp16 = true;
            } else if (arg == "--no-fp16") {
                use_fp16 = false;
            } else if (arg == "-m" || arg == "--model_path") {
                model_path = next();
            } else if (arg == "--iteration") {
                iteration = parse_int("--iteration", next());
            } else if (arg == "--headless-png") {
                headless_png = next();
            } else if (arg == "--export-frames") {
                export_frames_dir = next();
            } else if (arg == "--export-video") {
                export_video_path = next();
            } else if (arg == "--num-frames") {
                num_frames = std::max(1, parse_int("--num-frames", next()));
            } else if (arg == "--video-fps") {
                video_fps = std::max(1, parse_int("--video-fps", next()));
            } else if (arg == "--min-opacity") {
                min_opacity = std::clamp(std::stof(next()), 0.0f, 0.99f);
            } else if (arg == "--max-scale") {
                max_scale = std::max(0.0f, std::stof(next()));
            } else if (arg == "--exposure") {
                exposure_ev = std::clamp(std::stof(next()), -4.0f, 4.0f);
            } else if (arg == "--gamma") {
                gamma = std::clamp(std::stof(next()), 0.5f, 2.5f);
            } else if (arg == "--upscale") {
                upscale = std::clamp(std::stof(next()), 0.5f, 1.0f);
            } else if (arg == "--upscale_mode") {
                const std::string um = next();
                if (um == "spatial") upscale_mode = UpscaleMode::Spatial;
                else if (um == "temporal") upscale_mode = UpscaleMode::Temporal;
                else throw std::runtime_error("Unknown --upscale_mode (expected spatial|temporal): " + um);
            } else if (arg == "--keyframes") {
                keyframes_path = next();
            } else if (arg == "--width") {
                req_w = parse_int("--width", next());
            } else if (arg == "--height") {
                req_h = parse_int("--height", next());
            } else if (arg == "--mode") {
                const std::string m = next();
                if (m == "splats") initial_mode = ViewMode::Splats;
                else if (m == "depth") initial_mode = ViewMode::Depth;
                else if (m == "points") initial_mode = ViewMode::Points;
                else if (m == "ellipsoids") initial_mode = ViewMode::Ellipsoids;
                else throw std::runtime_error("Unknown --mode: " + m);
            } else if (arg == "--cameras") {
                initial_cameras = true;
            } else if (arg == "--scale") {
                initial_scale = std::max(0.01f, std::stof(next()));
            } else if (!arg.empty() && arg[0] != '-' && model_path.empty()) {
                model_path = arg;
            } else {
                throw std::runtime_error("Unrecognized argument: " + arg);
            }
        }
        if (tcfg.use_2dgs && !lambda_normal_explicit) tcfg.lambda_normal = 0.05f;
        if (tcfg.use_2dgs && !lambda_distort_explicit) tcfg.lambda_distort = 2.0f;
        if (tcfg.use_mcmc) {
            if (!opacity_reg_explicit) tcfg.lambda_opacity_reg = 5.0e-4f;
        }
        if (tcfg.use_bilagrid && tcfg.use_appearance) tcfg.use_appearance = false;
        if (live_train && source_path.empty()) {
            std::cerr << kUsage << "\n";
            return 2;
        }
        const bool is_offscreen = !headless_png.empty() || !export_frames_dir.empty() || !export_video_path.empty();
        bool welcome_mode = (!live_train && model_path.empty());
        if (welcome_mode && is_offscreen) {
            std::cerr << kUsage << "\n";
            return 2;
        }

        // Register macOS Finder / Dock open-document Apple Event handler.
        InstantGSOpenHandler* open_handler = [[InstantGSOpenHandler alloc] init];
        [[NSAppleEventManager sharedAppleEventManager]
            setEventHandler:open_handler
                andSelector:@selector(handleOpenDocumentsEvent:withReplyEvent:)
              forEventClass:kCoreEventClass
                 andEventID:kAEOpenDocuments];
        (void)open_handler;

        igs_metal::MetalContext ctx;
        igs_metal::MetalRasterizer rasterizer(ctx);

        igs::ModelFolder model{};
        igs::PlyGaussians ply{};
        std::vector<igs::Point> sfm_points;
        std::vector<const igs_metal::ColmapView*> camera_gt_views;
        std::unique_ptr<igs_metal::LiveTrainSession> live_session;

        int win_w = 1280, win_h = 720;
        if (req_w > 0) win_w = req_w;
        if (req_h > 0) win_h = req_h;
        EditState edit;
        PanelState panel;

        if (live_train) {
            if (!lambda_depth_explicit && !load_opts.depths_dir.empty() && load_opts.depths_dir != "none") {
                tcfg.lambda_depth = 0.1f;
            }
            if (tcfg.lambda_depth <= 0.0f && load_opts.depths_dir.empty()) {
                load_opts.depths_dir = "none";
            }
            {
                igs_metal::ScheduleOverrides ov{};
                ov.opacity_reg_explicit = opacity_reg_explicit;
                ov.mip_explicit = mip_explicit;
                igs_metal::apply_training_schedule(tcfg, ov);
            }
            const bool progressive = (progressive_override == 1) ||
                                     (progressive_override == -1 && tcfg.iterations >= 800u);
            auto colmap = igs_metal::load_scene(ctx, source_path, load_opts);
            live_session = std::make_unique<igs_metal::LiveTrainSession>(
                ctx, rasterizer, std::move(colmap), tcfg, progressive, fp16_sh, eval_split,
                false, load_opts.image_cache_mb);

            const auto& cs = live_session->scene();
            model.model_path = model_path.empty() ? "./live_checkpoint" : model_path;
            model.compact_box_mult = tcfg.compact_box_mult;
            model.background = live_session->background();
            model.cameras_extent = cs.cameras_extent;
            auto append_cam = [&](const igs_metal::ColmapView& v) {
                igs::CameraEntry e{};
                e.id = static_cast<int>(model.train_cameras.size());
                e.width = static_cast<int>(v.width);
                e.height = static_cast<int>(v.height);
                e.position = v.position;
                e.rotation = v.rotation;
                e.fx = v.fx;
                e.fy = v.fy;
                model.train_cameras.push_back(e);
            };
            for (const auto& v : cs.test_views) {
                append_cam(v);
                camera_gt_views.push_back(&v);
            }
            for (const auto& v : cs.train_views) {
                append_cam(v);
                camera_gt_views.push_back(&v);
            }

            const size_t n_pts = cs.points_xyz.size() / 3u;
            sfm_points.resize(n_pts);
            for (size_t i = 0; i < n_pts; ++i) {
                for (int k = 0; k < 3; ++k) {
                    sfm_points[i].xyz[k] = cs.points_xyz[3 * i + k];
                    sfm_points[i].rgb[k] = std::clamp(cs.points_rgb[3 * i + k], 0.0f, 1.0f);
                }
            }
            std::cout << "InstantGS Metal Live Viewer initialized with " << n_pts
                      << " SfM points, " << cs.train_views.size() << " train views on "
                      << ctx.device_name() << "\n";
        } else if (welcome_mode) {
            build_orbit_cameras_from_points(nullptr, 0u, win_w, win_h, model);
        } else {
            auto staged = stage_viewer_scene(model_path, iteration, win_w, win_h, ctx);
            if (!filter_2d_explicit && staged.sog_filter_2d_var >= 0.0f) {
                tcfg.filter_2d_var = staged.sog_filter_2d_var;
            }
            const std::vector<float> init_rest = staged.sh_rest_f;
            const std::vector<float> init_oplin = staged.opacity_linear;
            const uint32_t init_deg = staged.sh_degree;
            const float init_cbm = staged.compact_box_mult;
            const bool init_2dgs = staged.is_2dgs;
            const std::string init_mtag = staged.model_tag;
            commit_viewer_scene(std::move(staged), rasterizer, model, ply, sfm_points, use_fp16);
            edit.init_from_staged(ply, init_rest, init_oplin, init_deg, init_cbm, init_2dgs, init_mtag, model_path, panel);
        }

        std::vector<igs::CameraEntry> user_keyframes;
        if (!keyframes_path.empty()) {
            user_keyframes = load_keyframes_json(keyframes_path);
            std::cout << "Loaded " << user_keyframes.size() << " camera keyframes from " << keyframes_path << "\n";
        }

        const auto first_cam = igs::camera_from_entry(model.train_cameras.front(), win_w, win_h);
        if (req_w > 0) win_w = req_w;
        if (req_h > 0) win_h = req_h;
        rasterizer.set_min_opacity_cutoff(min_opacity);
        rasterizer.set_max_scale_cutoff(max_scale);
        rasterizer.set_filter_2d_var(tcfg.filter_2d_var);

        auto render_path_video = [&](const std::vector<igs::CameraEntry>& path_keys,
                                     const std::string& out_frames_dir,
                                     const std::string& out_video_file,
                                     ViewMode rmode,
                                     bool show_cams,
                                     float rscale,
                                     float rev,
                                     float rgamma,
                                     int nframes,
                                     int fps,
                                     int vw, int vh) {
            std::string frames_dir;
            ScopedDirRemover temp_frames_guard;
            if (!out_frames_dir.empty()) {
                frames_dir = out_frames_dir;
                std::filesystem::create_directories(frames_dir);
            } else {
                const auto vparent = std::filesystem::path(out_video_file).parent_path();
                if (!vparent.empty()) std::filesystem::create_directories(vparent);
                const auto base_tmp = !vparent.empty() ? vparent : std::filesystem::temp_directory_path();
                std::string tmpl = (base_tmp / ".instantgs_frames_XXXXXX").string();
                char* created = mkdtemp(tmpl.data());
                if (!created) {
                    throw std::runtime_error("Failed to create temporary frames directory under " + base_tmp.string());
                }
                frames_dir = created;
                temp_frames_guard.path = frames_dir;
                temp_frames_guard.active = true;
            }

            @autoreleasepool {
                id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
                const bool want_fx = (upscale < 0.99f);
                const bool use_temp_fx = want_fx && (upscale_mode == UpscaleMode::Temporal) &&
                                         (rmode == ViewMode::Splats) &&
                                         [MTLFXTemporalScalerDescriptor supportsDevice:dev];
                const bool use_spat_fx = want_fx && !use_temp_fx &&
                                         [MTLFXSpatialScalerDescriptor supportsDevice:dev];
                const int rw = (use_temp_fx || use_spat_fx) ? std::max(64, int(std::lround(vw * upscale))) : vw;
                const int rh = (use_temp_fx || use_spat_fx) ? std::max(64, int(std::lround(vh * upscale))) : vh;
                id<MTLFXSpatialScaler> fx_scaler = nil;
                id<MTLFXTemporalScaler> fx_temp = nil;
                if (use_temp_fx) {
                    MTLFXTemporalScalerDescriptor* txd = [[MTLFXTemporalScalerDescriptor alloc] init];
                    txd.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
                    txd.depthTextureFormat = MTLPixelFormatR32Float;
                    txd.motionTextureFormat = MTLPixelFormatRG16Float;
                    txd.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
                    txd.inputWidth = rw; txd.inputHeight = rh;
                    txd.outputWidth = vw; txd.outputHeight = vh;
                    txd.autoExposureEnabled = NO;
                    txd.requiresSynchronousInitialization = YES;
                    fx_temp = [txd newTemporalScalerWithDevice:dev];
                    if (fx_temp) {
                        fx_temp.depthReversed = NO;
                        fx_temp.motionVectorScaleX = 1.0f;
                        fx_temp.motionVectorScaleY = 1.0f;
                    }
                } else if (use_spat_fx) {
                    MTLFXSpatialScalerDescriptor* fxd = [[MTLFXSpatialScalerDescriptor alloc] init];
                    fxd.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
                    fxd.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
                    fxd.inputWidth = rw;
                    fxd.inputHeight = rh;
                    fxd.outputWidth = vw;
                    fxd.outputHeight = vh;
                    fxd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
                    fx_scaler = [fxd newSpatialScalerWithDevice:dev];
                }

                MTLTextureDescriptor* td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:vw height:vh mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> target_tex = [dev newTextureWithDescriptor:td];

                MTLTextureDescriptor* sd = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:vw height:vh mipmapped:NO];
                sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget |
                           (fx_temp ? fx_temp.outputTextureUsage : (fx_scaler ? fx_scaler.outputTextureUsage : 0));
                sd.storageMode = MTLStorageModePrivate;
                id<MTLTexture> splat_tex = [dev newTextureWithDescriptor:sd];

                id<MTLTexture> splat_low_tex = nil;
                id<MTLTexture> depth_low_tex = nil;
                id<MTLTexture> motion_low_tex = nil;
                if (fx_temp || fx_scaler) {
                    MTLTextureDescriptor* ld = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                     width:rw height:rh mipmapped:NO];
                    ld.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                               (fx_temp ? fx_temp.colorTextureUsage : fx_scaler.colorTextureUsage);
                    ld.storageMode = MTLStorageModePrivate;
                    splat_low_tex = [dev newTextureWithDescriptor:ld];
                }
                if (fx_temp) {
                    MTLTextureDescriptor* dd = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                     width:rw height:rh mipmapped:NO];
                    dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_temp.depthTextureUsage;
                    dd.storageMode = MTLStorageModePrivate;
                    depth_low_tex = [dev newTextureWithDescriptor:dd];

                    MTLTextureDescriptor* md = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                     width:rw height:rh mipmapped:NO];
                    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_temp.motionTextureUsage;
                    md.storageMode = MTLStorageModePrivate;
                    motion_low_tex = [dev newTextureWithDescriptor:md];
                }

                igs::FollowCamera path_cam;
                path_cam.build(path_keys, model.cameras_extent);
                const double loop_len = path_cam.length();

                OverlayRenderer exp_overlays(ctx, MTLPixelFormatRGBA8Unorm, model, ply, sfm_points);
                if (live_session && rmode == ViewMode::Ellipsoids) {
                    exp_overlays.rebuild_ellipsoids_from_rasterizer(rasterizer);
                }
                exp_overlays.ensure_depth(vw, vh);
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();

                const float d_near = std::max(0.2f, float(0.25 * model.cameras_extent));
                const float d_far = std::max(d_near + 1.0f, float(2.0 * model.cameras_extent));
                const size_t row_bytes = static_cast<size_t>(vw) * 4u;
                std::vector<uint8_t> rgba(row_bytes * static_cast<size_t>(vh));
                igs_metal::CameraParams prev_rcam{};
                float prev_w2c[16] = {};
                for (int fi = 0; fi < nframes; ++fi) {
                    if (loop_len > 0.0) {
                        path_cam.distance = loop_len * (double(fi) / double(nframes));
                        path_cam.paused = false;
                    } else {
                        path_cam.jump_to(0);
                    }
                    const IgsCamera cam = igs::camera_of(path_cam.pose(), vw, vh);
                    const IgsCamera rcam = (fx_temp || fx_scaler) ? igs::camera_of(path_cam.pose(), rw, rh) : cam;
                    const igs_metal::CameraParams mrcam = to_metal_camera(rcam);
                    float jx = 0.0f, jy = 0.0f;
                    if (fx_temp) {
                        float cur_w2c[16], cur_c2w[16];
                        cam_matrices_from_params(mrcam, cur_w2c, cur_c2w);
                        if (fi == 0) { std::memcpy(prev_w2c, cur_w2c, sizeof(prev_w2c)); prev_rcam = mrcam; }
                        halton_jitter_8(uint64_t(fi), jx, jy);
                        rasterizer.render_temporal_to_textures(
                            mrcam, cur_c2w, prev_w2c, prev_rcam, rw, rh, d_near, d_far * 4.0f,
                            jx, jy, model.background, rscale,
                            (__bridge void*)splat_low_tex,
                            (__bridge void*)depth_low_tex,
                            (__bridge void*)motion_low_tex,
                            nullptr);
                        std::memcpy(prev_w2c, cur_w2c, sizeof(prev_w2c));
                        prev_rcam = mrcam;
                    } else {
                        id<MTLTexture> rtex = fx_scaler ? splat_low_tex : splat_tex;
                        if (rmode == ViewMode::Splats) {
                            // Sync render in export so indirect pair-overflow replays before encoding the frame.
                            rasterizer.render_to_texture(
                                mrcam, rw, rh, model.background, rscale,
                                (__bridge void*)rtex, nullptr);
                        } else if (rmode == ViewMode::Depth) {
                            rasterizer.render_depth_to_texture(
                                mrcam, rw, rh, d_near, d_far, rscale,
                                (__bridge void*)rtex, nullptr);
                        }
                    }
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    if (fx_temp) {
                        fx_temp.colorTexture = splat_low_tex;
                        fx_temp.depthTexture = depth_low_tex;
                        fx_temp.motionTexture = motion_low_tex;
                        fx_temp.outputTexture = splat_tex;
                        fx_temp.inputContentWidth = rw;
                        fx_temp.inputContentHeight = rh;
                        fx_temp.jitterOffsetX = -jx;
                        fx_temp.jitterOffsetY = -jy;
                        fx_temp.reset = (fi == 0) ? YES : NO;
                        [fx_temp encodeToCommandBuffer:cb];
                    } else if (fx_scaler && (rmode == ViewMode::Splats || rmode == ViewMode::Depth)) {
                        fx_scaler.colorTexture = splat_low_tex;
                        fx_scaler.outputTexture = splat_tex;
                        fx_scaler.inputContentWidth = rw;
                        fx_scaler.inputContentHeight = rh;
                        [fx_scaler encodeToCommandBuffer:cb];
                    }
                    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    rpd.colorAttachments[0].texture = target_tex;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[0].clearColor = MTLClearColorMake(
                        model.background[0], model.background[1], model.background[2], 1.0);
                    rpd.depthAttachment.texture = exp_overlays.depth_texture();
                    rpd.depthAttachment.loadAction = MTLLoadActionClear;
                    rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
                    rpd.depthAttachment.clearDepth = 1.0;

                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                    exp_overlays.encode_scene(enc, splat_tex, cam, rmode, show_cams, rscale, vw, vh,
                                              nil, false, 0.5f, rev, rgamma);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    [target_tex getBytes:rgba.data()
                             bytesPerRow:row_bytes
                              fromRegion:MTLRegionMake2D(0, 0, vw, vh)
                             mipmapLevel:0];
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "/frame_%04d.png", fi);
                    write_png_rgba8(frames_dir + fname, vw, vh, rgba.data(), row_bytes);
                }
                std::cout << "Exported " << nframes << " frames (" << vw << "x" << vh
                          << ") to " << frames_dir << "\n";
            }

            if (!out_video_file.empty()) {
                const auto vparent = std::filesystem::path(out_video_file).parent_path();
                if (!vparent.empty()) std::filesystem::create_directories(vparent);
                const std::string ffmpeg = std::filesystem::is_regular_file("/opt/homebrew/bin/ffmpeg")
                    ? "/opt/homebrew/bin/ffmpeg" : "ffmpeg";
                const std::vector<std::string> ff_args = {
                    "-y", "-loglevel", "error",
                    "-framerate", std::to_string(fps),
                    "-i", (std::filesystem::path(frames_dir) / "frame_%04d.png").string(),
                    "-frames:v", std::to_string(nframes),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    out_video_file,
                };
                run_process_no_shell(ffmpeg, ff_args);
                const double mb = double(std::filesystem::file_size(out_video_file)) / (1024.0 * 1024.0);
                std::cout << "Exported video to " << out_video_file << " (" << mb << " MB)\n";
            }
        };

        // Offscreen camera-path frame sequence / MP4 video export.
        if (!export_frames_dir.empty() || !export_video_path.empty()) {
            if (live_session) {
                while (live_session->step(steps_per_frame)) {}
                if (rasterizer.sh_degree() > 0u) rasterizer.switch_to_quantized_sh_rest();
            }
            const auto& path_keys = !user_keyframes.empty() ? user_keyframes : model.train_cameras;
            render_path_video(path_keys, export_frames_dir, export_video_path,
                              initial_mode, initial_cameras, initial_scale, exposure_ev, gamma,
                              num_frames, video_fps, win_w, win_h);
            (void)first_cam;
            return 0;
        }

        // Headless PNG export path (renders offscreen with zero windowing dependency).
        if (!headless_png.empty()) {
            if (live_session) {
                while (live_session->step(steps_per_frame)) {}
                std::cout << "Live training complete: iter=" << live_session->iteration()
                          << " gaussians=" << live_session->gaussian_count()
                          << " loss=" << live_session->last_loss()
                          << " train_s=" << live_session->train_elapsed_s() << "\n";
                if (!model_path.empty()) {
                    live_session->save_checkpoint(model_path);
                    std::cout << "Saved checkpoint to " << model_path << "\n";
                }
                if (rasterizer.sh_degree() > 0u) {
                    rasterizer.switch_to_quantized_sh_rest();
                    std::cout << "Switched live render to quantized sh_rest (sh_mode=quantized, "
                              << rasterizer.sh_rest_q_bytes() << " bytes)\n";
                }
            }
            @autoreleasepool {
                id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
                const bool use_fx = (upscale < 0.99f) &&
                                    (initial_mode == ViewMode::Splats || initial_mode == ViewMode::Depth) &&
                                    [MTLFXSpatialScalerDescriptor supportsDevice:dev];
                const int rw = use_fx ? std::max(64, int(std::lround(win_w * upscale))) : win_w;
                const int rh = use_fx ? std::max(64, int(std::lround(win_h * upscale))) : win_h;
                id<MTLFXSpatialScaler> fx_scaler = nil;
                if (use_fx) {
                    MTLFXSpatialScalerDescriptor* fxd = [[MTLFXSpatialScalerDescriptor alloc] init];
                    fxd.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
                    fxd.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
                    fxd.inputWidth = rw;
                    fxd.inputHeight = rh;
                    fxd.outputWidth = win_w;
                    fxd.outputHeight = win_h;
                    fxd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
                    fx_scaler = [fxd newSpatialScalerWithDevice:dev];
                }

                MTLTextureDescriptor* td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:win_w height:win_h mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> target_tex = [dev newTextureWithDescriptor:td];
                id<MTLTexture> splat_tex = nil;
                id<MTLTexture> splat_low_tex = nil;
                if (initial_mode == ViewMode::Splats || initial_mode == ViewMode::Depth) {
                    MTLTextureDescriptor* sd = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                     width:win_w height:win_h mipmapped:NO];
                    sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget |
                               (fx_scaler ? fx_scaler.outputTextureUsage : 0);
                    sd.storageMode = MTLStorageModePrivate;
                    splat_tex = [dev newTextureWithDescriptor:sd];
                    if (fx_scaler) {
                        MTLTextureDescriptor* ld = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                         width:rw height:rh mipmapped:NO];
                        ld.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_scaler.colorTextureUsage;
                        ld.storageMode = MTLStorageModePrivate;
                        splat_low_tex = [dev newTextureWithDescriptor:ld];
                    }
                }

                igs::FreeCamera cam_ctrl;
                cam_ctrl.reset(model.train_cameras.front(), model.cameras_extent);
                IgsCamera cam = igs::camera_of(cam_ctrl.pose, win_w, win_h);
                IgsCamera rcam = fx_scaler ? igs::camera_of(cam_ctrl.pose, rw, rh) : cam;

                OverlayRenderer overlays(ctx, MTLPixelFormatRGBA8Unorm, model, ply, sfm_points);
                if (live_session && initial_mode == ViewMode::Ellipsoids) {
                    overlays.rebuild_ellipsoids_from_rasterizer(rasterizer);
                }
                overlays.ensure_depth(win_w, win_h);

                id<MTLTexture> gt_tex = nil;
                const bool do_split = initial_split_gt && !camera_gt_views.empty() && initial_mode == ViewMode::Splats;
                if (do_split) {
                    apply_gt_view_fov(cam, *camera_gt_views[0]);
                    if (fx_scaler) apply_gt_view_fov(rcam, *camera_gt_views[0]);
                    gt_tex = upload_gt_texture(dev, ctx, live_session ? &live_session->image_cache() : nullptr,
                                               *camera_gt_views[0]);
                }

                igs_metal::RenderTimings t{};
                id<MTLTexture> rtex = fx_scaler ? splat_low_tex : splat_tex;
                if (initial_mode == ViewMode::Splats) {
                    t = rasterizer.render_to_texture(
                        to_metal_camera(rcam), rw, rh, model.background, initial_scale,
                        (__bridge void*)rtex, nullptr);
                } else if (initial_mode == ViewMode::Depth) {
                    const float d_near = std::max(0.2f, float(0.25 * model.cameras_extent));
                    const float d_far = std::max(d_near + 1.0f, float(2.0 * model.cameras_extent));
                    t = rasterizer.render_depth_to_texture(
                        to_metal_camera(rcam), rw, rh, d_near, d_far, initial_scale,
                        (__bridge void*)rtex, nullptr);
                }

                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (fx_scaler) {
                    fx_scaler.colorTexture = splat_low_tex;
                    fx_scaler.outputTexture = splat_tex;
                    fx_scaler.inputContentWidth = rw;
                    fx_scaler.inputContentHeight = rh;
                    [fx_scaler encodeToCommandBuffer:cb];
                }
                MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = target_tex;
                rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                rpd.colorAttachments[0].clearColor = MTLClearColorMake(
                    model.background[0], model.background[1], model.background[2], 1.0);
                rpd.depthAttachment.texture = overlays.depth_texture();
                rpd.depthAttachment.loadAction = MTLLoadActionClear;
                rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
                rpd.depthAttachment.clearDepth = 1.0;

                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                overlays.encode_scene(enc, splat_tex, cam, initial_mode, initial_cameras, initial_scale, win_w, win_h,
                                      gt_tex, do_split, initial_split_x, exposure_ev, gamma);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    throw std::runtime_error("Headless render failed");
                }

                const size_t row_bytes = static_cast<size_t>(win_w) * 4u;
                std::vector<uint8_t> rgba(row_bytes * static_cast<size_t>(win_h));
                [target_tex getBytes:rgba.data()
                         bytesPerRow:row_bytes
                          fromRegion:MTLRegionMake2D(0, 0, win_w, win_h)
                         mipmapLevel:0];
                write_png_rgba8(headless_png, win_w, win_h, rgba.data(), row_bytes);
                std::cout << "Saved " << win_w << "x" << win_h << " render to " << headless_png
                          << " (pairs=" << t.total_pairs << ", total_ms=" << t.total_ms << ")\n";
            }
            (void)first_cam;
            return 0;
        }

        // Interactive GLFW + CAMetalLayer + ImGui Metal window.
        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        GLFWwindow* window = glfwCreateWindow(win_w, win_h, "InstantGS (Apple Silicon Metal)", nullptr, nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("glfwCreateWindow failed");
        }

        InputState input;
        glfwSetWindowUserPointer(window, &input);
        glfwSetCursorPosCallback(window, [](GLFWwindow* w, double x, double y) {
            auto& st = *static_cast<InputState*>(glfwGetWindowUserPointer(w));
            st.x = x; st.y = y;
        });
        glfwSetScrollCallback(window, [](GLFWwindow* w, double, double dy) {
            static_cast<InputState*>(glfwGetWindowUserPointer(w))->wheel += dy;
        });
        glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int, int action, int mods) {
            auto& st = *static_cast<InputState*>(glfwGetWindowUserPointer(w));
            if (action == GLFW_PRESS) {
                if ((mods & GLFW_MOD_SUPER) && key == GLFW_KEY_Z) {
                    if (mods & GLFW_MOD_SHIFT) st.cmd_redo = true;
                    else st.cmd_undo = true;
                    return;
                }
                const int chord = GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER;
                if (!(mods & chord)) {
                    st.keys.push_back(key);
                }
            }
        });
        glfwSetDropCallback(window, [](GLFWwindow* w, int count, const char** paths) {
            auto& st = *static_cast<InputState*>(glfwGetWindowUserPointer(w));
            for (int i = 0; i < count; ++i) {
                if (paths[i]) st.dropped_paths.emplace_back(paths[i]);
            }
        });

        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();
        id<MTL4CommandQueue> queue4 = (__bridge id<MTL4CommandQueue>)ctx.mtl_queue4();
        id<MTLSharedEvent> present_done_ev = [dev newSharedEvent];
        present_done_ev.signaledValue = 0;
        uint64_t present_done_seq = 0;
        uint64_t present_done_val[2] = {0, 0};
        uint64_t frame_idx = 0;
        NSWindow* nswin = glfwGetCocoaWindow(window);
        CAMetalLayer* layer = [CAMetalLayer layer];
        layer.device = dev;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.displaySyncEnabled = YES;
        nswin.contentView.layer = layer;
        nswin.contentView.wantsLayer = YES;

        // ImGui setup.
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        OverlayFonts fonts{};
        auto font_dir = executable_dir() / "fonts";
        if (!std::filesystem::is_regular_file(font_dir / "Inter-Regular.ttf")) {
            const auto res_fonts = executable_dir() / ".." / "Resources" / "fonts";
            if (std::filesystem::is_regular_file(res_fonts / "Inter-Regular.ttf")) {
                font_dir = res_fonts;
            }
        }
        if (std::filesystem::is_regular_file(font_dir / "Inter-Regular.ttf"))
            fonts.regular = ImGui::GetIO().Fonts->AddFontFromFileTTF((font_dir / "Inter-Regular.ttf").c_str(), 13.0f);
        if (std::filesystem::is_regular_file(font_dir / "Inter-SemiBold.ttf"))
            fonts.semibold = ImGui::GetIO().Fonts->AddFontFromFileTTF((font_dir / "Inter-SemiBold.ttf").c_str(), 24.0f);
        ImGui_ImplGlfw_InitForOther(window, true);
        ImGui_ImplMetal_Init(dev);

        OverlayRenderer overlays(ctx, MTLPixelFormatBGRA8Unorm, model, ply, sfm_points);
        igs::FreeCamera free_cam;
        free_cam.reset(model.train_cameras.front(), model.cameras_extent);
        free_cam.level_up(model.train_cameras);
        igs::FollowCamera follow_cam;
        if (model.train_cameras.size() >= 2) {
            follow_cam.build(model.train_cameras, model.cameras_extent);
        }

        panel.mode = initial_mode;
        panel.welcome_mode = welcome_mode;
        panel.show_cameras = initial_cameras;
        panel.points_available = !sfm_points.empty();
        panel.scale = initial_scale;
        panel.camera_count = model.train_cameras.size();
        panel.gaussians = live_session ? live_session->gaussian_count() : ply.count;
        if (live_session) {
            panel.live_training = true;
            panel.train_max_iters = live_session->max_iterations();
            panel.steps_per_frame = steps_per_frame;
        }
        panel.split_available = !camera_gt_views.empty();
        panel.split_gt = initial_split_gt && panel.split_available;
        panel.split_x = initial_split_x;
        panel.min_opacity = min_opacity;
        panel.max_scale = max_scale;
        panel.filter_2d_var = tcfg.filter_2d_var;
        panel.upscale = upscale;
        panel.upscale_mode = upscale_mode;
        panel.exposure_ev = exposure_ev;
        panel.gamma = gamma;
        panel.keyframe_count = user_keyframes.size();
        if (panel.split_gt) {
            panel.camera = CameraMode::Follow;
            follow_cam.jump_to(0);
            follow_cam.paused = true;
        }
        uint32_t last_ell_iter = 0xFFFFFFFFu;
        bool edit_ellipsoids_dirty = false;

        id<MTLTexture> splat_tex[2] = {nil, nil};
        id<MTLTexture> splat_low_tex[2] = {nil, nil};
        id<MTLTexture> depth_low_tex[2] = {nil, nil};
        id<MTLTexture> motion_low_tex[2] = {nil, nil};
        id<MTLFXSpatialScaler> fx_scaler = nil;
        id<MTLFXTemporalScaler> fx_temp = nil;
        float fx_last_scale = 1.0f;
        UpscaleMode fx_last_mode = UpscaleMode::Spatial;
        int fx_last_rw = 0, fx_last_rh = 0;
        bool fx_temp_reset = true;
        ViewMode prev_view_mode = panel.mode;
        uint32_t prev_train_iter_fx = 0xFFFFFFFFu;
        igs_metal::CameraParams prev_rcam{};
        float prev_w2c[16] = {};
        id<MTLTexture> gt_tex = nil;
        size_t gt_tex_cam = SIZE_MAX;
        bool dragging_split = false;
        bool brushing = false;
        bool brush_pushed_undo = false;
        bool looking = false;
        double last_mx = 0, last_my = 0;
        auto prev_time = std::chrono::steady_clock::now();
        double smooth_fps = 0.0;

        while (!glfwWindowShouldClose(window)) {
            @autoreleasepool {
                glfwPollEvents();
                if (!g_apple_event_open_paths.empty()) {
                    for (auto& ap : g_apple_event_open_paths) input.dropped_paths.push_back(std::move(ap));
                    g_apple_event_open_paths.clear();
                }
                const auto now = std::chrono::steady_clock::now();
                const double dt = std::max(1e-5, std::chrono::duration<double>(now - prev_time).count());
                prev_time = now;

                int w = 0, h = 0, fbw = 0, fbh = 0;
                glfwGetWindowSize(window, &w, &h);
                glfwGetFramebufferSize(window, &fbw, &fbh);
                if (w <= 0 || h <= 0 || fbw <= 0 || fbh <= 0) continue;

                layer.drawableSize = CGSizeMake(fbw, fbh);
                const bool want_fx = (panel.upscale < 0.99f);
                const bool want_temp = want_fx && (panel.upscale_mode == UpscaleMode::Temporal) &&
                                       [MTLFXTemporalScalerDescriptor supportsDevice:dev];
                const bool want_spat = want_fx && !want_temp &&
                                       [MTLFXSpatialScalerDescriptor supportsDevice:dev];
                const int rw = (want_temp || want_spat) ? std::max(64, int(std::lround(fbw * panel.upscale))) : fbw;
                const int rh = (want_temp || want_spat) ? std::max(64, int(std::lround(fbh * panel.upscale))) : fbh;
                const bool fx_changed = (!splat_tex[0] || (int)splat_tex[0].width != fbw || (int)splat_tex[0].height != fbh ||
                                         std::fabs(fx_last_scale - panel.upscale) > 1e-3f ||
                                         fx_last_mode != panel.upscale_mode ||
                                         fx_last_rw != rw || fx_last_rh != rh);
                if (fx_changed) {
                    rasterizer.flush_pending_texture();
                    if (present_done_seq > 0) {
                        [present_done_ev waitUntilSignaledValue:present_done_seq timeoutMS:5000];
                    }
                    fx_scaler = nil;
                    fx_temp = nil;
                    for (int s = 0; s < 2; ++s) {
                        splat_low_tex[s] = nil;
                        depth_low_tex[s] = nil;
                        motion_low_tex[s] = nil;
                    }
                    if (want_temp) {
                        MTLFXTemporalScalerDescriptor* txd = [[MTLFXTemporalScalerDescriptor alloc] init];
                        txd.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
                        txd.depthTextureFormat = MTLPixelFormatR32Float;
                        txd.motionTextureFormat = MTLPixelFormatRG16Float;
                        txd.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
                        txd.inputWidth = rw; txd.inputHeight = rh;
                        txd.outputWidth = fbw; txd.outputHeight = fbh;
                        txd.autoExposureEnabled = NO;
                        txd.requiresSynchronousInitialization = YES;
                        fx_temp = [txd newTemporalScalerWithDevice:dev];
                        if (fx_temp) {
                            fx_temp.depthReversed = NO;
                            fx_temp.motionVectorScaleX = 1.0f;
                            fx_temp.motionVectorScaleY = 1.0f;
                        }
                    } else if (want_spat) {
                        MTLFXSpatialScalerDescriptor* fxd = [[MTLFXSpatialScalerDescriptor alloc] init];
                        fxd.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
                        fxd.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
                        fxd.inputWidth = rw;
                        fxd.inputHeight = rh;
                        fxd.outputWidth = fbw;
                        fxd.outputHeight = fbh;
                        fxd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
                        fx_scaler = [fxd newSpatialScalerWithDevice:dev];
                    }
                    MTLTextureDescriptor* td = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                     width:fbw height:fbh mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget |
                               (fx_temp ? fx_temp.outputTextureUsage : (fx_scaler ? fx_scaler.outputTextureUsage : 0));
                    td.storageMode = MTLStorageModePrivate;
                    for (int s = 0; s < 2; ++s) {
                        splat_tex[s] = [dev newTextureWithDescriptor:td];
                    }
                    if (fx_temp || fx_scaler) {
                        MTLTextureDescriptor* ld = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                         width:rw height:rh mipmapped:NO];
                        ld.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                                   (fx_temp ? fx_temp.colorTextureUsage : fx_scaler.colorTextureUsage);
                        ld.storageMode = MTLStorageModePrivate;
                        for (int s = 0; s < 2; ++s) splat_low_tex[s] = [dev newTextureWithDescriptor:ld];
                    }
                    if (fx_temp) {
                        MTLTextureDescriptor* dd = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                         width:rw height:rh mipmapped:NO];
                        dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_temp.depthTextureUsage;
                        dd.storageMode = MTLStorageModePrivate;
                        MTLTextureDescriptor* md = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                         width:rw height:rh mipmapped:NO];
                        md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_temp.motionTextureUsage;
                        md.storageMode = MTLStorageModePrivate;
                        for (int s = 0; s < 2; ++s) {
                            depth_low_tex[s] = [dev newTextureWithDescriptor:dd];
                            motion_low_tex[s] = [dev newTextureWithDescriptor:md];
                        }
                    }
                    fx_last_scale = panel.upscale;
                    fx_last_mode = panel.upscale_mode;
                    fx_last_rw = rw;
                    fx_last_rh = rh;
                    fx_temp_reset = true;
                }
                overlays.ensure_depth(fbw, fbh);

                auto export_viewer_mesh = [&](const char* ext) {
                    if (rasterizer.gaussian_count() == 0u || model.train_cameras.empty()) {
                        panel.save_status = "No scene/cameras for mesh";
                        return;
                    }
                    try {
                        if (live_session) live_session->trainer().flush_async();
                        rasterizer.flush_pending_texture();
                        std::vector<igs_metal::CameraParams> mcams;
                        std::vector<uint32_t> mw, mh;
                        mcams.reserve(model.train_cameras.size());
                        mw.reserve(model.train_cameras.size());
                        mh.reserve(model.train_cameras.size());
                        for (const auto& e : model.train_cameras) {
                            igs::CameraEntry e_tx = e;
                            if (!live_session && edit.has_base) {
                                const auto& R = edit.cur.rot;
                                const auto& t = edit.cur.trans;
                                const double s = double(edit.cur.scale);
                                const double px = e.position[0] * s;
                                const double py = e.position[1] * s;
                                const double pz = e.position[2] * s;
                                e_tx.position[0] = R[0] * px + R[1] * py + R[2] * pz + t[0];
                                e_tx.position[1] = R[3] * px + R[4] * py + R[5] * pz + t[1];
                                e_tx.position[2] = R[6] * px + R[7] * py + R[8] * pz + t[2];
                                for (int r = 0; r < 3; ++r) {
                                    for (int c = 0; c < 3; ++c) {
                                        e_tx.rotation[r * 3 + c] =
                                            R[r * 3 + 0] * e.rotation[0 * 3 + c] +
                                            R[r * 3 + 1] * e.rotation[1 * 3 + c] +
                                            R[r * 3 + 2] * e.rotation[2 * 3 + c];
                                    }
                                }
                            }
                            const int ew = std::max(1, e_tx.width);
                            const int eh = std::max(1, e_tx.height);
                            const int max_side = std::max(ew, eh);
                            const float sc = (max_side > 640) ? (640.0f / float(max_side)) : 1.0f;
                            const uint32_t rw_m = std::max(16u, static_cast<uint32_t>(std::lround(float(ew) * sc)));
                            const uint32_t rh_m = std::max(16u, static_cast<uint32_t>(std::lround(float(eh) * sc)));
                            int iw_m = static_cast<int>(rw_m);
                            int ih_m = static_cast<int>(rh_m);
                            const IgsCamera ic = igs::camera_from_entry(e_tx, iw_m, ih_m);
                            mcams.push_back(to_metal_camera(ic));
                            mw.push_back(rw_m);
                            mh.push_back(rh_m);
                        }
                        struct CompactRestoreGuard {
                            igs_metal::MetalRasterizer& r;
                            bool restore = false;
                            ~CompactRestoreGuard() {
                                if (restore && !r.is_compact_fp16()) r.enable_compact_fp16();
                            }
                        } guard{rasterizer, rasterizer.is_compact_fp16()};
                        if (guard.restore) rasterizer.disable_compact_fp16();

                        igs_metal::TSDFExtractConfig mcfg{};
                        mcfg.resolution = 192;
                        mcfg.max_views = 48;
                        mcfg.target_faces = 40000;
                        mcfg.bake_texture = true;
                        mcfg.atlas_res = 2048;
                        mcfg.photo_project = true;
                        mcfg.bg = model.background;
                        std::vector<igs_metal::ViewImageCache::Handle> pv_handles;
                        std::vector<igs_metal::PhotoBakeView> pviews;
                        if (live_session && !live_session->scene().train_views.empty()) {
                            const auto& tviews = live_session->scene().train_views;
                            const uint32_t nv = static_cast<uint32_t>(tviews.size());
                            const uint32_t ns = std::min(nv, std::max(1u, mcfg.photo_views));
                            pv_handles.reserve(ns);
                            pviews.reserve(ns);
                            for (uint32_t s = 0; s < ns; ++s) {
                                const uint32_t vi = (ns == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (nv - 1u)) / (ns - 1u));
                                const auto& tv = tviews[vi];
                                auto h = live_session->image_cache().acquire_full_res(ctx, tv);
                                if (!h.img || !h.img->valid()) continue;
                                igs_metal::PhotoBakeView pv{};
                                pv.cam = tv.camera;
                                pv.width = tv.width;
                                pv.height = tv.height;
                                pv.rgb_chw_u8 = h.img->data_as<uint8_t>();
                                pv.mask_u8 = (h.mask && h.mask->valid()) ? h.mask->data_as<uint8_t>() : nullptr;
                                pv_handles.push_back(std::move(h));
                                pviews.push_back(pv);
                            }
                        }
                        const auto mesh = igs_metal::extract_tsdf_mesh(
                            ctx, rasterizer, mcams, mw, mh, mcfg,
                            pviews.empty() ? nullptr : &pviews);
                        pv_handles.clear();
                        if (mesh.faces.empty()) {
                            panel.save_status = "Mesh extraction empty";
                            return;
                        }
                        std::string out_p;
                        if (live_session) {
                            std::filesystem::create_directories(model.model_path);
                            out_p = model.model_path + "/export_iter_" +
                                    std::to_string(live_session->iteration()) + ext;
                        } else if (edit.has_base) {
                            out_p = edit.edited_export_path(ext);
                        } else {
                            std::filesystem::path mp(model.model_path);
                            out_p = std::filesystem::is_directory(mp)
                                ? (mp / (std::string("scene_mesh") + ext)).string()
                                : (mp.parent_path() / (mp.stem().string() + "_mesh" + ext)).string();
                        }
                        const auto parent = std::filesystem::path(out_p).parent_path();
                        if (!parent.empty()) std::filesystem::create_directories(parent);
                        if (std::strcmp(ext, ".usdz") == 0) igs_metal::export_mesh_usdz(out_p, mesh);
                        else igs_metal::export_mesh_glb(out_p, mesh);
                        const double mb = double(std::filesystem::file_size(out_p)) / (1024.0 * 1024.0);
                        char msg[128];
                        std::snprintf(msg, sizeof(msg), "Saved %s (%.1fMB, %zuk tris)",
                                      std::filesystem::path(out_p).filename().c_str(), mb, mesh.faces.size() / 1000u);
                        panel.save_status = msg;
                    } catch (const std::exception& e) {
                        panel.save_status = std::string("Mesh err: ") + e.what();
                    }
                };

                // Keyboard actions.
                auto apply_action = [&](UiAction a) {
                    if (panel.welcome_mode && a != UiAction::OpenFileDialog) return;
                    const bool fol = panel.camera == CameraMode::Follow;
                    switch (a) {
                        case UiAction::ToggleCamera:
                            if (fol) free_cam.set_pose(follow_cam.pose());
                            panel.camera = fol ? CameraMode::Free : CameraMode::Follow;
                            break;
                        case UiAction::TogglePause:
                            if (fol) follow_cam.paused = !follow_cam.paused;
                            break;
                        case UiAction::Previous:
                        case UiAction::Next:
                            if (!fol) panel.camera = CameraMode::Follow;
                            follow_cam.step(a == UiAction::Next ? 1 : -1);
                            break;
                        case UiAction::Snap:
                            follow_cam.snap_nearest(fol ? follow_cam.pose() : free_cam.pose);
                            panel.camera = CameraMode::Follow;
                            break;
                        case UiAction::Jump:
                            follow_cam.jump_to(panel.camera_index);
                            break;
                        case UiAction::ToggleTrainPause:
                            if (live_session && !live_session->is_finished()) {
                                panel.train_paused = !panel.train_paused;
                                if (panel.train_paused && rasterizer.sh_degree() > 0u) {
                                    rasterizer.switch_to_quantized_sh_rest();
                                }
                            }
                            break;
                        case UiAction::TrainSingleStep:
                            if (live_session && !live_session->is_finished()) {
                                rasterizer.switch_to_float_sh_rest();
                                live_session->step(1);
                                panel.train_paused = true;
                            }
                            break;
                        case UiAction::CycleStepsPerFrame:
                            panel.steps_per_frame = (panel.steps_per_frame == 1u) ? 2u :
                                                    (panel.steps_per_frame == 2u) ? 4u :
                                                    (panel.steps_per_frame == 4u) ? 8u : 1u;
                            break;
                        case UiAction::SaveCheckpoint:
                            if (live_session) {
                                const bool was_q = !rasterizer.sh_rest_is_float();
                                rasterizer.switch_to_float_sh_rest();
                                live_session->save_checkpoint(model.model_path);
                                if (was_q) rasterizer.switch_to_quantized_sh_rest();
                                panel.save_status = "Saved PLY iter " + std::to_string(live_session->iteration());
                            }
                            break;
                        case UiAction::SaveSpz:
                            if (live_session) {
                                const bool was_q = !rasterizer.sh_rest_is_float();
                                rasterizer.switch_to_float_sh_rest();
                                const std::string p_out = model.model_path + "/export_iter_" +
                                    std::to_string(live_session->iteration()) + ".spz";
                                live_session->export_spz(p_out);
                                if (was_q) rasterizer.switch_to_quantized_sh_rest();
                                const double mb = double(std::filesystem::file_size(p_out)) / (1024.0 * 1024.0);
                                char msg[64];
                                std::snprintf(msg, sizeof(msg), "Saved .spz (%.1f MB)", mb);
                                panel.save_status = msg;
                            }
                            break;
                        case UiAction::SaveSog:
                            if (live_session) {
                                const bool was_q = !rasterizer.sh_rest_is_float();
                                rasterizer.switch_to_float_sh_rest();
                                const std::string p_out = model.model_path + "/export_iter_" +
                                    std::to_string(live_session->iteration()) + ".sog";
                                live_session->export_sog(p_out);
                                if (was_q) rasterizer.switch_to_quantized_sh_rest();
                                const double mb = double(std::filesystem::file_size(p_out)) / (1024.0 * 1024.0);
                                char msg[64];
                                std::snprintf(msg, sizeof(msg), "Saved .sog (%.1f MB)", mb);
                                panel.save_status = msg;
                            }
                            break;
                        case UiAction::SaveSplat:
                            if (live_session) {
                                const bool was_q = !rasterizer.sh_rest_is_float();
                                rasterizer.switch_to_float_sh_rest();
                                const std::string p_out = model.model_path + "/export_iter_" +
                                    std::to_string(live_session->iteration()) + ".splat";
                                live_session->export_splat(p_out);
                                if (was_q) rasterizer.switch_to_quantized_sh_rest();
                                const double mb = double(std::filesystem::file_size(p_out)) / (1024.0 * 1024.0);
                                char msg[64];
                                std::snprintf(msg, sizeof(msg), "Saved .splat (%.1f MB)", mb);
                                panel.save_status = msg;
                            }
                            break;
                        case UiAction::ToggleSplitGT:
                            if (panel.split_available) {
                                panel.split_gt = !panel.split_gt;
                                if (panel.split_gt) {
                                    if (panel.playing_keyframes) {
                                        follow_cam.build(model.train_cameras, model.cameras_extent);
                                        panel.camera_count = model.train_cameras.size();
                                        panel.playing_keyframes = false;
                                    }
                                    follow_cam.snap_nearest(fol ? follow_cam.pose() : free_cam.pose);
                                    follow_cam.paused = true;
                                    panel.camera = CameraMode::Follow;
                                    panel.camera_index = follow_cam.key_before();
                                }
                            }
                            break;
                        case UiAction::ToggleShMode:
                            if (rasterizer.sh_degree() > 0u && rasterizer.sh_rest_has_float()) {
                                if (rasterizer.sh_rest_is_float()) rasterizer.switch_to_quantized_sh_rest();
                                else rasterizer.switch_to_float_sh_rest();
                            }
                            break;
                        case UiAction::ToggleFp16Layout:
                            if (!panel.live_training && !panel.welcome_mode && rasterizer.gaussian_count() > 0u) {
                                use_fp16 = !use_fp16;
                                if (use_fp16) rasterizer.enable_compact_fp16();
                                else rasterizer.disable_compact_fp16();
                                panel.compact_fp16 = rasterizer.is_compact_fp16();
                                fx_temp_reset = true;
                                panel.save_status = panel.compact_fp16 ? "Layout: FP16 compact" : "Layout: FP32 full";
                            }
                            break;
                        case UiAction::HandOffLiveToEdit:
                            if (live_session) {
                                live_session->trainer().flush_async();
                                rasterizer.flush_pending_texture();
                                rasterizer.switch_to_float_sh_rest();
                                const uint32_t P = rasterizer.gaussian_count();
                                const uint32_t deg = rasterizer.sh_degree();
                                const float cbm = rasterizer.compact_box_mult();
                                const bool is_2d = rasterizer.is_2dgs();
                                const bool has_f3d = rasterizer.has_filter_3d();
                                const float* m_src = rasterizer.means3D_buf().data_as<float>();
                                const float* sc_src = rasterizer.scales_raw_buf().data_as<float>();
                                const float* r_src = rasterizer.rotations_buf().data_as<float>();
                                const float* op_src = rasterizer.opacities_buf().data_as<float>();
                                const float* dc_src = rasterizer.sh_dc_buf().data_as<float>();
                                const float* f3d = has_f3d ? rasterizer.filter_3d_var_buf().data_as<float>() : nullptr;

                                ply = igs::PlyGaussians{};
                                ply.count = static_cast<int64_t>(P);
                                ply.xyz.assign(m_src, m_src + size_t(P) * 3u);
                                ply.rotation.assign(r_src, r_src + size_t(P) * 4u);
                                ply.f_dc.assign(dc_src, dc_src + size_t(P) * 3u);
                                ply.scale.resize(size_t(P) * 3u);
                                ply.opacity.resize(size_t(P));
                                for (uint32_t i = 0; i < P; ++i) {
                                    const float s3d_sq = has_f3d ? std::max(f3d[i], 0.0f) : 0.0f;
                                    float c3d = 1.0f;
                                    const uint32_t n_axes = is_2d ? 2u : 3u;
                                    for (uint32_t k = 0; k < n_axes; ++k) {
                                        const float sr = std::exp(sc_src[3u * i + k]);
                                        if (has_f3d && s3d_sq > 0.0f) {
                                            const float se = std::sqrt(sr * sr + s3d_sq);
                                            ply.scale[3u * i + k] = std::log(std::max(se, 1.0e-12f));
                                            c3d *= (sr / se);
                                        } else {
                                            ply.scale[3u * i + k] = sc_src[3u * i + k];
                                        }
                                    }
                                    if (is_2d) {
                                        ply.scale[3u * i + 2u] = std::min(
                                            -12.0f, std::min(ply.scale[3u * i + 0u], ply.scale[3u * i + 1u]) - 6.0f);
                                    }
                                    if (has_f3d) {
                                        const float sig = 1.0f / (1.0f + std::exp(-op_src[i]));
                                        const float sig_b = std::clamp(sig * c3d, 1.0e-6f, 1.0f - 1.0e-6f);
                                        ply.opacity[i] = std::log(sig_b / (1.0f - sig_b));
                                    } else {
                                        ply.opacity[i] = op_src[i];
                                    }
                                }
                                std::vector<float> init_rest;
                                if (deg > 0u && rasterizer.sh_rest_is_float() && rasterizer.sh_rest_f_buf().valid()) {
                                    const float* rf = rasterizer.sh_rest_f_buf().data_as<float>();
                                    init_rest.assign(rf, rf + size_t(P) * IGS_SH_REST_VALUES);
                                }
                                const std::string mtag = is_2d ? "2dgs" : (rasterizer.filter_2d_var() > 0.0f ? "antialiased" : "");
                                const std::string src_p = model.model_path;
                                live_session.reset();
                                camera_gt_views.clear();
                                gt_tex = nil;
                                gt_tex_cam = SIZE_MAX;

                                edit.init_from_staged(ply, init_rest, {}, deg, cbm, is_2d, mtag, src_p, panel);
                                edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                panel.live_training = false;
                                panel.split_available = false;
                                panel.split_gt = false;
                                panel.edit_open = true;
                                panel.edit_available = true;
                                overlays.invalidate_buffers();
                                edit_ellipsoids_dirty = true;
                                fx_temp_reset = true;
                                panel.save_status = "Handed off to Edit";
                            }
                            break;
                        case UiAction::ExportMeshUsdz:
                            export_viewer_mesh(".usdz");
                            break;
                        case UiAction::ExportMeshGlb:
                            export_viewer_mesh(".glb");
                            break;
                        case UiAction::AddKeyframe: {
                            const igs::Pose kp = fol ? follow_cam.pose() : free_cam.pose;
                            igs::CameraEntry e{};
                            e.id = static_cast<int>(user_keyframes.size());
                            e.width = fbw;
                            e.height = fbh;
                            e.position = kp.position;
                            e.rotation = kp.rotation;
                            e.fy = double(fbh) / (2.0 * kp.tan_fovy);
                            e.fx = (kp.tan_fovx > 0.0) ? (double(fbw) / (2.0 * kp.tan_fovx)) : e.fy;
                            user_keyframes.push_back(e);
                            panel.keyframe_count = user_keyframes.size();
                            panel.save_status = "Added key #" + std::to_string(user_keyframes.size());
                            break;
                        }
                        case UiAction::ClearKeyframes:
                            user_keyframes.clear();
                            panel.keyframe_count = 0;
                            panel.playing_keyframes = false;
                            follow_cam.build(model.train_cameras, model.cameras_extent);
                            panel.camera_count = model.train_cameras.size();
                            panel.save_status = "Cleared keyframes";
                            break;
                        case UiAction::PlayKeyframes:
                            if (user_keyframes.size() >= 2) {
                                if (!panel.playing_keyframes) {
                                    try {
                                        igs::FollowCamera kf_cam;
                                        kf_cam.build(user_keyframes, model.cameras_extent);
                                        kf_cam.distance = 0.0;
                                        kf_cam.paused = false;
                                        follow_cam = std::move(kf_cam);
                                        panel.playing_keyframes = true;
                                        panel.split_gt = false;
                                        panel.camera = CameraMode::Follow;
                                        panel.camera_count = user_keyframes.size();
                                    } catch (const std::exception& e) {
                                        panel.playing_keyframes = false;
                                        panel.save_status = std::string("Path err: ") + e.what();
                                    }
                                } else {
                                    follow_cam.build(model.train_cameras, model.cameras_extent);
                                    panel.camera_count = model.train_cameras.size();
                                    panel.playing_keyframes = false;
                                }
                            }
                            break;
                        case UiAction::SaveKeyframes:
                            if (!user_keyframes.empty()) {
                                try {
                                    const auto base = std::filesystem::is_directory(model.model_path)
                                        ? std::filesystem::path(model.model_path)
                                        : std::filesystem::path(model.model_path).parent_path();
                                    const std::string out_json = (base / "keyframes.json").string();
                                    save_keyframes_json(out_json, user_keyframes);
                                    panel.save_status = "Saved keyframes.json";
                                } catch (const std::exception& e) {
                                    panel.save_status = std::string("Err: ") + e.what();
                                }
                            }
                            break;
                        case UiAction::ExportKeyframeVideo:
                            if (user_keyframes.size() >= 2) {
                                try {
                                    const auto base = std::filesystem::is_directory(model.model_path)
                                        ? std::filesystem::path(model.model_path)
                                        : std::filesystem::path(model.model_path).parent_path();
                                    const std::string out_mp4 = (base / "keyframe_path.mp4").string();
                                    render_path_video(user_keyframes, "", out_mp4,
                                                      panel.mode, panel.show_cameras, panel.scale,
                                                      panel.exposure_ev, panel.gamma,
                                                      num_frames, video_fps, fbw, fbh);
                                    panel.save_status = "Exported keyframe_path.mp4";
                                } catch (const std::exception& e) {
                                    panel.save_status = std::string("Err: ") + e.what();
                                }
                            }
                            break;
                        case UiAction::OpenFileDialog: {
                            @autoreleasepool {
                                NSOpenPanel* op = [NSOpenPanel openPanel];
                                op.canChooseFiles = YES;
                                op.canChooseDirectories = YES;
                                op.allowsMultipleSelection = NO;
                                op.message = @"Select a .sog, .spz, .splat, .ply file or InstantGS model folder";
                                if ([op runModal] == NSModalResponseOK && op.URL.path) {
                                    input.dropped_paths.emplace_back([op.URL.path UTF8String]);
                                }
                            }
                            break;
                        }
                        case UiAction::ToggleEditPanel:
                            panel.edit_open = !panel.edit_open;
                            break;
                        case UiAction::EditUndo:
                            if (edit.has_base && !edit.undo_stack.empty()) {
                                edit.redo_stack.push_back(edit.cur);
                                edit.cur = edit.undo_stack.back();
                                edit.undo_stack.pop_back();
                                edit.recompute_bounds(panel);
                                edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                overlays.invalidate_buffers();
                                edit_ellipsoids_dirty = true;
                                fx_temp_reset = true;
                                panel.save_status = "Undo";
                            }
                            break;
                        case UiAction::EditRedo:
                            if (edit.has_base && !edit.redo_stack.empty()) {
                                edit.undo_stack.push_back(edit.cur);
                                edit.cur = edit.redo_stack.back();
                                edit.redo_stack.pop_back();
                                edit.recompute_bounds(panel);
                                edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                overlays.invalidate_buffers();
                                edit_ellipsoids_dirty = true;
                                fx_temp_reset = true;
                                panel.save_status = "Redo";
                            }
                            break;
                        case UiAction::EditResetCrop:
                            if (edit.has_base) {
                                edit.recompute_bounds(panel);
                                panel.save_status = "Reset crop bounds";
                            }
                            break;
                        case UiAction::EditCropInside:
                        case UiAction::EditCropOutside:
                            if (edit.has_base) {
                                const bool crop_inside = (a == UiAction::EditCropInside);
                                const float x0 = panel.edit_box_min[0], y0 = panel.edit_box_min[1], z0 = panel.edit_box_min[2];
                                const float x1 = panel.edit_box_max[0], y1 = panel.edit_box_max[1], z1 = panel.edit_box_max[2];
                                const float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1), cz = 0.5f * (z0 + z1);
                                const float rad = 0.5f * std::max({x1 - x0, y1 - y0, z1 - z0, 0.01f});
                                const float rad2 = rad * rad;
                                bool pushed = false;
                                size_t removed = 0;
                                for (uint32_t i = 0; i < edit.base_count; ++i) {
                                    if (!edit.cur.alive[i]) continue;
                                    const float px = edit.cur_xyz[3u * i + 0u];
                                    const float py = edit.cur_xyz[3u * i + 1u];
                                    const float pz = edit.cur_xyz[3u * i + 2u];
                                    bool inside = false;
                                    if (panel.edit_crop_sphere) {
                                        const float dx = px - cx, dy = py - cy, dz = pz - cz;
                                        inside = (dx*dx + dy*dy + dz*dz) <= rad2;
                                    } else {
                                        inside = (px >= x0 && px <= x1 && py >= y0 && py <= y1 && pz >= z0 && pz <= z1);
                                    }
                                    if (crop_inside ? inside : !inside) {
                                        if (!pushed) {
                                            edit.push_undo();
                                            pushed = true;
                                        }
                                        edit.cur.alive[i] = 0u;
                                        ++removed;
                                    }
                                }
                                if (removed > 0) {
                                    edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                    overlays.invalidate_buffers();
                                    edit_ellipsoids_dirty = true;
                                    fx_temp_reset = true;
                                }
                                panel.save_status = "Cropped " + std::to_string(removed) + " splats";
                            }
                            break;
                        case UiAction::EditAutoLevel:
                            if (edit.has_base) {
                                edit.push_undo();
                                double c[3] = {0, 0, 0};
                                size_t cnt = 0;
                                for (uint32_t i = 0; i < edit.base_count; ++i) {
                                    if (!edit.cur.alive[i]) continue;
                                    c[0] += edit.cur_xyz[3u * i + 0u];
                                    c[1] += edit.cur_xyz[3u * i + 1u];
                                    c[2] += edit.cur_xyz[3u * i + 2u];
                                    ++cnt;
                                }
                                if (cnt >= 3) {
                                    c[0] /= double(cnt); c[1] /= double(cnt); c[2] /= double(cnt);
                                    double Rlvl[9];
                                    compute_auto_level_rotation(edit.cur_xyz, edit.cur.alive, model.train_cameras, Rlvl);
                                    const auto oldR = edit.cur.rot;
                                    for (int r = 0; r < 3; ++r) {
                                        for (int k = 0; k < 3; ++k) {
                                            edit.cur.rot[r * 3 + k] = static_cast<float>(
                                                Rlvl[r * 3 + 0] * oldR[0 * 3 + k] +
                                                Rlvl[r * 3 + 1] * oldR[1 * 3 + k] +
                                                Rlvl[r * 3 + 2] * oldR[2 * 3 + k]);
                                        }
                                    }
                                    const double dx = edit.cur.trans[0] - c[0];
                                    const double dy = edit.cur.trans[1] - c[1];
                                    const double dz = edit.cur.trans[2] - c[2];
                                    edit.cur.trans[0] = static_cast<float>(Rlvl[0]*dx + Rlvl[1]*dy + Rlvl[2]*dz + c[0]);
                                    edit.cur.trans[1] = static_cast<float>(Rlvl[3]*dx + Rlvl[4]*dy + Rlvl[5]*dz + c[1]);
                                    edit.cur.trans[2] = static_cast<float>(Rlvl[6]*dx + Rlvl[7]*dy + Rlvl[8]*dz + c[2]);
                                    edit.recompute_bounds(panel);
                                    edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                    overlays.invalidate_buffers();
                                    edit_ellipsoids_dirty = true;
                                    fx_temp_reset = true;
                                    panel.save_status = "Auto-leveled scene";
                                } else {
                                    edit.undo_stack.pop_back();
                                }
                            }
                            break;
                        case UiAction::EditRecenter:
                            if (edit.has_base) {
                                edit.push_undo();
                                double c[3] = {0, 0, 0};
                                size_t cnt = 0;
                                for (uint32_t i = 0; i < edit.base_count; ++i) {
                                    if (!edit.cur.alive[i]) continue;
                                    c[0] += edit.cur_xyz[3u * i + 0u];
                                    c[1] += edit.cur_xyz[3u * i + 1u];
                                    c[2] += edit.cur_xyz[3u * i + 2u];
                                    ++cnt;
                                }
                                if (cnt > 0) {
                                    edit.cur.trans[0] -= static_cast<float>(c[0] / double(cnt));
                                    edit.cur.trans[1] -= static_cast<float>(c[1] / double(cnt));
                                    edit.cur.trans[2] -= static_cast<float>(c[2] / double(cnt));
                                    edit.recompute_bounds(panel);
                                    edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                    overlays.invalidate_buffers();
                                    edit_ellipsoids_dirty = true;
                                    fx_temp_reset = true;
                                    panel.save_status = "Recentered at origin";
                                } else {
                                    edit.undo_stack.pop_back();
                                }
                            }
                            break;
                        case UiAction::EditScaleHalf:
                        case UiAction::EditScaleDouble:
                            if (edit.has_base) {
                                const float k = (a == UiAction::EditScaleHalf) ? 0.5f : 2.0f;
                                edit.push_undo();
                                double c[3] = {0, 0, 0};
                                size_t cnt = 0;
                                for (uint32_t i = 0; i < edit.base_count; ++i) {
                                    if (!edit.cur.alive[i]) continue;
                                    c[0] += edit.cur_xyz[3u * i + 0u];
                                    c[1] += edit.cur_xyz[3u * i + 1u];
                                    c[2] += edit.cur_xyz[3u * i + 2u];
                                    ++cnt;
                                }
                                const float cx = cnt ? float(c[0] / double(cnt)) : 0.0f;
                                const float cy = cnt ? float(c[1] / double(cnt)) : 0.0f;
                                const float cz = cnt ? float(c[2] / double(cnt)) : 0.0f;
                                edit.cur.scale *= k;
                                edit.cur.trans[0] = cx + k * (edit.cur.trans[0] - cx);
                                edit.cur.trans[1] = cy + k * (edit.cur.trans[1] - cy);
                                edit.cur.trans[2] = cz + k * (edit.cur.trans[2] - cz);
                                edit.recompute_bounds(panel);
                                edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                                overlays.invalidate_buffers();
                                edit_ellipsoids_dirty = true;
                                fx_temp_reset = true;
                                panel.save_status = (k < 1.0f) ? "Scaled 0.5x" : "Scaled 2x";
                            }
                            break;
                        case UiAction::EditExportSog:
                        case UiAction::EditExportSpz:
                        case UiAction::EditExportSplat:
                        case UiAction::EditExportPly:
                            if (edit.has_base) {
                                try {
                                    const auto comp = edit.build_compacted();
                                    igs_metal::ExportGaussianData ed{};
                                    ed.count = comp.count;
                                    ed.sh_degree = comp.sh_degree;
                                    ed.means3D = comp.means3D.data();
                                    ed.scales_raw = comp.scales_raw.data();
                                    ed.rotations = comp.rotations.data();
                                    ed.opacities = comp.opacities.data();
                                    ed.opacity_linear = comp.opacity_linear.empty() ? nullptr : comp.opacity_linear.data();
                                    ed.sh_dc = comp.sh_dc.data();
                                    ed.sh_rest_f = comp.sh_rest_f.empty() ? nullptr : comp.sh_rest_f.data();
                                    ed.model = comp.model;
                                    std::string ext = ".ply";
                                    if (a == UiAction::EditExportSog) ext = ".sog";
                                    else if (a == UiAction::EditExportSpz) ext = ".spz";
                                    else if (a == UiAction::EditExportSplat) ext = ".splat";
                                    const std::string out_p = edit.edited_export_path(ext);
                                    if (a == UiAction::EditExportSog) {
                                        igs_metal::SogExportOptions sopts{};
                                        sopts.gpu_ctx = &ctx;
                                        igs_metal::export_sog(out_p, ed, sopts);
                                    }
                                    else if (a == UiAction::EditExportSpz) igs_metal::export_spz(out_p, ed);
                                    else if (a == UiAction::EditExportSplat) igs_metal::export_splat(out_p, ed);
                                    else write_binary_ply(out_p, comp);
                                    const double mb = double(std::filesystem::file_size(out_p)) / (1024.0 * 1024.0);
                                    char msg[96];
                                    std::snprintf(msg, sizeof(msg), "Saved %s (%.1f MB)",
                                                  std::filesystem::path(out_p).filename().c_str(), mb);
                                    panel.save_status = msg;
                                } catch (const std::exception& e) {
                                    panel.save_status = std::string("Export err: ") + e.what();
                                }
                            }
                            break;
                        default: break;
                    }
                };
                if (input.cmd_undo) { input.cmd_undo = false; apply_action(UiAction::EditUndo); }
                if (input.cmd_redo) { input.cmd_redo = false; apply_action(UiAction::EditRedo); }
                if (!input.dropped_paths.empty()) {
                    const std::string drop_path = input.dropped_paths.back();
                    input.dropped_paths.clear();
                    try {
                        // Stage and validate fully before mutating live_session or current scene.
                        auto staged = stage_viewer_scene(drop_path, -1, fbw, fbh, ctx);
                        igs::FreeCamera new_free;
                        new_free.reset(staged.model.train_cameras.front(), staged.model.cameras_extent);
                        new_free.level_up(staged.model.train_cameras);
                        igs::FollowCamera new_follow;
                        new_follow.build(staged.model.train_cameras, staged.model.cameras_extent);

                        live_session.reset();
                        camera_gt_views.clear();
                        gt_tex = nil;
                        gt_tex_cam = SIZE_MAX;
                        const float drop_f2d = staged.sog_filter_2d_var;
                        const std::vector<float> init_rest = staged.sh_rest_f;
                        const std::vector<float> init_oplin = staged.opacity_linear;
                        const uint32_t init_deg = staged.sh_degree;
                        const float init_cbm = staged.compact_box_mult;
                        const bool init_2dgs = staged.is_2dgs;
                        const std::string init_mtag = staged.model_tag;
                        commit_viewer_scene(std::move(staged), rasterizer, model, ply, sfm_points, use_fp16);
                        edit.init_from_staged(ply, init_rest, init_oplin, init_deg, init_cbm, init_2dgs, init_mtag, drop_path, panel);
                        if (drop_f2d >= 0.0f) panel.filter_2d_var = drop_f2d;
                        overlays.invalidate_buffers();
                        edit_ellipsoids_dirty = false;
                        free_cam = new_free;
                        follow_cam = std::move(new_follow);
                        welcome_mode = false;
                        panel.welcome_mode = false;
                        panel.live_training = false;
                        panel.split_available = false;
                        panel.split_gt = false;
                        panel.edit_crop_enabled = false;
                        panel.edit_brush_mode = false;
                        panel.points_available = !sfm_points.empty();
                        if (!panel.points_available && panel.mode == ViewMode::Points) panel.mode = ViewMode::Splats;
                        panel.camera_count = model.train_cameras.size();
                        panel.gaussians = ply.count;
                        panel.playing_keyframes = false;
                        fx_temp_reset = true;
                        panel.save_status = "Loaded " + std::filesystem::path(drop_path).filename().string();
                    } catch (const std::exception& e) {
                        panel.save_status = std::string("Drop err: ") + e.what();
                    }
                }
                for (int key : input.keys) {
                    if (key == GLFW_KEY_ESCAPE) {
                        if (!ImGui::GetCurrentContext()->OpenPopupStack.empty()) {
                            ImGui::ClosePopupsOverWindow(nullptr, true);
                        } else {
                            glfwSetWindowShouldClose(window, GLFW_TRUE);
                        }
                    } else if (key == GLFW_KEY_H) panel.hidden = !panel.hidden;
                    else if (key == GLFW_KEY_C) panel.show_cameras = !panel.show_cameras;
                    else if (key == GLFW_KEY_V) apply_action(UiAction::ToggleCamera);
                    else if (key == GLFW_KEY_SPACE) apply_action(UiAction::TogglePause);
                    else if (key == GLFW_KEY_T) apply_action(UiAction::ToggleTrainPause);
                    else if (key == GLFW_KEY_G) apply_action(UiAction::ToggleSplitGT);
                    else if (key == GLFW_KEY_M) apply_action(UiAction::ToggleShMode);
                    else if (key == GLFW_KEY_F) apply_action(UiAction::ToggleFp16Layout);
                    else if (key == GLFW_KEY_B) apply_action(UiAction::AddKeyframe);
                    else if (key == GLFW_KEY_K) apply_action(UiAction::SaveCheckpoint);
                    else if (key == GLFW_KEY_P) apply_action(UiAction::Snap);
                    else if (key == GLFW_KEY_LEFT) apply_action(UiAction::Previous);
                    else if (key == GLFW_KEY_RIGHT) apply_action(UiAction::Next);
                }
                input.keys.clear();

                // Advance live training directly on unified memory (zero GPU->CPU copy!).
                if (live_session) {
                    const uint32_t prev_iter = live_session->iteration();
                    if (!panel.train_paused && !live_session->is_finished()) {
                        rasterizer.switch_to_float_sh_rest();
                        live_session->step(panel.steps_per_frame);
                        if (live_session->is_finished() && rasterizer.sh_degree() > 0u) {
                            rasterizer.switch_to_quantized_sh_rest();
                        }
                    }
                    panel.gaussians = live_session->gaussian_count();
                    panel.train_iter = live_session->iteration();
                    panel.train_sh_deg = live_session->sh_degree();
                    panel.train_loss = live_session->last_loss();
                    panel.train_psnr = live_session->last_psnr();
                    panel.train_elapsed_s = live_session->train_elapsed_s();
                    panel.train_finished = live_session->is_finished();
                    if (panel.train_iter != prev_iter) {
                        panel.loss_history.push_back(panel.train_loss);
                        panel.psnr_history.push_back(panel.train_psnr);
                        if (panel.loss_history.size() > 400) panel.loss_history.erase(panel.loss_history.begin());
                        if (panel.psnr_history.size() > 400) panel.psnr_history.erase(panel.psnr_history.begin());
                    }
                    if (panel.mode == ViewMode::Ellipsoids && last_ell_iter != panel.train_iter) {
                        overlays.rebuild_ellipsoids_from_rasterizer(rasterizer);
                        last_ell_iter = panel.train_iter;
                    }
                }

                // Mouse look & WASD movement.
                const bool rmb = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
                if (rmb && !ImGui::GetIO().WantCaptureMouse) {
                    if (looking) {
                        free_cam.look(input.x - last_mx, input.y - last_my);
                    }
                    looking = true;
                    last_mx = input.x;
                    last_my = input.y;
                    if (input.wheel != 0.0) free_cam.scale_speed(input.wheel);
                } else {
                    looking = false;
                }
                input.wheel = 0.0;

                if (panel.camera == CameraMode::Free) {
                    const double fwd = (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
                                     - (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS);
                    const double right = (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
                                       - (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS);
                    const double up = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
                                    - (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS);
                    const bool fast = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                                      glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
                    if (fwd != 0 || right != 0 || up != 0) free_cam.move(fwd, right, up, dt, fast);
                    if (glfwGetKey(window, GLFW_KEY_U) == GLFW_PRESS) free_cam.roll_by(-1.5 * dt);
                    if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS) free_cam.roll_by(1.5 * dt);
                } else {
                    follow_cam.advance(dt);
                    panel.camera_index = follow_cam.key_before();
                    panel.paused = follow_cam.paused;
                }

                // Interactive split-screen divider dragging with LMB.
                const bool lmb = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
                const bool shift_held = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                                        glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
                if (panel.split_gt && lmb && !ImGui::GetIO().WantCaptureMouse && w > 0) {
                    dragging_split = true;
                    panel.split_x = std::clamp(static_cast<float>(input.x / double(w)), 0.02f, 0.98f);
                } else if (!lmb) {
                    dragging_split = false;
                    brushing = false;
                    brush_pushed_undo = false;
                }
                (void)dragging_split;

                rasterizer.set_min_opacity_cutoff(panel.min_opacity);
                rasterizer.set_max_scale_cutoff(panel.max_scale);
                rasterizer.set_filter_2d_var(panel.filter_2d_var);
                panel.vram_mb = double(rasterizer.gaussian_vram_bytes()) / (1024.0 * 1024.0);
                panel.sh_is_float = rasterizer.sh_rest_is_float();
                panel.sh_toggle_available = (rasterizer.sh_degree() > 0u && rasterizer.sh_rest_has_float());
                panel.compact_fp16 = rasterizer.is_compact_fp16();
                panel.fp16_toggle_available = (!panel.live_training && !panel.welcome_mode && rasterizer.gaussian_count() > 0u);

                const igs::Pose cur_pose = panel.camera == CameraMode::Follow ? follow_cam.pose() : free_cam.pose;
                IgsCamera cur_cam = igs::camera_of(cur_pose, fbw, fbh);

                // Shift + LMB Brush Delete in Edit mode.
                if (!panel.live_training && !panel.welcome_mode && panel.edit_open &&
                    panel.edit_brush_mode && edit.has_base && lmb && shift_held &&
                    !ImGui::GetIO().WantCaptureMouse && w > 0 && h > 0) {
                    brushing = true;
                    const float sx_scale = float(fbw) / float(w);
                    const float sy_scale = float(fbh) / float(h);
                    const float mx_fb = static_cast<float>(input.x) * sx_scale;
                    const float my_fb = static_cast<float>(input.y) * sy_scale;
                    const float rad_fb = panel.edit_brush_radius * 0.5f * (sx_scale + sy_scale);
                    const float rad_fb2 = rad_fb * rad_fb;
                    const float fx = float(fbw) / (2.0f * cur_cam.tan_fovx);
                    const float fy = float(fbh) / (2.0f * cur_cam.tan_fovy);
                    const float cx = 0.5f * float(fbw);
                    const float cy = 0.5f * float(fbh);
                    const float* vm = cur_cam.view;
                    bool any_deleted = false;
                    for (uint32_t i = 0; i < edit.base_count; ++i) {
                        if (!edit.cur.alive[i]) continue;
                        const float px_w = edit.cur_xyz[3u * i + 0u];
                        const float py_w = edit.cur_xyz[3u * i + 1u];
                        const float pz_w = edit.cur_xyz[3u * i + 2u];
                        const float pz = vm[2]*px_w + vm[6]*py_w + vm[10]*pz_w + vm[14];
                        if (!(pz > IGS_NEAR_PLANE)) continue;
                        const float px = vm[0]*px_w + vm[4]*py_w + vm[8]*pz_w + vm[12];
                        const float py = vm[1]*px_w + vm[5]*py_w + vm[9]*pz_w + vm[13];
                        const float sx = fx * px / pz + cx;
                        const float sy = fy * py / pz + cy;
                        const float dx = sx - mx_fb;
                        const float dy = sy - my_fb;
                        if (dx*dx + dy*dy <= rad_fb2) {
                            if (!brush_pushed_undo) {
                                edit.push_undo();
                                brush_pushed_undo = true;
                            }
                            edit.cur.alive[i] = 0u;
                            any_deleted = true;
                        }
                    }
                    if (any_deleted) {
                        edit.upload_to_rasterizer(rasterizer, panel, use_fp16);
                        overlays.invalidate_buffers();
                        edit_ellipsoids_dirty = true;
                        fx_temp_reset = true;
                    }
                }
                (void)brushing;

                if (!panel.live_training && !panel.welcome_mode &&
                    panel.mode == ViewMode::Ellipsoids && edit_ellipsoids_dirty) {
                    overlays.rebuild_ellipsoids_from_rasterizer(rasterizer);
                    edit_ellipsoids_dirty = false;
                }

                overlays.update_crop_wireframe(panel);

                const bool active_split_gt = panel.split_gt && !panel.playing_keyframes;
                if (active_split_gt && panel.camera_index < camera_gt_views.size()) {
                    apply_gt_view_fov(cur_cam, *camera_gt_views[panel.camera_index]);
                    if (gt_tex_cam != panel.camera_index || !gt_tex) {
                        gt_tex = upload_gt_texture(dev, ctx, live_session ? &live_session->image_cache() : nullptr,
                                                   *camera_gt_views[panel.camera_index]);
                        gt_tex_cam = panel.camera_index;
                    }
                }

                id<CAMetalDrawable> drawable = [layer nextDrawable];
                if (!drawable) continue;

                const uint32_t slot = static_cast<uint32_t>(frame_idx & 1u);
                const bool has_splats = (!panel.welcome_mode && rasterizer.gaussian_count() > 0u);
                const bool use_temp_now = (has_splats && fx_temp != nil && splat_low_tex[slot] != nil &&
                                           depth_low_tex[slot] != nil && motion_low_tex[slot] != nil &&
                                           panel.mode == ViewMode::Splats);
                const bool use_spat_now = (has_splats && !use_temp_now && fx_scaler != nil && splat_low_tex[slot] != nil &&
                                           (panel.mode == ViewMode::Splats || panel.mode == ViewMode::Depth));
                const bool use_fx_now = (use_temp_now || use_spat_now);
                IgsCamera rcam = use_fx_now ? igs::camera_of(cur_pose, rw, rh) : cur_cam;
                if (use_fx_now && active_split_gt && panel.camera_index < camera_gt_views.size()) {
                    apply_gt_view_fov(rcam, *camera_gt_views[panel.camera_index]);
                }
                if (panel.mode != prev_view_mode) {
                    fx_temp_reset = true;
                    prev_view_mode = panel.mode;
                }
                if (live_session && panel.train_iter != prev_train_iter_fx) {
                    fx_temp_reset = true;
                    prev_train_iter_fx = panel.train_iter;
                }

                uint64_t ev_val = 0;
                id<MTLTexture> rtex = use_fx_now ? splat_low_tex[slot] : splat_tex[slot];
                if (has_splats && (panel.mode == ViewMode::Splats || panel.mode == ViewMode::Depth)) {
                    // Double-buffered texture ring: wait only for this slot's prior legacy presentation.
                    if (present_done_val[slot] > 0) {
                        [queue4 waitForEvent:present_done_ev value:present_done_val[slot]];
                    }
                    rasterizer.flush_pending_texture();
                    if (rasterizer.consume_texture_overflow()) {
                        // Previous async frame overflowed pair capacity; force sync retry so we never display blank.
                        fx_temp_reset = true;
                    }
                }
                float jx = 0.0f, jy = 0.0f;
                BOOL temp_did_reset = NO;
                if (has_splats && use_temp_now) {
                    const igs_metal::CameraParams mrcam = to_metal_camera(rcam);
                    float cur_w2c[16], cur_c2w[16];
                    cam_matrices_from_params(mrcam, cur_w2c, cur_c2w);
                    if (fx_temp_reset) {
                        std::memcpy(prev_w2c, cur_w2c, sizeof(prev_w2c));
                        prev_rcam = mrcam;
                        temp_did_reset = YES;
                        fx_temp_reset = false;
                    }
                    const float d_near = std::max(0.2f, float(0.25 * model.cameras_extent));
                    const float d_far = std::max(d_near + 1.0f, float(8.0 * model.cameras_extent));
                    halton_jitter_8(frame_idx, jx, jy);
                    auto t = rasterizer.render_temporal_to_textures(
                        mrcam, cur_c2w, prev_w2c, prev_rcam, rw, rh, d_near, d_far,
                        jx, jy, model.background, panel.scale,
                        (__bridge void*)splat_low_tex[slot],
                        (__bridge void*)depth_low_tex[slot],
                        (__bridge void*)motion_low_tex[slot],
                        &ev_val);
                    // Wait & retry synchronously only on indirect pair overflow so a sudden tile spike never blanks the screen.
                    rasterizer.flush_pending_texture();
                    if (rasterizer.consume_texture_overflow()) {
                        ev_val = 0;
                        t = rasterizer.render_temporal_to_textures(
                            mrcam, cur_c2w, prev_w2c, prev_rcam, rw, rh, d_near, d_far,
                            jx, jy, model.background, panel.scale,
                            (__bridge void*)splat_low_tex[slot],
                            (__bridge void*)depth_low_tex[slot],
                            (__bridge void*)motion_low_tex[slot],
                            nullptr);
                    }
                    std::memcpy(prev_w2c, cur_w2c, sizeof(prev_w2c));
                    prev_rcam = mrcam;
                    panel.pairs = t.total_pairs;
                    const double inst_fps = 1.0 / dt;
                    smooth_fps = smooth_fps == 0.0 ? inst_fps : (0.9 * smooth_fps + 0.1 * inst_fps);
                    panel.fps = smooth_fps;
                } else if (has_splats && panel.mode == ViewMode::Splats) {
                    const auto mrcam = to_metal_camera(rcam);
                    auto t = rasterizer.render_to_texture(
                        mrcam, rw, rh, model.background, panel.scale,
                        (__bridge void*)rtex, &ev_val);
                    rasterizer.flush_pending_texture();
                    if (rasterizer.consume_texture_overflow()) {
                        ev_val = 0;
                        t = rasterizer.render_to_texture(
                            mrcam, rw, rh, model.background, panel.scale,
                            (__bridge void*)rtex, nullptr);
                    }
                    panel.pairs = t.total_pairs;
                    const double inst_fps = 1.0 / dt;
                    smooth_fps = smooth_fps == 0.0 ? inst_fps : (0.9 * smooth_fps + 0.1 * inst_fps);
                    panel.fps = smooth_fps;
                } else if (has_splats && panel.mode == ViewMode::Depth) {
                    const float d_near = std::max(0.2f, float(0.25 * model.cameras_extent));
                    const float d_far = std::max(d_near + 1.0f, float(2.0 * model.cameras_extent));
                    const auto mrcam = to_metal_camera(rcam);
                    auto t = rasterizer.render_depth_to_texture(
                        mrcam, rw, rh, d_near, d_far, panel.scale,
                        (__bridge void*)rtex, &ev_val);
                    rasterizer.flush_pending_texture();
                    if (rasterizer.consume_texture_overflow()) {
                        ev_val = 0;
                        t = rasterizer.render_depth_to_texture(
                            mrcam, rw, rh, d_near, d_far, panel.scale,
                            (__bridge void*)rtex, nullptr);
                    }
                    panel.pairs = t.total_pairs;
                    const double inst_fps = 1.0 / dt;
                    smooth_fps = smooth_fps == 0.0 ? inst_fps : (0.9 * smooth_fps + 0.1 * inst_fps);
                    panel.fps = smooth_fps;
                }

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (ev_val > 0) {
                    [cb encodeWaitForEvent:(__bridge id<MTLEvent>)ctx.mtl_shared_event() value:ev_val];
                }
                if (use_temp_now) {
                    fx_temp.colorTexture = splat_low_tex[slot];
                    fx_temp.depthTexture = depth_low_tex[slot];
                    fx_temp.motionTexture = motion_low_tex[slot];
                    fx_temp.outputTexture = splat_tex[slot];
                    fx_temp.inputContentWidth = rw;
                    fx_temp.inputContentHeight = rh;
                    fx_temp.jitterOffsetX = -jx;
                    fx_temp.jitterOffsetY = -jy;
                    fx_temp.reset = temp_did_reset;
                    [fx_temp encodeToCommandBuffer:cb];
                } else if (use_spat_now) {
                    fx_scaler.colorTexture = splat_low_tex[slot];
                    fx_scaler.outputTexture = splat_tex[slot];
                    fx_scaler.inputContentWidth = rw;
                    fx_scaler.inputContentHeight = rh;
                    [fx_scaler encodeToCommandBuffer:cb];
                }

                MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = drawable.texture;
                rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                rpd.colorAttachments[0].clearColor = MTLClearColorMake(
                    model.background[0], model.background[1], model.background[2], 1.0);
                rpd.depthAttachment.texture = overlays.depth_texture();
                rpd.depthAttachment.loadAction = MTLLoadActionClear;
                rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
                rpd.depthAttachment.clearDepth = 1.0;

                ImGui_ImplMetal_NewFrame(rpd);
                ImGui_ImplGlfw_NewFrame();
                ImGuiIO& io = ImGui::GetIO();
                io.DisplaySize = ImVec2(float(w), float(h));
                io.DisplayFramebufferScale = ImVec2(float(fbw) / w, float(fbh) / h);
                io.DeltaTime = float(dt);
                ImGui::NewFrame();
                UiAction ui_action = UiAction::None;
                if (panel.welcome_mode) {
                    const float cw = 440.0f, ch = 200.0f;
                    ImGui::SetNextWindowPos(ImVec2(0.5f * (float(w) - cw), 0.5f * (float(h) - ch)));
                    ImGui::SetNextWindowSize(ImVec2(cw, ch));
                    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.075f, 0.10f, 0.94f));
                    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.48f, 0.91f, 0.80f, 0.35f));
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28.0f, 26.0f));
                    ImGui::Begin("Welcome", nullptr,
                                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
                    ImFont* f_bold = fonts.semibold ? fonts.semibold : ImGui::GetFont();
                    ImFont* f_reg = fonts.regular ? fonts.regular : ImGui::GetFont();
                    ImGui::PushFont(f_bold);
                    ImGui::TextColored(ImVec4(0.48f, 0.91f, 0.80f, 1.0f), "InstantGS (Apple Silicon Metal)");
                    ImGui::PopFont();
                    ImGui::Dummy(ImVec2(0.0f, 8.0f));
                    ImGui::PushFont(f_reg);
                    ImGui::TextWrapped("Drop a .sog, .spz, .splat, .ply, or model folder anywhere in this window.");
                    ImGui::Dummy(ImVec2(0.0f, 18.0f));
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.45f, 0.38f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.56f, 0.47f, 1.0f));
                    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 8.0f);
                    if (ImGui::Button("Open File...", ImVec2(148.0f, 34.0f))) {
                        ui_action = UiAction::OpenFileDialog;
                    }
                    ImGui::PopStyleVar();
                    ImGui::PopStyleColor(2);
                    if (!panel.save_status.empty()) {
                        ImGui::SameLine(0.0f, 12.0f);
                        ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.45f, 1.0f), "%s", panel.save_status.c_str());
                    }
                    ImGui::PopFont();
                    ImGui::End();
                    ImGui::PopStyleVar(3);
                    ImGui::PopStyleColor(2);
                } else if (!panel.hidden) {
                    ui_action = draw_overlay_ui(fonts, panel, fbw, fbh);
                }
                if (!panel.live_training && !panel.welcome_mode && panel.edit_open && panel.edit_brush_mode && !panel.hidden) {
                    ImGui::GetForegroundDrawList()->AddCircle(
                        io.MousePos, panel.edit_brush_radius,
                        shift_held ? IM_COL32(255, 110, 90, 230) : IM_COL32(123, 233, 205, 180),
                        48, 1.8f);
                }
                if (active_split_gt && gt_tex) {
                    auto* bg = ImGui::GetBackgroundDrawList();
                    ImFont* fnt = fonts.regular ? fonts.regular : ImGui::GetFont();
                    bg->AddRectFilled(ImVec2(12, h - 34), ImVec2(88, h - 10), IM_COL32(15, 19, 25, 200), 6.0f);
                    bg->AddText(fnt, 12.0f, ImVec2(22, h - 29), IM_COL32(123, 233, 205, 255), "Rendered");
                    bg->AddRectFilled(ImVec2(w - 110, h - 34), ImVec2(w - 12, h - 10), IM_COL32(15, 19, 25, 200), 6.0f);
                    bg->AddText(fnt, 12.0f, ImVec2(w - 98, h - 29), IM_COL32(248, 250, 253, 255), "Ground Truth");
                }
                ImGui::Render();

                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                overlays.encode_scene(enc, has_splats ? splat_tex[slot] : nil, cur_cam, panel.mode, panel.show_cameras, panel.scale, fbw, fbh,
                                      gt_tex, active_split_gt && gt_tex != nil, panel.split_x,
                                      panel.exposure_ev, panel.gamma);
                ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cb, enc);
                [enc endEncoding];

                const uint64_t sig = ++present_done_seq;
                present_done_val[slot] = sig;
                [cb encodeSignalEvent:present_done_ev value:sig];
                [cb presentDrawable:drawable];
                [cb commit];
                ++frame_idx;
                if (ui_action != UiAction::None) {
                    [cb waitUntilCompleted];
                    apply_action(ui_action);
                }
            }
        }

        ImGui_ImplMetal_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "instantgs-viewer: " << e.what() << "\n";
        return 1;
    }
}
