#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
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
#include "metal/common/sh_rest_codes.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "instantgs-viewer -m MODEL [--iteration N] [--headless-png PATH] [--width W] [--height H] "
    "[--mode splats|points|ellipsoids] [--cameras] [--scale S]";

enum class ViewMode { Splats, Points, Ellipsoids };
enum class CameraMode { Free, Follow };
enum class UiAction { None, ToggleCamera, TogglePause, Snap, Previous, Next, Jump };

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

igs_metal::CameraParams to_metal_camera(const IgsCamera& cam) {
    igs_metal::CameraParams out{};
    std::memcpy(out.viewmatrix, cam.view, sizeof(cam.view));
    std::memcpy(out.campos, cam.campos, sizeof(cam.campos));
    out.tan_fovx = cam.tan_fovx;
    out.tan_fovy = cam.tan_fovy;
    return out;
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

    void encode_scene(id<MTLRenderCommandEncoder> enc,
                      id<MTLTexture> splat_tex,
                      const IgsCamera& cam,
                      ViewMode mode,
                      bool show_cameras,
                      float scale,
                      int width, int height) {
        if (mode == ViewMode::Splats && splat_tex) {
            [enc setRenderPipelineState:blit_pso_];
            [enc setFragmentTexture:splat_tex atIndex:0];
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
        if (mode == ViewMode::Ellipsoids && ellipsoid_buf_ && ply_.count > 0) {
            [enc setRenderPipelineState:ellipsoid_pso_];
            [enc setVertexBuffer:ellipsoid_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip
                    vertexStart:0 vertexCount:4 instanceCount:static_cast<NSUInteger>(ply_.count)];
        }
        if (show_cameras && cameras_buf_ && !model_.train_cameras.empty()) {
            [enc setRenderPipelineState:camera_pso_];
            [enc setVertexBuffer:cameras_buf_ offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeLine
                    vertexStart:0 vertexCount:model_.train_cameras.size() * 16];
        }
    }

private:
    igs_metal::MetalContext& ctx_;
    MTLPixelFormat color_fmt_;
    const igs::ModelFolder& model_;
    const igs::PlyGaussians& ply_;
    const std::vector<igs::Point>& points_;
    id<MTLRenderPipelineState> blit_pso_ = nil;
    id<MTLRenderPipelineState> camera_pso_ = nil;
    id<MTLRenderPipelineState> point_pso_ = nil;
    id<MTLRenderPipelineState> ellipsoid_pso_ = nil;
    id<MTLDepthStencilState> depth_state_ = nil;
    id<MTLTexture> depth_tex_ = nil;
    id<MTLBuffer> points_buf_ = nil;
    id<MTLBuffer> ellipsoid_buf_ = nil;
    id<MTLBuffer> cameras_buf_ = nil;
};

UiAction draw_overlay_ui(const OverlayFonts& fonts, PanelState& p, int fb_w, int fb_h) {
    using namespace ImGui;
    constexpr ImU32 white = IM_COL32(248, 250, 253, 255);
    constexpr ImU32 grey = IM_COL32(185, 194, 202, 255);
    constexpr ImU32 mint = IM_COL32(123, 233, 205, 255);
    constexpr ImU32 line = IM_COL32(255, 255, 255, 36);
    constexpr ImU32 soft = IM_COL32(255, 255, 255, 19);

    const bool follow = p.camera == CameraMode::Follow;
    const float h = !p.expanded ? 107.0f : p.help ? 435.0f : follow ? 365.0f : 306.0f;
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
            {"Step camera", "Left / Right"}, {"Snap nearest", "P"}, {"Toggle cameras", "C"}, {"Hide UI", "H"},
            {"Fullscreen", "F11"}, {"Quit", "Esc"}
        };
        float row = 152;
        for (const auto& pair : rows) {
            text(14, row, pair[0], 12, grey);
            text(200, row, pair[1], 12, white, 2, true);
            row += 18;
        }
        text(14, 415, "Back to settings", 12, mint);
        if (button("back", 10, 402, 192, 26)) p.help = false;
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
            for (auto mode : {ViewMode::Splats, ViewMode::Points, ViewMode::Ellipsoids}) {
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
        std::string headless_png;
        int iteration = -1;
        int req_w = 0, req_h = 0;
        ViewMode initial_mode = ViewMode::Splats;
        bool initial_cameras = false;
        float initial_scale = 1.0f;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                std::cout << kUsage << "\n";
                return 0;
            } else if (arg == "-m" || arg == "--model_path") {
                if (++i >= argc) throw std::runtime_error("Missing value for " + arg);
                model_path = argv[i];
            } else if (arg == "--iteration") {
                if (++i >= argc) throw std::runtime_error("Missing value for --iteration");
                iteration = parse_int("--iteration", argv[i]);
            } else if (arg == "--headless-png") {
                if (++i >= argc) throw std::runtime_error("Missing value for --headless-png");
                headless_png = argv[i];
            } else if (arg == "--width") {
                if (++i >= argc) throw std::runtime_error("Missing value for --width");
                req_w = parse_int("--width", argv[i]);
            } else if (arg == "--height") {
                if (++i >= argc) throw std::runtime_error("Missing value for --height");
                req_h = parse_int("--height", argv[i]);
            } else if (arg == "--mode") {
                if (++i >= argc) throw std::runtime_error("Missing value for --mode");
                const std::string m = argv[i];
                if (m == "splats") initial_mode = ViewMode::Splats;
                else if (m == "points") initial_mode = ViewMode::Points;
                else if (m == "ellipsoids") initial_mode = ViewMode::Ellipsoids;
                else throw std::runtime_error("Unknown --mode: " + m);
            } else if (arg == "--cameras") {
                initial_cameras = true;
            } else if (arg == "--scale") {
                if (++i >= argc) throw std::runtime_error("Missing value for --scale");
                initial_scale = std::max(0.01f, std::stof(argv[i]));
            } else {
                throw std::runtime_error("Unrecognized argument: " + arg);
            }
        }
        if (model_path.empty()) {
            std::cerr << kUsage << "\n";
            return 2;
        }

        const auto model = igs::load_model_folder(model_path, iteration);
        const auto ply = igs::load_ply(model.ply_path);
        std::vector<igs::Point> sfm_points;
        const auto input_ply = std::filesystem::path(model.model_path) / "input.ply";
        if (std::filesystem::is_regular_file(input_ply)) {
            sfm_points = igs::load_points(input_ply.string());
        }

        int win_w = 1280, win_h = 720;
        const auto first_cam = igs::camera_from_entry(model.train_cameras.front(), win_w, win_h);
        if (req_w > 0) win_w = req_w;
        if (req_h > 0) win_h = req_h;

        igs_metal::MetalContext ctx;
        igs_metal::MetalRasterizer rasterizer(ctx);

        const size_t P = static_cast<size_t>(ply.count);
        const std::vector<int8_t> sh_q = igs_metal::quantize_sh_rest(ply.f_rest.data(), P);
        igs_metal::GaussianScene scene{};
        scene.count = static_cast<uint32_t>(P);
        scene.sh_degree = static_cast<uint32_t>(ply.sh_degree);
        scene.compact_box_mult = static_cast<float>(model.compact_box_mult);
        scene.means3D = ply.xyz.data();
        scene.scales_raw = ply.scale.data();
        scene.rotations = ply.rotation.data();
        scene.opacities = ply.opacity.data();
        scene.sh_dc = ply.f_dc.data();
        scene.sh_rest_q = sh_q.data();
        scene.sh_rest_q_bytes = sh_q.size();
        rasterizer.upload_gaussians(scene);

        std::cout << "InstantGS Metal Viewer loaded " << P << " Gaussians on " << ctx.device_name() << "\n";

        // Headless PNG export path (renders offscreen with zero windowing dependency).
        if (!headless_png.empty()) {
            @autoreleasepool {
                id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
                MTLTextureDescriptor* td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:win_w height:win_h mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> target_tex = [dev newTextureWithDescriptor:td];
                id<MTLTexture> splat_tex = nil;
                if (initial_mode == ViewMode::Splats) {
                    splat_tex = [dev newTextureWithDescriptor:td];
                }

                igs::FreeCamera cam_ctrl;
                cam_ctrl.reset(model.train_cameras.front(), model.cameras_extent);
                const IgsCamera cam = igs::camera_of(cam_ctrl.pose, win_w, win_h);

                OverlayRenderer overlays(ctx, MTLPixelFormatRGBA8Unorm, model, ply, sfm_points);
                overlays.ensure_depth(win_w, win_h);

                igs_metal::RenderTimings t{};
                if (initial_mode == ViewMode::Splats) {
                    t = rasterizer.render_to_texture(
                        to_metal_camera(cam), win_w, win_h, model.background, initial_scale,
                        (__bridge void*)splat_tex, nullptr);
                }

                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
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
                overlays.encode_scene(enc, splat_tex, cam, initial_mode, initial_cameras, initial_scale, win_w, win_h);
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
            const int chord = GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER;
            if (action == GLFW_PRESS && !(mods & chord)) {
                static_cast<InputState*>(glfwGetWindowUserPointer(w))->keys.push_back(key);
            }
        });

        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();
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
        const auto font_dir = executable_dir() / "fonts";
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
        follow_cam.build(model.train_cameras, model.cameras_extent);

        PanelState panel;
        panel.mode = initial_mode;
        panel.show_cameras = initial_cameras;
        panel.points_available = !sfm_points.empty();
        panel.scale = initial_scale;
        panel.camera_count = model.train_cameras.size();
        panel.gaussians = ply.count;

        id<MTLTexture> splat_tex = nil;
        bool looking = false;
        double last_mx = 0, last_my = 0;
        auto prev_time = std::chrono::steady_clock::now();
        double smooth_fps = 0.0;

        while (!glfwWindowShouldClose(window)) {
            @autoreleasepool {
                glfwPollEvents();
                const auto now = std::chrono::steady_clock::now();
                const double dt = std::max(1e-5, std::chrono::duration<double>(now - prev_time).count());
                prev_time = now;

                int w = 0, h = 0, fbw = 0, fbh = 0;
                glfwGetWindowSize(window, &w, &h);
                glfwGetFramebufferSize(window, &fbw, &fbh);
                if (w <= 0 || h <= 0 || fbw <= 0 || fbh <= 0) continue;

                layer.drawableSize = CGSizeMake(fbw, fbh);
                if (!splat_tex || (int)splat_tex.width != fbw || (int)splat_tex.height != fbh) {
                    MTLTextureDescriptor* td = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                     width:fbw height:fbh mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    splat_tex = [dev newTextureWithDescriptor:td];
                }
                overlays.ensure_depth(fbw, fbh);

                // Keyboard actions.
                auto apply_action = [&](UiAction a) {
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
                        default: break;
                    }
                };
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
                    else if (key == GLFW_KEY_P) apply_action(UiAction::Snap);
                    else if (key == GLFW_KEY_LEFT) apply_action(UiAction::Previous);
                    else if (key == GLFW_KEY_RIGHT) apply_action(UiAction::Next);
                }
                input.keys.clear();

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

                const igs::Pose cur_pose = panel.camera == CameraMode::Follow ? follow_cam.pose() : free_cam.pose;
                const IgsCamera cur_cam = igs::camera_of(cur_pose, fbw, fbh);

                id<CAMetalDrawable> drawable = [layer nextDrawable];
                if (!drawable) continue;
                id<MTLCommandBuffer> cb = [queue commandBuffer];

                if (panel.mode == ViewMode::Splats) {
                    const auto t = rasterizer.render_to_texture(
                        to_metal_camera(cur_cam), fbw, fbh, model.background, panel.scale,
                        (__bridge void*)splat_tex, (__bridge void*)cb);
                    panel.pairs = t.total_pairs;
                    const double inst_fps = 1.0 / dt;
                    smooth_fps = smooth_fps == 0.0 ? inst_fps : (0.9 * smooth_fps + 0.1 * inst_fps);
                    panel.fps = smooth_fps;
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
                if (!panel.hidden) {
                    apply_action(draw_overlay_ui(fonts, panel, fbw, fbh));
                }
                ImGui::Render();

                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                overlays.encode_scene(enc, splat_tex, cur_cam, panel.mode, panel.show_cameras, panel.scale, fbw, fbh);
                ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cb, enc);
                [enc endEncoding];

                [cb presentDrawable:drawable];
                [cb commit];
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
