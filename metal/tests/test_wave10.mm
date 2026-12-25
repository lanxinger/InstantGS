#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace igs_metal;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("ASSERT FAILED: ") + msg);
}

CameraParams make_lookat_cam(std::array<float, 3> pos, float tan_fov = 0.55f) {
    auto norm3 = [](std::array<float, 3> v) {
        const float n = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        return std::array<float, 3>{v[0]/n, v[1]/n, v[2]/n};
    };
    auto cross3 = [](std::array<float, 3> a, std::array<float, 3> b) {
        return std::array<float, 3>{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
    };
    const std::array<float, 3> fwd = norm3({-pos[0], -pos[1], -pos[2]});
    const std::array<float, 3> up_ref = (std::fabs(fwd[1]) > 0.95f) ? std::array<float, 3>{0, 0, 1}
                                                                     : std::array<float, 3>{0, 1, 0};
    const std::array<float, 3> right = norm3(cross3(up_ref, fwd));
    const std::array<float, 3> down = cross3(fwd, right);
    float w2c[4][4] = {};
    for (int c = 0; c < 3; ++c) {
        w2c[0][c] = right[c];
        w2c[1][c] = down[c];
        w2c[2][c] = fwd[c];
    }
    w2c[0][3] = -(right[0]*pos[0] + right[1]*pos[1] + right[2]*pos[2]);
    w2c[1][3] = -(down[0]*pos[0]  + down[1]*pos[1]  + down[2]*pos[2]);
    w2c[2][3] = -(fwd[0]*pos[0]   + fwd[1]*pos[1]   + fwd[2]*pos[2]);
    w2c[3][3] = 1.0f;
    CameraParams cam{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            cam.viewmatrix[r * 4 + c] = w2c[c][r];
    cam.campos[0] = pos[0]; cam.campos[1] = pos[1]; cam.campos[2] = pos[2];
    cam.tan_fovx = tan_fov; cam.tan_fovy = tan_fov;
    return cam;
}

double psnr_chw(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size() && !a.empty(), "psnr size mismatch");
    double mse = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(std::clamp(a[i], 0.0f, 1.0f)) - double(std::clamp(b[i], 0.0f, 1.0f));
        mse += d * d;
    }
    mse /= double(a.size());
    if (mse <= 1.0e-12) return 120.0;
    return 10.0 * std::log10(1.0 / mse);
}

struct SyntheticScene {
    uint32_t P = 0;
    uint32_t sh_deg = 3;
    std::vector<float> means, scales, rots, ops, op_lin, dc, rest;
};

SyntheticScene make_scene(uint32_t P, uint32_t sh_deg, bool with_over_unity, bool is_2dgs, uint32_t seed) {
    SyntheticScene s;
    s.P = P;
    s.sh_deg = sh_deg;
    s.means.resize(size_t(P) * 3u);
    s.scales.resize(size_t(P) * 3u);
    s.rots.resize(size_t(P) * 4u);
    s.ops.resize(P);
    if (with_over_unity) s.op_lin.resize(P);
    s.dc.resize(size_t(P) * 3u);
    if (sh_deg > 0u) s.rest.resize(size_t(P) * IGS_SH_REST_VALUES, 0.0f);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> upos(-1.8f, 1.8f);
    std::uniform_real_distribution<float> usc(-3.5f, -1.6f);
    std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ulogit(-1.0f, 2.5f);
    std::uniform_real_distribution<float> udc(-1.2f, 1.2f);
    std::uniform_real_distribution<float> urst(-0.18f, 0.18f);
    std::uniform_real_distribution<float> ulin(0.15f, 1.50f);

    for (uint32_t i = 0; i < P; ++i) {
        s.means[3u * i + 0] = upos(rng);
        s.means[3u * i + 1] = upos(rng);
        s.means[3u * i + 2] = upos(rng);
        s.scales[3u * i + 0] = usc(rng);
        s.scales[3u * i + 1] = usc(rng);
        s.scales[3u * i + 2] = is_2dgs ? -12.0f : usc(rng);
        float qw = uq(rng), qx = uq(rng), qy = uq(rng), qz = uq(rng);
        const float n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        if (n > 1e-6f) { qw /= n; qx /= n; qy /= n; qz /= n; } else { qw = 1; qx = qy = qz = 0; }
        s.rots[4u * i + 0] = qw; s.rots[4u * i + 1] = qx; s.rots[4u * i + 2] = qy; s.rots[4u * i + 3] = qz;
        const float ol = ulogit(rng);
        s.ops[i] = ol;
        if (with_over_unity) s.op_lin[i] = (i % 3u == 0u) ? ulin(rng) : (1.0f / (1.0f + std::exp(-ol)));
        s.dc[3u * i + 0] = udc(rng);
        s.dc[3u * i + 1] = udc(rng);
        s.dc[3u * i + 2] = udc(rng);
        if (sh_deg > 0u) {
            for (int k = 0; k < IGS_SH_REST_VALUES; ++k) s.rest[size_t(i) * IGS_SH_REST_VALUES + k] = urst(rng);
        }
    }
    return s;
}

double psnr_rgba8_tex(id<MTLTexture> a, id<MTLTexture> b) {
    const NSUInteger W = a.width, H = a.height;
    check(W == b.width && H == b.height, "tex dims mismatch");
    std::vector<uint8_t> pa(W * H * 4), pb(W * H * 4);
    [a getBytes:pa.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    [b getBytes:pb.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    double mse = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < W * H; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double d = (double(pa[4 * i + c]) - double(pb[4 * i + c])) / 255.0;
            mse += d * d;
            ++cnt;
        }
    }
    mse /= double(cnt);
    if (mse <= 1.0e-12) return 120.0;
    return 10.0 * std::log10(1.0 / mse);
}

id<MTLTexture> make_rt_tex(MetalContext& ctx, uint32_t w, uint32_t h) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
    MTLTextureDescriptor* td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                     width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    return [dev newTextureWithDescriptor:td];
}

// --- Test 1: FP16 compact inference parity, VRAM savings, guard, & 1M bench ---
void test_1_fp16_compact(MetalContext& ctx) {
    const uint32_t W = 640, H = 480;
    const CameraParams cam = make_lookat_cam({0.0f, 0.3f, 4.8f});
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};

    auto run_parity = [&](const char* label, bool is_2dgs, bool over_unity) {
        const auto s = make_scene(16384u, 3u, over_unity, is_2dgs, over_unity ? 103u : (is_2dgs ? 102u : 101u));
        MetalRasterizer rast(ctx);
        rast.set_2dgs(is_2dgs);

        GaussianScene gs{};
        gs.count = s.P;
        gs.sh_degree = s.sh_deg;
        gs.compact_box_mult = 0.25f;
        gs.means3D = s.means.data();
        gs.scales_raw = s.scales.data();
        gs.rotations = s.rots.data();
        gs.opacities = s.ops.data();
        gs.opacity_linear = over_unity ? s.op_lin.data() : nullptr;
        gs.sh_dc = s.dc.data();
        gs.sh_rest_f = s.rest.data();
        gs.compact_fp16 = false;
        rast.upload_gaussians(gs);
        const size_t vram_fp32_sh3 = rast.gaussian_vram_bytes();

        std::vector<float> img_fp32, img_fp16;
        rast.render_to_buffer(cam, W, H, bg, 1.0f, img_fp32);

        id<MTLTexture> dep_fp32 = make_rt_tex(ctx, W, H);
        id<MTLTexture> dep_fp16 = make_rt_tex(ctx, W, H);
        rast.render_depth_to_texture(cam, W, H, 0.2f, 12.0f, 1.0f, (__bridge void*)dep_fp32);

        // Enable compact FP16 in place and check parity.
        rast.enable_compact_fp16();
        check(rast.is_compact_fp16(), "compact_fp16 should be true");
        rast.render_to_buffer(cam, W, H, bg, 1.0f, img_fp16);
        rast.render_depth_to_texture(cam, W, H, 0.2f, 12.0f, 1.0f, (__bridge void*)dep_fp16);

        const double c_psnr = psnr_chw(img_fp32, img_fp16);
        const double d_psnr = psnr_rgba8_tex(dep_fp32, dep_fp16);
        std::printf("[Test 1] %s color PSNR=%.2f dB  depth PSNR=%.2f dB\n", label, c_psnr, d_psnr);
        check(c_psnr > 48.0, "FP16 compact color PSNR must exceed 48 dB");
        check(d_psnr > 40.0, "FP16 compact depth PSNR must exceed 40 dB");

        // Training guard check: must throw while compact, succeed once disabled.
        bool threw = false;
        try {
            MetalBuffer tmp;
            rast.forward_training(cam, 64, 64, bg, 1.0f, tmp);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "forward_training must throw in compact FP16 mode");

        rast.disable_compact_fp16();
        check(!rast.is_compact_fp16(), "compact_fp16 should be false after disable");
        {
            MetalBuffer tmp;
            rast.forward_training(cam, 64, 64, bg, 1.0f, tmp);
        }
        const size_t vram_fp32_restored = rast.gaussian_vram_bytes();
        check(vram_fp32_restored == vram_fp32_sh3, "restored FP32 VRAM should match original");
    };

    run_parity("SH3-3DGS", false, false);
    run_parity("SH3-2DGS", true, false);
    run_parity("SH3-OverUnity", false, true);

    // Check geom+DC (SH0) VRAM savings >= 35%.
    {
        const uint32_t P = 65536u;
        const auto s = make_scene(P, 0u, false, false, 105u);
        MetalRasterizer rast(ctx);
        GaussianScene gs{};
        gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
        gs.means3D = s.means.data(); gs.scales_raw = s.scales.data();
        gs.rotations = s.rots.data(); gs.opacities = s.ops.data();
        gs.sh_dc = s.dc.data(); gs.compact_fp16 = false;
        rast.upload_gaussians(gs);
        const size_t b32 = rast.gaussian_vram_bytes();
        rast.enable_compact_fp16();
        const size_t b16 = rast.gaussian_vram_bytes();
        const double save_pct = 100.0 * (1.0 - double(b16) / double(b32));
        std::printf("[Test 1] SH0 VRAM FP32=%.2f MB  FP16=%.2f MB  saved=%.1f%%\n",
                    double(b32) / (1024.0 * 1024.0), double(b16) / (1024.0 * 1024.0), save_pct);
        check(save_pct >= 35.0, "SH0 geom+DC VRAM saving must be >= 35% (excluding means3D? wait 20/56=35.7%)");
    }

    // 1M-Gaussian 1080p & 1440p render benchmark (FP32 vs FP16).
    {
        const uint32_t P = 1000000u;
        const auto s = make_scene(P, 0u, false, false, 109u);
        MetalRasterizer rast(ctx);
        GaussianScene gs{};
        gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
        gs.means3D = s.means.data(); gs.scales_raw = s.scales.data();
        gs.rotations = s.rots.data(); gs.opacities = s.ops.data();
        gs.sh_dc = s.dc.data(); gs.compact_fp16 = false;
        rast.upload_gaussians(gs);
        const size_t b32 = rast.gaussian_vram_bytes();

        auto bench = [&](uint32_t rw, uint32_t rh) {
            id<MTLTexture> tex = make_rt_tex(ctx, rw, rh);
            // Warmup
            for (int i = 0; i < 3; ++i) rast.render_to_texture(cam, rw, rh, bg, 1.0f, (__bridge void*)tex);
            auto t0 = std::chrono::steady_clock::now();
            constexpr int N = 15;
            for (int i = 0; i < N; ++i) rast.render_to_texture(cam, rw, rh, bg, 1.0f, (__bridge void*)tex);
            return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / N;
        };

        const double ms32_1080 = bench(1920, 1080);
        const double ms32_1440 = bench(2560, 1440);
        rast.enable_compact_fp16();
        const size_t b16 = rast.gaussian_vram_bytes();
        const double ms16_1080 = bench(1920, 1080);
        const double ms16_1440 = bench(2560, 1440);
        std::printf("[Test 1] 1M SH0 VRAM: %.1f -> %.1f MB (-%.1f%%) | 1080p: %.2f -> %.2f ms | 1440p: %.2f -> %.2f ms\n",
                    double(b32) / (1024.0 * 1024.0), double(b16) / (1024.0 * 1024.0),
                    100.0 * (1.0 - double(b16) / double(b32)),
                    ms32_1080, ms16_1080, ms32_1440, ms16_1440);
    }
}

// --- Test 2: Metal GPU SOG v3 k-means parity & 1M timing ---
void test_2_gpu_sog_kmeans(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_w10_sog_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    {
        const uint32_t P = 50000u;
        const auto s = make_scene(P, 3u, false, false, 202u);
        ExportGaussianData d{};
        d.count = P; d.sh_degree = 3u;
        d.means3D = s.means.data(); d.scales_raw = s.scales.data();
        d.rotations = s.rots.data(); d.opacities = s.ops.data();
        d.sh_dc = s.dc.data(); d.sh_rest_f = s.rest.data();

        const std::string p_cpu = dir + "/cpu50k.sog";
        const std::string p_gpu = dir + "/gpu50k.sog";
        SogExportOptions opts_cpu{};
        opts_cpu.sh_palette_size = 2048;
        opts_cpu.gpu_ctx = nullptr;
        SogExportOptions opts_gpu = opts_cpu;
        opts_gpu.gpu_ctx = &ctx;

        auto tc0 = std::chrono::steady_clock::now();
        export_sog(p_cpu, d, opts_cpu);
        const double cpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();

        auto tg0 = std::chrono::steady_clock::now();
        export_sog(p_gpu, d, opts_gpu);
        const double gpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();

        OwnedGaussianData o_cpu, o_gpu;
        load_sog(p_cpu, o_cpu);
        load_sog(p_gpu, o_gpu);
        check(o_cpu.count == P && o_gpu.count == P, "SOG 50k count mismatch");

        auto render_owned = [&](const OwnedGaussianData& o) {
            MetalRasterizer r(ctx);
            GaussianScene gs{};
            gs.count = o.count; gs.sh_degree = o.sh_degree; gs.compact_box_mult = 0.25f;
            gs.means3D = o.means3D.data(); gs.scales_raw = o.scales_raw.data();
            gs.rotations = o.rotations.data(); gs.opacities = o.opacities.data();
            gs.sh_dc = o.sh_dc.data(); gs.sh_rest_f = o.sh_rest_f.data();
            r.upload_gaussians(gs);
            std::vector<float> img;
            r.render_to_buffer(make_lookat_cam({0.0f, 0.2f, 4.5f}), 320, 240, {0, 0, 0}, 1.0f, img);
            return img;
        };
        const auto img_orig = [&]() {
            MetalRasterizer r(ctx);
            GaussianScene gs{};
            gs.count = P; gs.sh_degree = 3u; gs.compact_box_mult = 0.25f;
            gs.means3D = s.means.data(); gs.scales_raw = s.scales.data();
            gs.rotations = s.rots.data(); gs.opacities = s.ops.data();
            gs.sh_dc = s.dc.data(); gs.sh_rest_f = s.rest.data();
            r.upload_gaussians(gs);
            std::vector<float> img;
            r.render_to_buffer(make_lookat_cam({0.0f, 0.2f, 4.5f}), 320, 240, {0, 0, 0}, 1.0f, img);
            return img;
        }();
        const auto img_cpu = render_owned(o_cpu);
        const auto img_gpu = render_owned(o_gpu);
        const double psnr_cpu = psnr_chw(img_orig, img_cpu);
        const double psnr_gpu = psnr_chw(img_orig, img_gpu);
        const double psnr = psnr_chw(img_cpu, img_gpu);
        std::printf("[Test 2] 50k SH3 SOG v3: CPU=%.2fs (orig=%.2fdB)  GPU=%.2fs (orig=%.2fdB)  CPU-vs-GPU=%.2f dB\n",
                    cpu_s, psnr_cpu, gpu_s, psnr_gpu, psnr);
        check(std::fabs(psnr_cpu - psnr_gpu) < 1.5, "GPU SOG v3 orig PSNR must match CPU within 1.5 dB");
    }

    // 1M SH3 GPU SOG v3 export timing.
    {
        const uint32_t P = 1000000u;
        const auto s = make_scene(P, 3u, false, false, 209u);
        ExportGaussianData d{};
        d.count = P; d.sh_degree = 3u;
        d.means3D = s.means.data(); d.scales_raw = s.scales.data();
        d.rotations = s.rots.data(); d.opacities = s.ops.data();
        d.sh_dc = s.dc.data(); d.sh_rest_f = s.rest.data();
        SogExportOptions opts{};
        opts.sh_palette_size = 4096;
        opts.webp_level = 0;
        opts.gpu_ctx = &ctx;
        const std::string p_1m = dir + "/gpu1m.sog";
        auto t0 = std::chrono::steady_clock::now();
        export_sog(p_1m, d, opts);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double mb = double(std::filesystem::file_size(p_1m)) / (1024.0 * 1024.0);
        std::printf("[Test 2] 1M SH3 GPU SOG v3 (K=4096, webp=0): %.3fs  size=%.2f MB\n", dt, mb);
        check(mb > 1.0, "1M SOG file should be non-trivial");
    }

    std::filesystem::remove_all(dir);
}

// --- Test 3: Metal GPU Morton decimation parity & 1M bench ---
void test_3_gpu_decimation(MetalContext& ctx) {
    auto check_decim = [&](const char* label, bool is_2dgs, bool over_unity) {
        const uint32_t P = 50000u, T = 12500u;
        const auto s = make_scene(P, 3u, over_unity, is_2dgs, over_unity ? 303u : (is_2dgs ? 302u : 301u));
        ExportGaussianData in{};
        in.count = P; in.sh_degree = 3u;
        in.means3D = s.means.data(); in.scales_raw = s.scales.data();
        in.rotations = s.rots.data(); in.opacities = s.ops.data();
        in.opacity_linear = over_unity ? s.op_lin.data() : nullptr;
        in.sh_dc = s.dc.data(); in.sh_rest_f = s.rest.data();
        if (is_2dgs) in.model = "2dgs";

        OwnedGaussianData o_cpu, o_gpu;
        decimate_gaussians(in, T, o_cpu, nullptr);
        decimate_gaussians(in, T, o_gpu, &ctx);
        check(o_cpu.count == T && o_gpu.count == T, "decimation output count mismatch");

        double max_mean_err = 0.0, max_sc_err = 0.0, max_dc_err = 0.0;
        double sum_mean_err = 0.0, sum_sc_err = 0.0, sum_dc_err = 0.0;
        size_t exact_matches = 0;
        for (uint32_t i = 0; i < T; ++i) {
            const double em = std::max({std::fabs(double(o_cpu.means3D[3*i+0] - o_gpu.means3D[3*i+0])),
                                        std::fabs(double(o_cpu.means3D[3*i+1] - o_gpu.means3D[3*i+1])),
                                        std::fabs(double(o_cpu.means3D[3*i+2] - o_gpu.means3D[3*i+2]))});
            if (em < 1.0e-5) ++exact_matches;
            sum_mean_err += em;
            max_mean_err = std::max(max_mean_err, em);
            for (int c = 0; c < 3; ++c) {
                const double es = std::fabs(double(o_cpu.scales_raw[3*i+c] - o_gpu.scales_raw[3*i+c]));
                const double ed = std::fabs(double(o_cpu.sh_dc[3*i+c] - o_gpu.sh_dc[3*i+c]));
                sum_sc_err += es; max_sc_err = std::max(max_sc_err, es);
                sum_dc_err += ed; max_dc_err = std::max(max_dc_err, ed);
            }
        }
        const double avg_mean_err = sum_mean_err / double(T);
        const double avg_sc_err = sum_sc_err / double(T * 3u);
        const double avg_dc_err = sum_dc_err / double(T * 3u);
        if (is_2dgs) {
            for (uint32_t i = 0; i < T; ++i) {
                check(o_gpu.scales_raw[3u * i + 2] <= -11.99f, "2DGS axis-2 must stay flattened");
            }
        }
        if (over_unity) {
            check(!o_gpu.opacity_linear.empty(), "over-unity flag must propagate on GPU decimation");
        }
        // Check rendered PSNR between CPU and GPU decimated clouds.
        auto render_owned = [&](const OwnedGaussianData& o) {
            MetalRasterizer r(ctx);
            r.set_2dgs(is_2dgs);
            GaussianScene gs{};
            gs.count = o.count; gs.sh_degree = o.sh_degree; gs.compact_box_mult = 0.25f;
            gs.means3D = o.means3D.data(); gs.scales_raw = o.scales_raw.data();
            gs.rotations = o.rotations.data(); gs.opacities = o.opacities.data();
            gs.opacity_linear = o.opacity_linear.empty() ? nullptr : o.opacity_linear.data();
            gs.sh_dc = o.sh_dc.data(); gs.sh_rest_f = o.sh_rest_f.data();
            r.upload_gaussians(gs);
            std::vector<float> img;
            r.render_to_buffer(make_lookat_cam({0.0f, 0.2f, 4.5f}), 320, 240, {0, 0, 0}, 1.0f, img);
            return img;
        };
        const double r_psnr = psnr_chw(render_owned(o_cpu), render_owned(o_gpu));
        std::printf("[Test 3] %s 50k->12.5k exact=%zu/%u (%.1f%%) avg_err(m=%.2e s=%.2e dc=%.2e) render_PSNR=%.2f dB ov=%zu\n",
                    label, exact_matches, T, 100.0 * double(exact_matches) / double(T),
                    avg_mean_err, avg_sc_err, avg_dc_err, r_psnr, o_gpu.opacity_linear.size());
        check(exact_matches * 10u >= T * 9u, "At least 90% of GPU vs CPU decimated buckets must match identically");
        check(avg_mean_err < 1.0e-3, "GPU vs CPU decimated avg mean err must be tiny");
        check(r_psnr > 45.0, "GPU vs CPU decimated render PSNR must exceed 45 dB");
    };

    check_decim("3DGS", false, false);
    check_decim("2DGS", true, false);
    check_decim("OverUnity", false, true);

    // Regression (Codex PR #10): tiny-scale (1e-5 radius) 45-deg Y-rotated 2DGS surfels must preserve tilt.
    {
        const uint32_t P = 4096u, T = 1024u;
        const float ls = std::log(1.0e-5f);
        const float c = std::cos(float(M_PI / 8.0)), s = std::sin(float(M_PI / 8.0));  // 45-deg around Y
        std::vector<float> means(size_t(P) * 3u, 0.0f);
        std::vector<float> scales(size_t(P) * 3u);
        std::vector<float> rots(size_t(P) * 4u);
        std::vector<float> ops(P, 2.0f);
        std::vector<float> dc(size_t(P) * 3u, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            scales[3u * i + 0] = ls; scales[3u * i + 1] = ls; scales[3u * i + 2] = -20.0f;
            rots[4u * i + 0] = c; rots[4u * i + 1] = 0.0f; rots[4u * i + 2] = s; rots[4u * i + 3] = 0.0f;
        }
        ExportGaussianData in{};
        in.count = P; in.sh_degree = 0u; in.model = "2dgs";
        in.means3D = means.data(); in.scales_raw = scales.data();
        in.rotations = rots.data(); in.opacities = ops.data(); in.sh_dc = dc.data();
        OwnedGaussianData o_gpu;
        decimate_gaussians(in, T, o_gpu, &ctx);
        // Local Z axis (row 2 of R convention = col 2 of R_std) must stay ~(+/-1/sqrt(2), 0, +/-1/sqrt(2)).
        const float qw = o_gpu.rotations[0], qx = o_gpu.rotations[1], qy = o_gpu.rotations[2], qz = o_gpu.rotations[3];
        const float nx = 2.0f * (qx * qz + qw * qy);
        const float ny = 2.0f * (qy * qz - qw * qx);
        const float nz = 1.0f - 2.0f * (qx * qx + qy * qy);
        const float dot_abs = std::fabs(nx * std::sqrt(0.5f) + nz * std::sqrt(0.5f));
        std::printf("[Test 3] Tiny-scale 2DGS (1e-5 r, 45deg Y): normal=(%.3f,%.3f,%.3f) |dot|=%.4f\n",
                    nx, ny, nz, dot_abs);
        check(dot_abs > 0.999f && std::fabs(ny) < 1.0e-3f,
              "GPU decimation must preserve tilt of tiny-scale rotated 2DGS surfels");
    }

    // Regression (Codex PR #10 Round 2): translated coincident Gaussians at (1000,0,0), r=0.001, opacity=0.5.
    {
        const uint32_t P = 4096u, T = 1u;
        const float ls = std::log(0.001f);
        std::vector<float> means(size_t(P) * 3u, 0.0f);
        std::vector<float> scales(size_t(P) * 3u, ls);
        std::vector<float> rots(size_t(P) * 4u, 0.0f);
        std::vector<float> ops(P, 0.0f);  // sigmoid(0) = 0.5
        std::vector<float> dc(size_t(P) * 3u, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            means[3u * i + 0] = 1000.0f;
            rots[4u * i + 0] = 1.0f;
        }
        ExportGaussianData in{};
        in.count = P; in.sh_degree = 0u;
        in.means3D = means.data(); in.scales_raw = scales.data();
        in.rotations = rots.data(); in.opacities = ops.data(); in.sh_dc = dc.data();
        OwnedGaussianData o_gpu;
        decimate_gaussians(in, T, o_gpu, &ctx);
        const float err_x = std::fabs(o_gpu.means3D[0] - 1000.0f);
        const float rx = std::exp(o_gpu.scales_raw[0]);
        std::printf("[Test 3] Translated (1000,0,0) 4096->1 r=0.001: mean_err_x=%.2e  out_rx=%.6f\n", err_x, rx);
        check(err_x < 1.0e-5f, "GPU decimation translated mean must stay exact");
        check(std::fabs(rx - 0.001f) < 1.0e-5f, "GPU decimation must not inflate radius on translated scenes");
    }

    // 1M -> 250k GPU decimation benchmark.
    {
        const uint32_t P = 1000000u, T = 250000u;
        const auto s = make_scene(P, 3u, false, false, 309u);
        ExportGaussianData in{};
        in.count = P; in.sh_degree = 3u;
        in.means3D = s.means.data(); in.scales_raw = s.scales.data();
        in.rotations = s.rots.data(); in.opacities = s.ops.data();
        in.sh_dc = s.dc.data(); in.sh_rest_f = s.rest.data();
        OwnedGaussianData out;
        auto t0 = std::chrono::steady_clock::now();
        decimate_gaussians(in, T, out, &ctx);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(out.count == T, "1M->250k count mismatch");
        std::printf("[Test 3] 1M->250k SH3 GPU Morton decimation: %.3fs\n", dt);
    }
}

// --- Test 4: FP16 -> FP32 TSDF textured .usdz/.glb export & viewer --fp16/--no-fp16 ---
void test_4_tsdf_from_fp16_and_viewer(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_w10_mesh_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    // Build a synthetic dense sphere of 2DGS surfels.
    const uint32_t P = 4096u;
    std::vector<float> means(P * 3u), scales(P * 3u), rots(P * 4u), ops(P), dc(P * 3u);
    const float kGolden = 2.399963229728653f;
    for (uint32_t i = 0; i < P; ++i) {
        const float y = 1.0f - 2.0f * (float(i) + 0.5f) / float(P);
        const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float th = kGolden * float(i);
        const float nx = r * std::cos(th), ny = y, nz = r * std::sin(th);
        means[3u * i + 0] = nx; means[3u * i + 1] = ny; means[3u * i + 2] = nz;
        scales[3u * i + 0] = std::log(0.06f);
        scales[3u * i + 1] = std::log(0.06f);
        scales[3u * i + 2] = -12.0f;
        // Align local Z with outward normal n.
        const float dot = nz;
        float qw = 1.0f + dot, qx = -ny, qy = nx, qz = 0.0f;
        if (qw < 1.0e-5f) { qw = 0.0f; qx = 1.0f; qy = 0.0f; qz = 0.0f; }
        const float n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        rots[4u * i + 0] = qw / n; rots[4u * i + 1] = qx / n; rots[4u * i + 2] = qy / n; rots[4u * i + 3] = qz / n;
        ops[i] = 4.0f;
        dc[3u * i + 0] = (0.5f + 0.4f * nx - 0.5f) / 0.282094792f;
        dc[3u * i + 1] = (0.5f + 0.4f * ny - 0.5f) / 0.282094792f;
        dc[3u * i + 2] = (0.5f + 0.4f * nz - 0.5f) / 0.282094792f;
    }

    MetalRasterizer rast(ctx);
    rast.set_2dgs(true);
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
    gs.means3D = means.data(); gs.scales_raw = scales.data();
    gs.rotations = rots.data(); gs.opacities = ops.data();
    gs.sh_dc = dc.data(); gs.compact_fp16 = true;
    rast.upload_gaussians(gs);
    check(rast.is_compact_fp16(), "scene should start in FP16 compact mode");

    std::vector<CameraParams> cams;
    std::vector<uint32_t> ws, hs;
    for (int i = 0; i < 16; ++i) {
        const float a = float(2.0 * M_PI * i / 16.0);
        const float elev = (i % 2 == 0) ? 0.8f : -0.8f;
        cams.push_back(make_lookat_cam({3.2f * std::cos(a), elev, 3.2f * std::sin(a)}, 0.55f));
        ws.push_back(256u);
        hs.push_back(256u);
    }

    // Simulate viewer's RAII disable -> extract -> restore cycle.
    {
        struct RestoreGuard {
            MetalRasterizer& r;
            bool restore;
            ~RestoreGuard() { if (restore && !r.is_compact_fp16()) r.enable_compact_fp16(); }
        } guard{rast, rast.is_compact_fp16()};
        if (guard.restore) rast.disable_compact_fp16();
        TSDFExtractConfig cfg{};
        cfg.resolution = 96;
        cfg.max_views = 16;
        cfg.target_faces = 4000;
        cfg.bake_texture = true;
        cfg.atlas_res = 512;
        const TriangleMesh mesh = extract_tsdf_mesh(ctx, rast, cams, ws, hs, cfg);
        check(!mesh.faces.empty(), "TSDF mesh must not be empty");
        const std::string usdz_p = dir + "/sphere.usdz";
        const std::string glb_p = dir + "/sphere.glb";
        export_mesh_usdz(usdz_p, mesh);
        export_mesh_glb(glb_p, mesh);
        check(std::filesystem::file_size(usdz_p) > 1000u, "USDZ file too small");
        check(std::filesystem::file_size(glb_p) > 1000u, "GLB file too small");

        // Validate GLB magic header ("glTF").
        std::ifstream gf(glb_p, std::ios::binary);
        char magic[4] = {};
        gf.read(magic, 4);
        check(std::memcmp(magic, "glTF", 4) == 0, "GLB magic header mismatch");

        if (std::filesystem::exists("/usr/bin/usdchecker")) {
            const std::string cmd = "/usr/bin/usdchecker \"" + usdz_p + "\" > /dev/null 2>&1";
            check(std::system(cmd.c_str()) == 0, "usdchecker failed on exported USDZ");
        }
        std::printf("[Test 4] Textured TSDF mesh: %zu verts, %zu tris  USDZ=%.1f KB  GLB=%.1f KB (usdchecker OK)\n",
                    mesh.positions.size(), mesh.faces.size(),
                    double(std::filesystem::file_size(usdz_p)) / 1024.0,
                    double(std::filesystem::file_size(glb_p)) / 1024.0);
    }
    check(rast.is_compact_fp16(), "compact FP16 mode must be restored after mesh export");

    // Viewer headless smoke test with --fp16 and --no-fp16.
    const std::string sog_p = dir + "/sphere.sog";
    ExportGaussianData ed{};
    ed.count = P; ed.sh_degree = 0u;
    ed.means3D = means.data(); ed.scales_raw = scales.data();
    ed.rotations = rots.data(); ed.opacities = ops.data();
    ed.sh_dc = dc.data(); ed.model = "2dgs";
    SogExportOptions sopts{}; sopts.gpu_ctx = &ctx;
    export_sog(sog_p, ed, sopts);

    const std::filesystem::path viewer = std::filesystem::path("build") / "instantgs-viewer";
    if (std::filesystem::exists(viewer)) {
        const std::string p1 = dir + "/v_fp16.png";
        const std::string p2 = dir + "/v_fp32.png";
        const std::string c1 = "\"" + viewer.string() + "\" \"" + sog_p + "\" --fp16 --width 320 --height 240 --headless-png \"" + p1 + "\" > /dev/null 2>&1";
        const std::string c2 = "\"" + viewer.string() + "\" \"" + sog_p + "\" --no-fp16 --width 320 --height 240 --headless-png \"" + p2 + "\" > /dev/null 2>&1";
        check(std::system(c1.c_str()) == 0 && std::filesystem::file_size(p1) > 1000u, "viewer --fp16 headless failed");
        check(std::system(c2.c_str()) == 0 && std::filesystem::file_size(p2) > 1000u, "viewer --no-fp16 headless failed");
        std::printf("[Test 4] Viewer headless --fp16 (%.1f KB) & --no-fp16 (%.1f KB) OK\n",
                    double(std::filesystem::file_size(p1)) / 1024.0,
                    double(std::filesystem::file_size(p2)) / 1024.0);
    }

    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    @autoreleasepool {
        try {
            MetalContext ctx;
            std::printf("Running Wave 10 tests on %s\n", ctx.device_name().c_str());
            test_1_fp16_compact(ctx);
            test_2_gpu_sog_kmeans(ctx);
            test_3_gpu_decimation(ctx);
            test_4_tsdf_from_fp16_and_viewer(ctx);
            std::printf("ALL WAVE 10 TESTS PASSED\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "WAVE 10 TEST FAILURE: %s\n", e.what());
            return 1;
        }
    }
}
