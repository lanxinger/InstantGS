#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace igs_metal;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("ASSERT FAILED: ") + msg);
}

void write_png_rgb(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgb) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
        for (size_t i = 0; i < size_t(W) * H; ++i) {
            rgba[4 * i + 0] = rgb[3 * i + 0];
            rgba[4 * i + 1] = rgb[3 * i + 1];
            rgba[4 * i + 2] = rgb[3 * i + 2];
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(
            rgba.data(), W, H, 8, W * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) |
                static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGImageRef img = CGBitmapContextCreateImage(gc);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGContextRelease(gc);
        CGColorSpaceRelease(cs);
        if (!ok) throw std::runtime_error("Failed to write RGB PNG: " + path);
    }
}

void write_png_gray16_be(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint16_t>& vals) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        std::vector<uint16_t> be(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            be[i] = static_cast<uint16_t>((vals[i] >> 8) | (vals[i] << 8));
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, be.data(), be.size() * 2u, nullptr);
        CGImageRef img = CGImageCreate(
            W, H, 16, 16, W * 2u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrder16Big) |
                static_cast<CGBitmapInfo>(kCGImageAlphaNone),
            dp, nullptr, false, kCGRenderingIntentDefault);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGDataProviderRelease(dp);
        CGColorSpaceRelease(cs);
        if (!ok) throw std::runtime_error("Failed to write 16-bit PNG: " + path);
    }
}

void write_npy_f32(const std::string& path, uint32_t W, uint32_t H, const std::vector<float>& vals) {
    fs::create_directories(fs::path(path).parent_path());
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': ("
                     + std::to_string(H) + ", " + std::to_string(W) + "), }";
    while ((10u + dict.size() + 1u) % 64u != 0u) dict.push_back(' ');
    dict.push_back('\n');
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    f.write(reinterpret_cast<const char*>(&hlen), 2);
    f.write(dict.data(), dict.size());
    f.write(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
}

void write_pfm_f32(const std::string& path, uint32_t W, uint32_t H, const std::vector<float>& vals) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream f(path, std::ios::binary);
    f << "Pf\n" << W << " " << H << "\n-1.0\n";
    for (uint32_t y = 0; y < H; ++y) {
        const size_t src_row = size_t(H - 1u - y) * W;
        f.write(reinterpret_cast<const char*>(vals.data() + src_row), size_t(W) * sizeof(float));
    }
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
    const std::array<float, 3> right = norm3(cross3({0, 1, 0}, fwd));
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

double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double compute_psnr_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double mse = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        mse += d * d;
    }
    mse /= double(a.size());
    return mse > 0.0 ? (-10.0 * std::log10(mse)) : 99.0;
}

void read_instantgs_ply(
    const std::string& path,
    std::vector<float>& xyz, std::vector<float>& dc, std::vector<float>& rest,
    std::vector<float>& op, std::vector<float>& sc, std::vector<float>& rot) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY: " + path);
    std::string line;
    size_t count = 0;
    while (std::getline(f, line)) {
        if (line.rfind("element vertex ", 0) == 0) count = std::stoull(line.substr(15));
        if (line == "end_header") break;
    }
    xyz.resize(count * 3); dc.resize(count * 3); rest.resize(count * 45);
    op.resize(count); sc.resize(count * 3); rot.resize(count * 4);
    for (size_t i = 0; i < count; ++i) {
        f.read(reinterpret_cast<char*>(xyz.data() + 3 * i), 12);
        f.read(reinterpret_cast<char*>(dc.data() + 3 * i), 12);
        f.read(reinterpret_cast<char*>(rest.data() + 45 * i), 180);
        f.read(reinterpret_cast<char*>(op.data() + i), 4);
        f.read(reinterpret_cast<char*>(sc.data() + 3 * i), 12);
        f.read(reinterpret_cast<char*>(rot.data() + 4 * i), 16);
    }
}

void test_1_mip_splatting_filter_fd_and_baked_ply(MetalContext& ctx) {
    const uint32_t P = 8, W = 48, H = 36;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> ud(-0.6f, 0.6f);
    std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4, 0.0f), op(P), dc(P * 3), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng) * 0.4f;
        sc[3 * i + 0] = std::log(0.08f + 0.04f * (i % 3));
        sc[3 * i + 1] = std::log(0.11f + 0.03f * (i % 2));
        sc[3 * i + 2] = std::log(0.09f + 0.02f * (i % 4));
        rot[4 * i + 0] = 0.9f; rot[4 * i + 1] = 0.1f * ud(rng); rot[4 * i + 2] = 0.1f * ud(rng); rot[4 * i + 3] = 0.1f * ud(rng);
        op[i] = 0.3f + 0.15f * float(i);
        dc[3 * i + 0] = ud(rng); dc[3 * i + 1] = ud(rng); dc[3 * i + 2] = ud(rng);
    }

    CameraParams c0 = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.55f);
    CameraParams c1 = make_lookat_cam({1.5f, 0.2f, -3.0f}, 0.55f);
    std::vector<CameraParams> cams{c0, c1};
    std::vector<uint32_t> ws{W, W}, hs{H, H};

    MetalRasterizer rast(ctx);
    rast.set_filter_2d_var(0.25f);
    GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    rast.compute_3d_filter(cams, ws, hs, 0.2f);
    check(rast.has_filter_3d(), "expected has_filter_3d=true");

    // 1a: CPU parity for compute_3d_smoothing_filter.
    double max_f3d_err = 0.0;
    const float* gpu_f3d = rast.filter_3d_var_buf().data_as<float>();
    for (uint32_t i = 0; i < P; ++i) {
        const float pxw = xyz[3 * i], pyw = xyz[3 * i + 1], pzw = xyz[3 * i + 2];
        float min_ps = 1e30f;
        for (const auto& cam : cams) {
            const float pz = cam.viewmatrix[2]*pxw + cam.viewmatrix[6]*pyw + cam.viewmatrix[10]*pzw + cam.viewmatrix[14];
            const float fx = float(W) / (2.0f * cam.tan_fovx);
            const float fy = float(H) / (2.0f * cam.tan_fovy);
            min_ps = std::min(min_ps, pz / std::max(fx, fy));
        }
        const float cpu_val = 0.2f * min_ps * min_ps;
        max_f3d_err = std::max(max_f3d_err, std::fabs(double(cpu_val) - double(gpu_f3d[i])));
    }
    check(max_f3d_err < 1.0e-6, "compute_3d_filter CPU parity mismatch");

    // Use a larger 3D filter variance for sensitive FD check.
    std::vector<float> big_f3d(P, 0.015f);
    rast.set_filter_3d_values(big_f3d.data(), P);

    // 1b: End-to-end FD with both 3D filter + 2D filter_2d_var=0.25.
    std::vector<float> target_f(size_t(W) * H * 3u);
    for (size_t i = 0; i < target_f.size(); ++i) target_f[i] = 0.2f + 0.6f * std::fabs(std::sin(double(i) * 0.13));
    MetalBuffer targ_buf = ctx.make_buffer(target_f.size() * sizeof(float));
    std::memcpy(targ_buf.data(), target_f.data(), target_f.size() * sizeof(float));
    LossConfig lc{0.0f, 0.0f, 1.0f, 1e-4f, 9e-4f};  // smooth L2 for clean FD

    MetalTrainer trainer(ctx, rast);
    MetalBuffer pred, dL, pg, gm, gs_g, gr, go, gd, grest;
    rast.forward_training(c0, W, H, {0, 0, 0}, 1.0f, pred);
    trainer.compute_loss(pred, targ_buf, W, H, lc, dL);
    rast.backward_render(W, H, {0, 0, 0}, dL, pg);
    rast.backward_preprocess(c0, W, H, 1.0f, pg, gm, gs_g, gr, go, gd, grest);

    auto eval_loss = [&]() {
        rast.forward_training(c0, W, H, {0, 0, 0}, 1.0f, pred);
        const float* p = pred.data_as<float>();
        double s = 0.0;
        for (size_t i = 0; i < target_f.size(); ++i) {
            const double d = double(p[i]) - double(target_f[i]);
            s += d * d;
        }
        return s / double(target_f.size());
    };
    const float eps = 1.0e-4f;
    auto check_group = [&](const char* name, MetalBuffer& param_buf, const MetalBuffer& grad_buf, uint32_t stride) {
        std::vector<double> an(P * stride), fd(P * stride);
        for (uint32_t k = 0; k < P * stride; ++k) an[k] = grad_buf.data_as<float>()[k];
        float* ptr = param_buf.data_as<float>();
        for (uint32_t k = 0; k < P * stride; ++k) {
            const float orig = ptr[k];
            ptr[k] = orig + eps;
            const double lp = eval_loss();
            ptr[k] = orig - eps;
            const double lm = eval_loss();
            ptr[k] = orig;
            fd[k] = (lp - lm) / (2.0 * eps);
        }
        const double cs = cosine_sim(an, fd);
        if (cs < 0.999) {
            size_t wi = 0; double we = 0.0;
            for (size_t k = 0; k < an.size(); ++k) {
                const double e = std::fabs(an[k] - fd[k]);
                if (e > we) { we = e; wi = k; }
            }
            std::fprintf(stderr, "Mip FD fail %s: cos=%.6f worst[%zu] an=%.6e fd=%.6e (g=%zu,c=%zu)\n",
                         name, cs, wi, an[wi], fd[wi], wi / stride, wi % stride);
        }
        return cs;
    };
    const double c_xyz = check_group("means3D", rast.means3D_buf(), gm, 3);
    const double c_sc  = check_group("scales", rast.scales_raw_buf(), gs_g, 3);
    const double c_rot = check_group("rotations", rast.rotations_buf(), gr, 4);
    const double c_op  = check_group("opacities", rast.opacities_buf(), go, 1);
    const double c_dc  = check_group("sh_dc", rast.sh_dc_buf(), gd, 3);
    check(c_xyz > 0.999 && c_sc > 0.999 && c_rot > 0.999 && c_op > 0.999 && c_dc > 0.999,
          "Mip-Splatting FD cosine below 0.999");

    // 1c: Baked PLY export reload parity at 2x zoom-in.
    const std::string ply_path = "/tmp/igs_wave6_mip_baked.ply";
    fs::remove(ply_path);
    CameraParams zoom_cam = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.275f);
    std::vector<float> img_mip, img_baked;
    rast.render_to_buffer(zoom_cam, W, H, {0, 0, 0}, 1.0f, img_mip);
    trainer.export_ply(ply_path);

    std::vector<float> bxyz, bdc, brest, bop, bsc, brot;
    read_instantgs_ply(ply_path, bxyz, bdc, brest, bop, bsc, brot);
    MetalRasterizer rast_b(ctx);
    rast_b.set_filter_2d_var(0.25f);
    GaussianScene gs_b{P, 0, 0.5f, bxyz.data(), bsc.data(), brot.data(), bop.data(), bdc.data(), nullptr, 0, brest.data()};
    rast_b.upload_gaussians(gs_b);
    check(!rast_b.has_filter_3d(), "baked reload should have has_filter_3d=false");
    rast_b.render_to_buffer(zoom_cam, W, H, {0, 0, 0}, 1.0f, img_baked);
    const double bake_psnr = compute_psnr_vec(img_mip, img_baked);
    fs::remove(ply_path);
    check(bake_psnr > 60.0, "baked 3D filter PLY reload PSNR below 60 dB");

    std::printf("  [PASS] Test 1 (Mip-Splatting 3D+2D FD & bake)   f3d_err=%.2e  cos=(%.5f,%.5f,%.5f,%.5f,%.5f)  bake=%.1f dB\n",
                max_f3d_err, c_xyz, c_sc, c_rot, c_op, c_dc, bake_psnr);
}

void test_2_depth_forward_fd_and_mask_leak(MetalContext& ctx) {
    const uint32_t P = 10, W = 40, H = 30;
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.28f)), rot(P * 4, 0.0f),
                       op(P, 0.4f), dc(P * 3, 0.3f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = (float(i % 5) - 2.0f) * 0.14f + 0.03f;
        xyz[3 * i + 1] = (i < 5 ? -0.10f : 0.10f) + 0.02f;
        xyz[3 * i + 2] = -0.5f + 0.12f * float(i);
        rot[4 * i + 0] = 1.0f;
        op[i] = 0.2f + 0.1f * float(i % 4);
    }
    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.55f);
    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 0, 1.0f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    MetalTrainer trainer(ctx, rast);
    MetalBuffer pred_rgb, pred_d, gt_d, dL_rgb, dL_d, pg, gdp, gm, gs_g, gr, go, gd, grest;

    auto render_depth = [&]() {
        rast.forward_training_prepare(cam, W, H, 1.0f, pred_rgb);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_forward_training_render_depth(enc, W, H, {0, 0, 0}, pred_rgb, pred_d);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    };
    render_depth();

    // 2a: CPU parity for single-Gaussian / multi-Gaussian expected depth.
    double max_d_err = 0.0;
    const size_t pixels = size_t(W) * H;
    const float* dp = pred_d.data_as<float>();
    const float* ft = rast.final_T_buf().data_as<float>();
    const auto* proj = rast.projected_buf().data_as<Mean2DConicOpacity>();
    for (uint32_t y = 0; y < H; y += 3) {
        for (uint32_t x = 0; x < W; x += 4) {
            // Sort by view-space depth front-to-back.
            std::vector<uint32_t> order(P);
            for (uint32_t i = 0; i < P; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return proj[a].depth < proj[b].depth;
            });
            float T = 1.0f, num = 0.0f;
            for (uint32_t gid : order) {
                const auto& g = proj[gid];
                const float dx = float(x) - g.x, dy = float(y) - g.y;
                const float op_exp = std::log2(std::min(g.opacity, 255.0f / 256.0f));
                const float power = op_exp - (g.conic_a * dx * dx + g.conic_c * dy * dy + 2.0f * g.conic_b * dx * dy);
                if (power < -8.0f) continue;
                const float a = std::min(255.0f / 256.0f, std::exp2(power));
                num += T * a * g.depth;
                T *= (1.0f - a);
                if (T <= 1.0f / 8192.0f) break;
            }
            const float w_acc = 1.0f - T;
            const float cpu_d = (w_acc > 1.0e-4f) ? (num / w_acc) : 0.0f;
            max_d_err = std::max(max_d_err, std::fabs(double(cpu_d) - double(dp[y * W + x])));
        }
    }
    check(max_d_err < 1.0e-4, "expected depth forward parity mismatch");

    // Build smooth non-constant synthetic GT depth target on interior pixels safely away from
    // the 1e-4 transmittance cutoff and strictly below Gaussian depths [3.0, 4.08].
    std::vector<float> gt_vals(pixels, 0.0f);
    for (uint32_t y = 12; y <= 18; ++y) {
        for (uint32_t x = 16; x <= 24; ++x) {
            gt_vals[size_t(y) * W + x] = 1.5f + 0.08f * float(x - 16) + 0.05f * float(y - 12);
        }
    }
    gt_d = ctx.make_buffer(pixels * sizeof(float));
    std::memcpy(gt_d.data(), gt_vals.data(), pixels * sizeof(float));
    dL_rgb = ctx.make_buffer(pixels * 3u * sizeof(float));
    std::memset(dL_rgb.data(), 0, pixels * 3u * sizeof(float));

    // 2b: End-to-end FD for all 4 depth loss modes.
    double min_cos = 1.0;
    const DepthMode modes[4] = {DepthMode::Inv, DepthMode::Metric, DepthMode::Pearson, DepthMode::PearsonDisp};
    for (DepthMode mode : modes) {
        DepthLossConfig dc_cfg{1.0f, mode, 0.05f};
        render_depth();
        trainer.compute_depth_loss(pred_d, gt_d, rast.final_T_buf(), W, H, dc_cfg, dL_d);
        {
            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            rast.encode_backward_render_depth(enc, W, H, {0, 0, 0}, dL_rgb, dL_d, pred_d, pg, gdp);
            rast.encode_backward_preprocess(enc, cam, W, H, 1.0f, pg, gm, gs_g, gr, go, gd, grest, &gdp);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
        }

        auto eval_dl = [&]() {
            render_depth();
            const float* dp_f = pred_d.data_as<float>();
            const float* ft_f = rast.final_T_buf().data_as<float>();
            std::vector<double> xs, ys;
            for (size_t p = 0; p < pixels; ++p) {
                if (!(gt_vals[p] > 0.0f) || (1.0f - ft_f[p]) <= 1.0e-4f) continue;
                const double d = double(dp_f[p]);
                const double x = (mode == DepthMode::PearsonDisp) ? (1.0 / std::max(d, 0.05)) : d;
                xs.push_back(x);
                ys.push_back(double(gt_vals[p]));
            }
            if (mode == DepthMode::Inv || mode == DepthMode::Metric) {
                if (xs.empty()) return 0.0;
                double s = 0.0;
                for (size_t i = 0; i < xs.size(); ++i) {
                    if (mode == DepthMode::Inv)
                        s += std::fabs((1.0 / std::max(xs[i], 0.05)) - (1.0 / std::max(ys[i], 0.05)));
                    else
                        s += std::fabs(xs[i] - ys[i]);
                }
                return s / double(xs.size());
            }
            if (xs.size() < 2) return 0.0;
            double mx = 0.0, my = 0.0;
            for (size_t i = 0; i < xs.size(); ++i) { mx += xs[i]; my += ys[i]; }
            mx /= double(xs.size()); my /= double(ys.size());
            double vx = 1e-8, vy = 1e-8, sxy = 0.0;
            for (size_t i = 0; i < xs.size(); ++i) {
                const double dx = xs[i] - mx, dy = ys[i] - my;
                vx += dx * dx; vy += dy * dy; sxy += dx * dy;
            }
            return 1.0 - (sxy / std::sqrt(vx * vy));
        };
        const float eps = 2.0e-4f;
        auto chk = [&](MetalBuffer& pbuf, const MetalBuffer& gbuf, uint32_t stride, const char* label) {
            std::vector<double> an(P * stride), fd(P * stride);
            for (uint32_t k = 0; k < P * stride; ++k) an[k] = gbuf.data_as<float>()[k];
            float* ptr = pbuf.data_as<float>();
            for (uint32_t k = 0; k < P * stride; ++k) {
                const float orig = ptr[k];
                ptr[k] = orig + eps;
                const double lp = eval_dl();
                ptr[k] = orig - eps;
                const double lm = eval_dl();
                ptr[k] = orig;
                fd[k] = (lp - lm) / (2.0 * eps);
            }
            const double cs = cosine_sim(an, fd);
            min_cos = std::min(min_cos, cs);
            if (!(cs > 0.999)) {
                std::fprintf(stderr, "Test 2b mode=%d param=%s cos=%.6f\n", int(mode), label, cs);
            }
        };
        chk(rast.means3D_buf(), gm, 3, "means3D");
        chk(rast.opacities_buf(), go, 1, "opacities");
    }
    check(min_cos > 0.999, "depth loss FD cosine below 0.999");

    // 2c: Masked depth zero-leakage check.
    std::vector<uint8_t> mask(pixels, 255u);
    for (uint32_t y = 0; y < H / 2; ++y)
        for (uint32_t x = 0; x < W; ++x)
            mask[y * W + x] = 0u;
    MetalBuffer m_buf = ctx.make_buffer(pixels);
    std::memcpy(m_buf.data(), mask.data(), pixels);
    MetalBuffer gt_corrupt = ctx.make_buffer(pixels * sizeof(float));
    std::memcpy(gt_corrupt.data(), gt_vals.data(), pixels * sizeof(float));
    for (size_t i = 0; i < pixels; ++i) {
        if (mask[i] == 0u) gt_corrupt.data_as<float>()[i] = (i & 1) ? 1000.0f : -5.0f;
    }
    double max_leak = 0.0;
    for (DepthMode mode : modes) {
        DepthLossConfig dc_cfg{1.0f, mode, 0.05f};
        MetalBuffer g0, g1;
        const float l0 = trainer.compute_depth_loss(pred_d, gt_d, rast.final_T_buf(), W, H, dc_cfg, g0, &m_buf);
        const float l1 = trainer.compute_depth_loss(pred_d, gt_corrupt, rast.final_T_buf(), W, H, dc_cfg, g1, &m_buf);
        max_leak = std::max(max_leak, std::fabs(double(l0) - double(l1)));
        for (size_t i = 0; i < pixels; ++i) {
            if (mask[i] == 0u) max_leak = std::max(max_leak, std::fabs(double(g0.data_as<float>()[i])));
            max_leak = std::max(max_leak, std::fabs(double(g0.data_as<float>()[i]) - double(g1.data_as<float>()[i])));
        }
    }
    (void)ft;
    check(max_leak == 0.0, "masked depth loss leaked ignored pixels");
    std::printf("  [PASS] Test 2 (Depth fwd + 4-mode FD + mask)    d_err=%.2e  min_cos=%.5f  leak=%.2e\n",
                max_d_err, min_cos, max_leak);
}

void test_3_depth_supervised_convergence(MetalContext& ctx) {
    const uint32_t P = 16, W = 48, H = 36;
    CameraParams c0 = make_lookat_cam({0.0f, 0.0f, -3.0f}, 0.55f);
    CameraParams c1 = make_lookat_cam({0.8f, 0.0f, -3.0f}, 0.55f);
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.28f)), rot(P * 4, 0.0f),
                       op(P, 2.5f), dc(P * 3, 0.2f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = (float(i % 4) - 1.5f) * 0.4f;
        xyz[3 * i + 1] = (float(i / 4) - 1.5f) * 0.4f;
        xyz[3 * i + 2] = 0.0f;  // GT plane at world z=0 -> distance 3.0 from c0
        rot[4 * i + 0] = 1.0f;
    }

    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    // Capture GT RGB + depth at z=0 plane (depth=3.0 from c0).
    std::vector<float> img0, img1;
    rast.render_to_buffer(c0, W, H, {0, 0, 0}, 1.0f, img0);
    rast.render_to_buffer(c1, W, H, {0, 0, 0}, 1.0f, img1);
    MetalBuffer rgb0 = ctx.make_buffer(img0.size() * 4), rgb1 = ctx.make_buffer(img1.size() * 4);
    std::memcpy(rgb0.data(), img0.data(), img0.size() * 4);
    std::memcpy(rgb1.data(), img1.data(), img1.size() * 4);

    MetalBuffer p_tmp, d0, d1;
    auto capture_d = [&](const CameraParams& c, MetalBuffer& out_d) {
        rast.forward_training_prepare(c, W, H, 1.0f, p_tmp);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_forward_training_render_depth(enc, W, H, {0, 0, 0}, p_tmp, out_d);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    };
    capture_d(c0, d0);
    capture_d(c1, d1);

    // Perturb Gaussians to wrong depth z=+1.2 (distance 4.2 from c0).
    for (uint32_t i = 0; i < P; ++i) xyz[3 * i + 2] = 1.2f;
    rast.upload_gaussians(gs);

    MetalTrainer tr(ctx, rast);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    ac.lr_xyz = 0.05f; ac.lr_scales = 0.0f; ac.lr_rotations = 0.0f; ac.lr_opacities = 0.0f;
    ac.lr_sh_dc = 0.0f; ac.lr_sh_rest = 0.0f;
    float l0 = 0.0f, l1 = 0.0f;
    for (int it = 0; it < 120; ++it) {
        const bool u0 = (it % 2 == 0);
        std::vector<CameraParams> cs{u0 ? c0 : c1};
        std::vector<const MetalBuffer*> ts{u0 ? &rgb0 : &rgb1};
        std::vector<const MetalBuffer*> ds{u0 ? &d0 : &d1};
        std::vector<uint32_t> ws{W}, hs{H};
        BatchOptions bo{};
        bo.depths = &ds;
        bo.depth_cfg = {0.5f, DepthMode::Metric, 0.05f};
        auto r = tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        if (it == 0) l0 = r.loss;
        l1 = r.loss;
    }
    double mean_dist = 0.0;
    for (uint32_t i = 0; i < P; ++i) mean_dist += (double(rast.means3D_buf().data_as<float>()[3 * i + 2]) + 3.0);
    mean_dist /= double(P);
    check(std::fabs(mean_dist - 3.0) < 0.08, "depth supervision failed to pull plane from 4.2 to 3.0");
    std::printf("  [PASS] Test 3 (Depth 2-view convergence)        z=4.20->%.3f  loss=%.4f->%.4f\n",
                mean_dist, l0, l1);
}

void test_4_depth_loader_formats_and_lru(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_wave6_dload";
    fs::remove_all(dir);
    fs::create_directories(dir + "/images");
    fs::create_directories(dir + "/depths");

    const uint32_t W = 64, H = 48;
    std::vector<uint8_t> rgb(size_t(W) * H * 3u, 128u);
    std::vector<uint16_t> d_png(size_t(W) * H);
    std::vector<float> d_npy(size_t(W) * H);
    std::vector<float> d_pfm(size_t(W) * H);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            // Sharp step edge at x=32 (1.0m vs 10.0m).
            const float val = (x < 32u) ? 1.0f : 10.0f;
            d_png[p] = static_cast<uint16_t>(val * 1000.0f);
            d_npy[p] = val;
            d_pfm[p] = val;
        }
    }
    write_png_rgb(dir + "/images/0000.png", W, H, rgb);
    write_png_rgb(dir + "/images/0001.png", W, H, rgb);
    write_png_rgb(dir + "/images/0002.png", W, H, rgb);
    write_png_gray16_be(dir + "/depths/0000.png", W, H, d_png);
    write_npy_f32(dir + "/depths/0001.npy", W, H, d_npy);
    write_pfm_f32(dir + "/depths/0002.pfm", W, H, d_pfm);

    {
        std::ofstream jf(dir + "/transforms.json");
        jf << "{\n\"w\":64,\"h\":48,\"fl_x\":40,\"fl_y\":40,\"cx\":31.5,\"cy\":23.5,\"frames\":[\n"
           << "{\"file_path\":\"images/0000.png\",\"depth_file_path\":\"depths/0000.png\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]},\n"
           << "{\"file_path\":\"images/0001.png\",\"depth_file_path\":\"depths/0001.npy\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2.2],[0,0,0,1]]},\n"
           << "{\"file_path\":\"images/0002.png\",\"depth_file_path\":\"depths/0002.pfm\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2.4],[0,0,0,1]]}\n"
           << "]}\n";
    }

    SceneLoadOptions opts{};
    opts.resolution = 2;  // 32x24 discontinuity-safe downscale
    auto sc = load_scene(ctx, dir, opts);
    check(sc.depth_view_count == 3, "expected 3 depth views");
    for (int i = 0; i < 3; ++i) {
        const auto& v = sc.train_views[i];
        const float* d = v.depth_f32.data_as<float>();
        check(std::fabs(d[12 * 32 + 5] - 1.0f) < 1e-3f, "left depth should be 1.0m");
        check(std::fabs(d[12 * 32 + 26] - 10.0f) < 1e-3f, "right depth should be 10.0m");
        // Verify no blended midpoint (e.g. 5.5m) anywhere near the step edge.
        for (size_t p = 0; p < size_t(v.width) * v.height; ++p) {
            check(d[p] == 0.0f || std::fabs(d[p] - 1.0f) < 1e-3f || std::fabs(d[p] - 10.0f) < 1e-3f,
                  "depth step edge was improperly blended during downscale");
        }
        // Check half mip is also discontinuity-safe.
        const float* dh = v.depth_f32_half.data_as<float>();
        for (size_t p = 0; p < size_t(v.width_half) * v.height_half; ++p) {
            check(dh[p] == 0.0f || std::fabs(dh[p] - 1.0f) < 1e-3f || std::fabs(dh[p] - 10.0f) < 1e-3f,
                  "depth step edge was improperly blended in half mip");
        }
    }

    // LRU streaming parity with image_cache_mb = 1.
    SceneLoadOptions opts_lru = opts;
    opts_lru.image_cache_mb = 1;
    auto sc_lru = load_scene(ctx, dir, opts_lru);
    ViewImageCache cache(1ull * 1024ull * 1024ull);
    for (size_t i = 0; i < 3; ++i) {
        check(!sc_lru.train_views[i].depth_f32.valid(), "expected depth released during streaming load");
        auto h = cache.acquire_full_res(ctx, sc_lru.train_views[i]);
        check(h.depth && h.depth->valid(), "LRU handle missing depth buffer");
        check(std::memcmp(h.depth->data(), sc.train_views[i].depth_f32.data(), h.depth->size_bytes()) == 0,
              "LRU depth buffer mismatch");
    }

    // OPENCV pincushion undistortion border invalidation.
    {
        std::ofstream jf(dir + "/transforms_undist.json");
        jf << "{\n\"w\":64,\"h\":48,\"fl_x\":40,\"fl_y\":40,\"cx\":31.5,\"cy\":23.5,"
           << "\"camera_model\":\"OPENCV\",\"k1\":0.25,\"k2\":-0.05,\"p1\":0.01,\"p2\":-0.01,\"frames\":[\n"
           << "{\"file_path\":\"images/0000.png\",\"depth_file_path\":\"depths/0000.png\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n"
           << "]}\n";
    }
    auto sc_u = load_scene(ctx, dir + "/transforms_undist.json");
    const float* du = sc_u.train_views[0].depth_f32.data_as<float>();
    check(du[0] == 0.0f && du[47 * 64 + 63] == 0.0f, "OOB undistorted corner depth must be 0.0");

    fs::remove_all(dir);
    std::printf("  [PASS] Test 4 (Depth PNG16/NPY/PFM + LRU + OOB)   formats=3  edge_clean=yes\n");
}

void test_5_async_pipeline_parity_and_bench(MetalContext& ctx) {
    // 5a: Parity between sync and async B=1 over mixed resolutions & LRU cache eviction.
    const std::string dir = "/tmp/igs_wave6_async";
    fs::remove_all(dir);
    fs::create_directories(dir + "/images");
    const uint32_t W = 64, H = 48;
    std::mt19937 rng(77);
    {
        std::ofstream jf(dir + "/transforms.json");
        jf << "{\n\"w\":64,\"h\":48,\"fl_x\":40,\"fl_y\":40,\"cx\":31.5,\"cy\":23.5,\"frames\":[\n";
        for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> rgb(size_t(W) * H * 3u);
            for (size_t p = 0; p < rgb.size(); ++p) rgb[p] = static_cast<uint8_t>((p * 3 + i * 51) & 255);
            const std::string nm = "000" + std::to_string(i) + ".png";
            write_png_rgb(dir + "/images/" + nm, W, H, rgb);
            jf << "{\"file_path\":\"images/" << nm << "\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,"
               << (2.5 + 0.1 * i) << "],[0,0,0,1]]}" << (i < 3 ? "," : "") << "\n";
        }
        jf << "]}\n";
    }
    SceneLoadOptions lo{}; lo.image_cache_mb = 1;
    auto scene = load_scene(ctx, dir, lo);

    const uint32_t P = 32;
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.25f)), rot(P * 4, 0.0f),
                       op(P, 1.0f), dc(P * 3, 0.0f), rest(P * 45, 0.0f);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng) * 0.3f;
        rot[4 * i + 0] = 1.0f;
    }

    auto run_mode = [&](bool async_en, float& out_loss, std::vector<float>& out_xyz) {
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        ViewImageCache cache(1ull * 1024ull * 1024ull);
        LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
        AdamConfig ac{}; ac.lr_xyz = 0.004f; ac.lr_sh_dc = 0.01f;
        for (int it = 0; it < 20; ++it) {
            const auto& v = scene.train_views[it % 4];
            auto h = cache.acquire_full_res(ctx, v);
            std::vector<CameraParams> cs{v.camera};
            std::vector<const MetalBuffer*> ts{h.img};
            std::vector<uint32_t> ws{v.width}, hs{v.height};
            BatchOptions bo{};
            bo.async_pipeline = async_en;
            if (async_en) bo.pinned_handles.push_back(std::move(h));
            tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        }
        tr.flush_async();
        out_loss = tr.last_completed_loss();
        out_xyz.assign(rast.means3D_buf().data_as<float>(), rast.means3D_buf().data_as<float>() + P * 3);
    };

    float l_sync = 0.0f, l_async = 0.0f;
    std::vector<float> xyz_sync, xyz_async;
    run_mode(false, l_sync, xyz_sync);
    run_mode(true, l_async, xyz_async);
    double max_p_diff = 0.0;
    for (size_t i = 0; i < xyz_sync.size(); ++i)
        max_p_diff = std::max(max_p_diff, std::fabs(double(xyz_sync[i]) - double(xyz_async[i])));
    const double l_diff = std::fabs(double(l_sync) - double(l_async));
    check(l_diff < 1.0e-5 && max_p_diff < 1.0e-5, "async B=1 pipeline diverged from sync");
    fs::remove_all(dir);

    // 5b: Throughput benchmark P=50000 @ 640x480 (100 iters).
    const uint32_t BP = 50000, BW = 640, BH = 480;
    std::vector<float> bxyz(BP * 3), bsc(BP * 3, std::log(0.03f)), brot(BP * 4, 0.0f),
                       bop(BP, 0.5f), bdc(BP * 3, 0.0f), brest(BP * 45, 0.0f);
    std::uniform_real_distribution<float> bud(-1.2f, 1.2f);
    for (uint32_t i = 0; i < BP; ++i) {
        bxyz[3 * i + 0] = bud(rng); bxyz[3 * i + 1] = bud(rng); bxyz[3 * i + 2] = bud(rng);
        brot[4 * i + 0] = 1.0f;
    }
    MetalBuffer btarg = ctx.make_buffer(size_t(BW) * BH * 3u);
    std::memset(btarg.data(), 128, btarg.size_bytes());
    CameraParams bcam = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.55f);

    auto bench = [&](bool async_en) {
        MetalRasterizer rast(ctx);
        GaussianScene gs{BP, 3, 0.25f, bxyz.data(), bsc.data(), brot.data(), bop.data(), bdc.data(), nullptr, 0, brest.data()};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
        AdamConfig ac{};
        std::vector<CameraParams> cs{bcam};
        std::vector<const MetalBuffer*> ts{&btarg};
        std::vector<uint32_t> ws{BW}, hs{BH};
        BatchOptions bo{}; bo.async_pipeline = async_en;
        for (int w = 0; w < 5; ++w) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        tr.flush_async();
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 100; ++it) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        tr.flush_async();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 100.0 / (ms / 1000.0);
    };
    const double sync_ips = bench(false);
    const double async_ips = bench(true);
    std::printf("  [PASS] Test 5 (Async B=1 parity & bench)        l_diff=%.2e  p_diff=%.2e  sync=%.1f  async=%.1f it/s\n",
                l_diff, max_p_diff, sync_ips, async_ips);
}

void test_6_codex_regressions(MetalContext& ctx) {
    // 6a: Empty depth view resets final_T to 1.0f after an occupied view so depth loss stays zero.
    const uint32_t W = 32, H = 24;
    const size_t pixels = size_t(W) * H;
    const float xyz[3] = {0.0f, 0.0f, 0.0f};
    const float sc[3] = {std::log(0.4f), std::log(0.4f), std::log(0.4f)};
    const float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float op[1] = {3.0f};
    const float dc[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> rest(45, 0.0f);
    MetalRasterizer rast(ctx);
    GaussianScene gs{1, 0, 1.0f, xyz, sc, rot, op, dc, nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    MetalBuffer pred_rgb, pred_d, gt_d, dL_d;
    gt_d = ctx.make_buffer(pixels * sizeof(float));
    std::fill_n(gt_d.data_as<float>(), pixels, 2.5f);

    CameraParams cam_occ = make_lookat_cam({0.0f, 0.0f, -3.0f}, 0.55f);
    CameraParams cam_empty = make_lookat_cam({0.0f, 0.0f, 3.0f}, 0.55f);
    cam_empty.viewmatrix[2] = -cam_empty.viewmatrix[2];
    cam_empty.viewmatrix[6] = -cam_empty.viewmatrix[6];
    cam_empty.viewmatrix[10] = -cam_empty.viewmatrix[10];
    // Move camera behind origin looking away so zero pairs are generated.
    CameraParams cam_away = make_lookat_cam({0.0f, 0.0f, -3.0f}, 0.55f);
    cam_away.viewmatrix[14] = -5.0f;  // push single Gaussian to z = -5 behind camera

    auto render_d = [&](const CameraParams& c) {
        rast.forward_training_prepare(c, W, H, 1.0f, pred_rgb);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_forward_training_render_depth(enc, W, H, {0, 0, 0}, pred_rgb, pred_d);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    };
    render_d(cam_occ);
    bool had_occ = false;
    for (size_t i = 0; i < pixels; ++i) if (1.0f - rast.final_T_buf().data_as<float>()[i] > 0.1f) had_occ = true;
    check(had_occ, "expected occupied view to have transmittance < 0.9");

    render_d(cam_away);
    float min_t = 1.0f;
    for (size_t i = 0; i < pixels; ++i) min_t = std::min(min_t, rast.final_T_buf().data_as<float>()[i]);
    check(min_t == 1.0f, "empty depth view did not reset final_T to 1.0f");

    MetalTrainer tr(ctx, rast);
    const float empty_dl = tr.compute_depth_loss(
        pred_d, gt_d, rast.final_T_buf(), W, H, DepthLossConfig{1.0f, DepthMode::Metric, 0.05f}, dL_d);
    check(empty_dl == 0.0f, "empty depth view produced non-zero depth loss");
    (void)cam_empty;

    // 6b: Multi-view batch (B=2) updates last_completed_loss/psnr.
    MetalBuffer targ = ctx.make_buffer(pixels * 3u * sizeof(float));
    std::fill_n(targ.data_as<float>(), pixels * 3u, 0.25f);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    std::vector<CameraParams> cams{cam_occ, cam_occ};
    std::vector<const MetalBuffer*> targs{&targ, &targ};
    std::vector<uint32_t> ws{W, W}, hs{H, H};
    BatchOptions bo{};
    const auto res = tr.train_batch_step_ex(cams, targs, ws, hs, {0, 0, 0}, lc, ac, bo);
    check(res.loss > 0.0f, "expected positive multi-view loss");
    check(std::fabs(tr.last_completed_loss() - res.loss) < 1e-6f, "multi-view batch did not update last_completed_loss");
    check(std::fabs(tr.last_completed_psnr() - res.psnr) < 1e-4f, "multi-view batch did not update last_completed_psnr");
    std::printf("  [PASS] Test 6 (Codex regressions: emptyT, B>1)    empty_T=%.1f  dl=%.2f  b2_loss=%.4f\n",
                min_t, empty_dl, tr.last_completed_loss());
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("InstantGS Metal Wave 6 Test Suite on %s\n\n", ctx.device_name().c_str());
        test_1_mip_splatting_filter_fd_and_baked_ply(ctx);
        test_2_depth_forward_fd_and_mask_leak(ctx);
        test_3_depth_supervised_convergence(ctx);
        test_4_depth_loader_formats_and_lru(ctx);
        test_5_async_pipeline_parity_and_bench(ctx);
        test_6_codex_regressions(ctx);
        std::printf("\nALL WAVE 6 TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}