#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/live_train_session.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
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

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

CameraParams make_lookat_cam(const std::array<float, 3>& eye, float tan_fov) {
    CameraParams c{};
    const float len = std::sqrt(eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]);
    const float fz[3] = {-eye[0] / len, -eye[1] / len, -eye[2] / len};
    float up[3] = {0.0f, 1.0f, 0.0f};
    if (std::fabs(fz[1]) > 0.9f) { up[0] = 0.0f; up[1] = 0.0f; up[2] = 1.0f; }
    // right = cross(up, fz)
    float rx[3] = {up[1] * fz[2] - up[2] * fz[1], up[2] * fz[0] - up[0] * fz[2], up[0] * fz[1] - up[1] * fz[0]};
    const float rlen = std::sqrt(rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]);
    for (int k = 0; k < 3; ++k) rx[k] /= rlen;
    const float uy[3] = {fz[1] * rx[2] - fz[2] * rx[1], fz[2] * rx[0] - fz[0] * rx[2], fz[0] * rx[1] - fz[1] * rx[0]};

    // world_view_transform = W2C^T row-major
    c.viewmatrix[0] = rx[0];  c.viewmatrix[1] = uy[0];  c.viewmatrix[2] = fz[0];  c.viewmatrix[3] = 0.0f;
    c.viewmatrix[4] = rx[1];  c.viewmatrix[5] = uy[1];  c.viewmatrix[6] = fz[1];  c.viewmatrix[7] = 0.0f;
    c.viewmatrix[8] = rx[2];  c.viewmatrix[9] = uy[2];  c.viewmatrix[10] = fz[2]; c.viewmatrix[11] = 0.0f;
    c.viewmatrix[12] = -(rx[0] * eye[0] + rx[1] * eye[1] + rx[2] * eye[2]);
    c.viewmatrix[13] = -(uy[0] * eye[0] + uy[1] * eye[1] + uy[2] * eye[2]);
    c.viewmatrix[14] = -(fz[0] * eye[0] + fz[1] * eye[1] + fz[2] * eye[2]);
    c.viewmatrix[15] = 1.0f;
    c.campos[0] = eye[0]; c.campos[1] = eye[1]; c.campos[2] = eye[2];
    c.tan_fovx = tan_fov;
    c.tan_fovy = tan_fov;
    return c;
}

void write_png_rgb(const fs::path& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgba) {
    @autoreleasepool {
        fs::create_directories(path.parent_path());
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(
            const_cast<uint8_t*>(rgba.data()), W, H, 8, size_t(W) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGImageRef img = CGBitmapContextCreateImage(gc);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.string().c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGContextRelease(gc);
        CGColorSpaceRelease(cs);
    }
}

void write_colmap_fixture(const fs::path& root, uint32_t cam_w, uint32_t cam_h, uint32_t img_w, uint32_t img_h, int n_views) {
    fs::create_directories(root / "sparse" / "0");
    fs::create_directories(root / "images");

    // cameras.txt: SIMPLE_PINHOLE
    {
        std::ofstream f(root / "sparse" / "0" / "cameras.txt");
        const double fl = double(cam_w) * 1.1;
        f << "1 SIMPLE_PINHOLE " << cam_w << " " << cam_h << " " << fl << " " << (cam_w * 0.5) << " " << (cam_h * 0.5) << "\n";
    }
    // images.txt
    {
        std::ofstream f(root / "sparse" / "0" / "images.txt");
        for (int i = 0; i < n_views; ++i) {
            const double ang = 2.0 * M_PI * double(i) / double(n_views);
            const double radius = 2.5;
            const double cx = radius * std::sin(ang);
            const double cz = -radius * std::cos(ang);
            // W2C rotation looking toward origin around Y: Ry(-ang)
            const double ha = -ang * 0.5;
            const double qw = std::cos(ha), qy = std::sin(ha);
            // t = -R * C
            const double c = std::cos(-ang), s = std::sin(-ang);
            const double tx = -(c * cx + s * cz);
            const double tz = -(-s * cx + c * cz);
            char name[32];
            std::snprintf(name, sizeof(name), "view_%03d.png", i);
            f << (i + 1) << " " << qw << " 0 " << qy << " 0 " << tx << " 0 " << tz << " 1 " << name << "\n\n";

            std::vector<uint8_t> rgba(size_t(img_w) * img_h * 4u, 255u);
            for (uint32_t y = 0; y < img_h; ++y) {
                for (uint32_t x = 0; x < img_w; ++x) {
                    const float dx = (float(x) - float(img_w) * 0.5f) / float(img_w);
                    const float dy = (float(y) - float(img_h) * 0.5f) / float(img_h);
                    const bool inside = (dx * dx + dy * dy < 0.08f);
                    const size_t p = (size_t(y) * img_w + x) * 4u;
                    rgba[p + 0] = inside ? uint8_t(210) : uint8_t(20 + (i * 15) % 40);
                    rgba[p + 1] = inside ? uint8_t(90) : uint8_t(25);
                    rgba[p + 2] = inside ? uint8_t(60) : uint8_t(35);
                    rgba[p + 3] = 255u;
                }
            }
            write_png_rgb(root / "images" / name, img_w, img_h, rgba);
        }
    }
    // points3D.txt
    {
        std::ofstream f(root / "sparse" / "0" / "points3D.txt");
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-0.4f, 0.4f);
        for (int i = 0; i < 64; ++i) {
            f << (i + 1) << " " << u(rng) << " " << u(rng) << " " << u(rng) << " 210 90 60 0.5\n";
        }
    }
}

void test_ssim11_loss_and_grads(MetalContext& ctx) {
    std::printf("[1/5] Testing separable 11x11 Gaussian D-SSIM (forward parity + central FD grads)...\n");
    const uint32_t W = 40, H = 28, C = 3;
    const size_t plane = size_t(W) * H;
    const size_t N = plane * C;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(0.15f, 0.85f);

    std::vector<float> pred(N), target_f(N);
    std::vector<uint8_t> target_u8(N), mask(plane, 255u);
    uint32_t valid_px = 0;
    for (size_t i = 0; i < N; ++i) {
        pred[i] = dist(rng);
        const uint8_t q = static_cast<uint8_t>(std::clamp(std::lround(dist(rng) * 255.0f), 25l, 230l));
        target_u8[i] = q;
        target_f[i] = float(q) / 255.0f;
        if (std::fabs(pred[i] - target_f[i]) < 0.04f) {
            pred[i] = (target_f[i] > 0.5f) ? target_f[i] - 0.12f : target_f[i] + 0.12f;
        }
    }
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            // Punch out a border corner + interior hole to stress normalized masked 11x11 boundaries.
            const bool hole = (x >= 12 && x < 18 && y >= 8 && y < 14) || (x < 3 && y < 3);
            mask[size_t(y) * W + x] = hole ? 0u : 255u;
            if (!hole) ++valid_px;
        }
    }

    MetalRasterizer rast(ctx);
    MetalTrainer tr(ctx, rast);
    MetalBuffer pred_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer targ_f_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer targ_u_buf = ctx.make_buffer(N);
    MetalBuffer mask_buf = ctx.make_buffer(plane);
    MetalBuffer grad_buf = ctx.make_buffer(N * sizeof(float));
    pred_buf.upload(ctx.mtl_device(), pred.data(), N * sizeof(float));
    targ_f_buf.upload(ctx.mtl_device(), target_f.data(), N * sizeof(float));
    targ_u_buf.upload(ctx.mtl_device(), target_u8.data(), N);
    mask_buf.upload(ctx.mtl_device(), mask.data(), plane);

    LossConfig lc{0.8f, 0.2f, 0.05f, 1e-4f, 9e-4f, true};

    auto run_case = [&](const char* label, const MetalBuffer& targ, const MetalBuffer* mptr, uint32_t vp) {
        const float base_loss = tr.compute_loss(pred_buf, targ, W, H, lc, grad_buf, nullptr, mptr, vp);
        // Check forward SSIM parity against eval_ssim_11x11 (pure DSSIM loss).
        LossConfig lc_ssim_only{0.0f, 1.0f, 0.0f, 1e-4f, 9e-4f, true};
        MetalBuffer tmp_g;
        const float dssim = tr.compute_loss(pred_buf, targ, W, H, lc_ssim_only, tmp_g, nullptr, mptr, vp);
        float eval_psnr = 0.0f, eval_ssim = 0.0f;
        tr.eval_psnr_ssim(pred_buf, targ, W, H, eval_psnr, eval_ssim, mptr, vp);
        const float fwd_err = std::fabs((1.0f - dssim) - eval_ssim);
        check(fwd_err < 1.0e-5f, std::string(label) + " forward SSIM mismatch: " + std::to_string(fwd_err));

        // Central finite differences across corners, edges, mask boundary & interior.
        std::vector<float> ana, num;
        std::vector<size_t> idxs;
        const uint32_t xs[] = {0, 1, 5, 11, 12, 18, 25, 34, 39};
        const uint32_t ys[] = {0, 1, 7, 8, 13, 14, 20, 27};
        for (uint32_t y : ys) {
            for (uint32_t x : xs) {
                const uint32_t c = (x + y) % C;
                idxs.push_back(size_t(c) * plane + size_t(y) * W + x);
            }
        }
        const float* gptr = grad_buf.data_as<float>();
        const float eps = 5.0e-3f;
        for (size_t idx : idxs) {
            const size_t p_local = idx % plane;
            if (mptr && mask[p_local] == 0u) {
                check(gptr[idx] == 0.0f, std::string(label) + " masked-out pixel has nonzero grad");
                continue;
            }
            const float orig = pred[idx];
            pred_buf.data_as<float>()[idx] = orig + eps;
            const float lp = tr.compute_loss(pred_buf, targ, W, H, lc, tmp_g, nullptr, mptr, vp);
            pred_buf.data_as<float>()[idx] = orig - eps;
            const float lm = tr.compute_loss(pred_buf, targ, W, H, lc, tmp_g, nullptr, mptr, vp);
            pred_buf.data_as<float>()[idx] = orig;
            ana.push_back(gptr[idx]);
            num.push_back((lp - lm) / (2.0f * eps));
        }
        // Double-precision CPU reference gradient for exact verification (free of FP32 atomic rounding).
        static constexpr double kW11[11] = {
            0.001028380084, 0.007598758135, 0.036000772128, 0.109360689510,
            0.213005537711, 0.266011724862, 0.213005537711, 0.109360689510,
            0.036000772128, 0.007598758135, 0.001028380084,
        };
        const double inv_cnt = mptr ? (1.0 / (3.0 * double(vp))) : (1.0 / double(N));
        double max_ref_err = 0.0, ref_num2 = 0.0, ref_den2 = 0.0;
        for (size_t c = 0; c < C; ++c) {
            std::vector<double> dmu(plane, 0.0), ds11(plane, 0.0), ds12(plane, 0.0);
            for (int y = 0; y < int(H); ++y) {
                for (int x = 0; x < int(W); ++x) {
                    const size_t pl = size_t(y) * W + x;
                    if (mptr && mask[pl] == 0u) continue;
                    double sw = 0, mu1 = 0, mu2 = 0, s11 = 0, s22 = 0, s12 = 0;
                    for (int dy = -5; dy <= 5; ++dy) {
                        const int yy = y + dy;
                        if (yy < 0 || yy >= int(H)) continue;
                        for (int dx = -5; dx <= 5; ++dx) {
                            const int xx = x + dx;
                            if (xx < 0 || xx >= int(W)) continue;
                            const size_t q = size_t(yy) * W + xx;
                            if (mptr && mask[q] == 0u) continue;
                            const double w = kW11[dy + 5] * kW11[dx + 5];
                            const double p = pred[c * plane + q];
                            const double t = target_f[c * plane + q];
                            sw += w; mu1 += w * p; mu2 += w * t;
                            s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
                        }
                    }
                    const double iw = mptr ? (1.0 / std::max(sw, 1e-8)) : 1.0;
                    mu1 *= iw; mu2 *= iw; s11 *= iw; s22 *= iw; s12 *= iw;
                    const double sig1 = s11 - mu1 * mu1, sig2 = s22 - mu2 * mu2, sig12 = s12 - mu1 * mu2;
                    const double Cv = 2.0 * mu1 * mu2 + lc.C1, Dv = 2.0 * sig12 + lc.C2;
                    const double Av = mu1 * mu1 + mu2 * mu2 + lc.C1, Bv = sig1 + sig2 + lc.C2;
                    const double iab = 1.0 / (Av * Bv), cdab2 = (Cv * Dv) * iab * iab;
                    ds11[pl] = (-cdab2 * Av) * iw;
                    ds12[pl] = (2.0 * Cv * iab) * iw;
                    dmu[pl] = (2.0 * mu2 * (Dv - Cv) * iab + 2.0 * mu1 * (Av - Bv) * cdab2) * iw;
                }
            }
            for (int y = 0; y < int(H); ++y) {
                for (int x = 0; x < int(W); ++x) {
                    const size_t pl = size_t(y) * W + x;
                    const size_t idx = c * plane + pl;
                    double ref_g = 0.0;
                    if (!mptr || mask[pl] != 0u) {
                        double fm = 0, f11 = 0, f12 = 0;
                        for (int dy = -5; dy <= 5; ++dy) {
                            const int yy = y + dy;
                            if (yy < 0 || yy >= int(H)) continue;
                            for (int dx = -5; dx <= 5; ++dx) {
                                const int xx = x + dx;
                                if (xx < 0 || xx >= int(W)) continue;
                                const size_t q = size_t(yy) * W + xx;
                                const double w = kW11[dy + 5] * kW11[dx + 5];
                                fm += w * dmu[q]; f11 += w * ds11[q]; f12 += w * ds12[q];
                            }
                        }
                        const double p = pred[idx], t = target_f[idx], d = p - t;
                        const double sgn = (d > 0.0 ? 1.0 : 0.0) - (d < 0.0 ? 1.0 : 0.0);
                        ref_g = inv_cnt * (lc.lambda_l1 * sgn - lc.lambda_dssim * (fm + 2.0 * p * f11 + t * f12) + 2.0 * lc.lambda_l2 * d);
                    }
                    const double err = std::fabs(double(gptr[idx]) - ref_g);
                    max_ref_err = std::max(max_ref_err, err);
                    ref_num2 += err * err;
                    ref_den2 += ref_g * ref_g;
                }
            }
        }
        const double ref_rel = std::sqrt(ref_num2 / std::max(1e-24, ref_den2));
        double dot = 0.0, na = 0.0, nn = 0.0, num_err2 = 0.0;
        for (size_t i = 0; i < ana.size(); ++i) {
            dot += double(ana[i]) * double(num[i]);
            na += double(ana[i]) * double(ana[i]);
            nn += double(num[i]) * double(num[i]);
            const double d = double(ana[i]) - double(num[i]);
            num_err2 += d * d;
        }
        const double cos_sim = dot / std::max(1.0e-18, std::sqrt(na * nn));
        const double rel_err = std::sqrt(num_err2 / std::max(1.0e-18, nn));
        std::printf("  %-18s base=%.5f  fwd_err=%.2e  ref_rel=%.2e  fd_cos=%.6f  fd_rel=%.2e\n",
                    label, base_loss, fwd_err, ref_rel, cos_sim, rel_err);
        // Allow 2.5e-4 for FP16 intermediate ssim_dm_ scratch buffer quantization.
        check(ref_rel < 2.5e-4, std::string(label) + " CPU ref relative error too high: " + std::to_string(ref_rel));
        check(cos_sim > 0.999, std::string(label) + " cosine similarity too low: " + std::to_string(cos_sim));
        check(rel_err < 2.0e-2, std::string(label) + " relative error too high: " + std::to_string(rel_err));
    };

    run_case("fp32 unmasked", targ_f_buf, nullptr, 0u);
    run_case("u8   unmasked", targ_u_buf, nullptr, 0u);
    run_case("fp32 masked",   targ_f_buf, &mask_buf, valid_px);
    run_case("u8   masked",   targ_u_buf, &mask_buf, valid_px);
}

void test_schedule_and_annealing() {
    std::printf("[2/5] Testing quality schedule scaling, overrides & cbm annealing...\n");
    // Fast 1k preserved.
    {
        TrainConfig c{};
        c.iterations = 1000u;
        apply_training_schedule(c);
        check(!effective_quality_mode(c), "1k auto should be Fast");
        check(std::fabs(c.adam_beta1 - 0.6f) < 1e-6f, "1k fast beta1 changed");
        check(c.densify_until_iter == 700u, "1k densify_until should be 700");
        check(c.compact_box_mult_final == 0.25f, "1k fast should not anneal cbm");
        uint32_t q = 0, h = 0;
        progressive_mip_ends(c.iterations, q, h);
        check(q == 400u && h == 600u, "1k progressive ends changed");
    }
    // Auto 7k -> Quality profile.
    {
        TrainConfig c{};
        c.iterations = 7000u;
        apply_training_schedule(c);
        check(effective_quality_mode(c), "7k auto should be Quality");
        check(std::fabs(c.adam_beta1 - 0.9f) < 1e-6f, "7k beta1 != 0.9");
        check(std::fabs(c.adam_beta2 - 0.999f) < 1e-6f, "7k beta2 != 0.999");
        check(c.densify_until_iter == 4200u, "7k densify_until != 4200");
        check(c.use_mip_splatting, "7k should default mip ON");
        check(c.mass_conserving_split && c.replace_dead_splats && c.continuous_opacity_decay,
              "7k missing quality refinement flags");
        check(c.compact_box_mult_final == 1.0f, "7k should anneal cbm to 1.0");
        check(compact_box_mult_at_iter(1, c) == 0.25f, "cbm at iter 1 != 0.25");
        check(compact_box_mult_at_iter(5600, c) == 0.25f, "cbm at 80% != 0.25");
        const float mid = compact_box_mult_at_iter(6125, c);
        check(std::fabs(mid - 0.625f) < 1e-3f, "cbm midpoint != 0.625");
        check(compact_box_mult_at_iter(6650, c) == 1.0f, "cbm at 95% != 1.0");
        check(compact_box_mult_at_iter(7000, c) == 1.0f, "cbm at 100% != 1.0");
        uint32_t q = 0, h = 0;
        progressive_mip_ends(c.iterations, q, h);
        check(q == 600u && h == 1200u, "7k progressive warmup should cap at 600/1200");
    }
    // Explicit overrides respected.
    {
        TrainConfig c{};
        c.iterations = 7000u;
        c.densify_until_iter = 2000u;
        c.compact_box_mult = 0.5f;
        c.use_mip_splatting = false;
        c.lambda_opacity_reg = 0.0f;
        ScheduleOverrides ov{};
        ov.densify_until_explicit = true;
        ov.compact_box_mult_explicit = true;
        ov.mip_explicit = true;
        ov.opacity_reg_explicit = true;
        apply_training_schedule(c, ov);
        check(c.densify_until_iter == 2000u, "densify_until override ignored");
        check(c.compact_box_mult_final == 0.5f, "cbm override ignored");
        check(!c.use_mip_splatting, "mip override ignored");
        check(c.lambda_opacity_reg == 0.0f, "opacity_reg override ignored");
    }
    // 15k and 30k scaling keeps ~9 structure waves and tighter 0.25 growth ratio.
    {
        TrainConfig c15{};
        c15.iterations = 15000u;
        apply_training_schedule(c15);
        check(c15.densify_until_iter == 9000u, "15k densify_until != 9000");
        check(c15.structure_densification_interval == 1000u, "15k structure interval != 1000");
        check(c15.densification_interval == 200u, "15k densification interval != 200");
        check(c15.freq_stats_interval == 100u, "15k freq interval != 100");
        check(std::fabs(c15.max_growth_ratio_per_step - 0.25f) < 1e-6f, "15k growth ratio != 0.25");

        TrainConfig c30{};
        c30.iterations = 30000u;
        apply_training_schedule(c30);
        check(c30.densify_until_iter == 15000u, "30k densify_until != 15000");
        check(c30.structure_densification_interval == 1600u, "30k structure interval != 1600");
        check(c30.densification_interval == 200u, "30k densification interval != 200");
        check(c30.freq_stats_interval == 100u, "30k freq interval != 100");
        check(std::fabs(c30.max_growth_ratio_per_step - 0.25f) < 1e-6f, "30k growth ratio != 0.25");
    }
    std::printf("  OK\n");
}

void test_loader_never_upscales(MetalContext& ctx) {
    std::printf("[3/5] Testing COLMAP loader never-upscale clamping...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave13_loader_test";
    fs::remove_all(tmp);
    write_colmap_fixture(tmp, 160u, 120u, 80u, 60u, 4);

    for (int res : {1, -1}) {
        SceneLoadOptions lo{};
        lo.resolution = res;
        lo.depths_dir = "none";
        lo.masks_dir = "none";
        auto scene = load_scene(ctx, tmp.string(), lo);
        check(!scene.train_views.empty(), "fixture produced zero views");
        const auto& v = scene.train_views[0];
        check(v.width == 80u && v.height == 60u,
              "loader upscaled image under -r " + std::to_string(res) + ": " +
              std::to_string(v.width) + "x" + std::to_string(v.height));
        const double expected_fx = (160.0 * 1.1) * 0.5;
        check(std::fabs(v.fx - expected_fx) < 1e-3, "fx scaling mismatch after clamping");
    }
    fs::remove_all(tmp);
    std::printf("  OK\n");
}

void test_brush_style_refinement(MetalContext& ctx) {
    std::printf("[4/5] Testing screen-size split, mass-conserving opacity & dead-splat replacement...\n");
    // 4a. Oversized screen-space splat splits even with zero gradient, with mass-conserving opacity & zeroed moments.
    {
        const uint32_t W = 64, H = 64;
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        float sc[3] = {-0.2f, -1.0f, -1.0f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        const float init_a = 0.8f;
        float op[1] = {std::log(init_a / (1.0f - init_a))};
        float dc[3] = {0.5f, 0.5f, 0.5f}, rest[45] = {};
        MetalRasterizer rast(ctx);
        GaussianScene gs{1, 0, 1.0f, xyz, sc, rot, op, dc, nullptr, 0, rest};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.reset_optimizer();
        // Put non-zero Adam moments so we verify zeroing on both parent and child.
        std::fill_n(tr.m_means3D_buf().data_as<float>(), 3, 1.23f);
        std::fill_n(tr.v_means3D_buf().data_as<float>(), 3, 4.56f);

        DensityManager dm(ctx, rast, tr);
        CameraParams cam = make_lookat_cam({0.0f, 0.0f, -1.2f}, 0.5f);
        MetalBuffer col;
        rast.forward_training_prepare(cam, W, H, 1.0f, col, nullptr, false);
        std::memset(tr.projected_grads_buf().data(), 0, tr.projected_grads_buf().size_bytes());
        dm.accumulate_step_stats(W, H);

        const auto* st = dm.densification_stats_buf().data_as<DensificationStats>();
        check(st[0].denom == 1u, "denom not incremented");
        check(st[0].max_screen_extent > 0.5f, "expected oversized max_screen_extent > 0.5, got " + std::to_string(st[0].max_screen_extent));

        TrainConfig cfg{};
        cfg.max_gaussians = 16u;
        cfg.densify_grad_abs_threshold = 10.0f;  // impossible via gradient alone
        cfg.split_screen_extent_threshold = 0.5f;
        cfg.mass_conserving_split = true;
        cfg.densify_child_shrink = 0.70710678f;
        cfg.densify_child_offset = 0.5f;
        const auto ev = dm.run_long_axis_split(cfg, 1.0f, true, false);
        check(ev.count_after == 2u, "oversized splat did not split");

        const float expected_a = 1.0f - std::pow(1.0f - init_a, 0.7071067811865475f);
        const float* out_op = rast.opacities_buf().data_as<float>();
        for (uint32_t i = 0; i < 2u; ++i) {
            const float a = 1.0f / (1.0f + std::exp(-out_op[i]));
            check(std::fabs(a - expected_a) < 1e-4f, "mass-conserving opacity mismatch");
        }
        const float* mm = tr.m_means3D_buf().data_as<float>();
        for (int i = 0; i < 6; ++i) {
            check(mm[i] == 0.0f, "split parent/child Adam moment not zeroed");
        }
    }
    // 4b. Dead-splat replacement recycles dead slots into conserved 2-way splits.
    {
        const uint32_t P = 20;
        std::vector<float> xyz(3u * P, 0.0f), sc(3u * P, -1.0f), rot(4u * P, 0.0f),
                           op(P), dc(3u * P, 0.5f), rest(45u * P, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3u * i] = float(i) * 0.1f;
            rot[4u * i] = 1.0f;
            op[i] = (i < 2u) ? -10.0f : 1.0f;  // 2 dead, 18 live
        }
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 0, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.reset_optimizer();
        std::fill_n(tr.m_opacities_buf().data_as<float>(), P, 2.0f);

        DensityManager dm(ctx, rast, tr);
        dm.reset_stats();
        auto* ds = dm.densification_stats_buf().data_as<DensificationStats>();
        for (uint32_t i = 2u; i < P; ++i) {
            ds[i].denom = 5u;
            ds[i].grad_abs_accum = (i == 10u) ? 50.0f : 0.01f;
        }
        TrainConfig cfg{};
        cfg.densify_prune_min_opacity = 0.005f;
        const auto ev = dm.replace_dead_splats_step(cfg, 99u);
        check(ev.count_after == P, "replace_dead_splats changed count");
        check(ev.split_children >= 1u, "replace_dead_splats did not recycle dead slots");
        const float* out_op = rast.opacities_buf().data_as<float>();
        const float a0 = 1.0f / (1.0f + std::exp(-out_op[0]));
        check(a0 > 0.1f, "dead slot 0 was not replaced with live splat");
        check(tr.m_opacities_buf().data_as<float>()[0] == 0.0f, "replaced slot Adam moment not zeroed");
    }
    std::printf("  OK\n");
}

void test_live_session_quality_e2e(MetalContext& ctx) {
    std::printf("[5/5] Testing end-to-end LiveTrainSession Quality profile & cbm->1.0 checkpoint...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave13_e2e_test";
    const fs::path out = fs::temp_directory_path() / "igs_wave13_e2e_out";
    fs::remove_all(tmp);
    fs::remove_all(out);
    write_colmap_fixture(tmp, 64u, 64u, 64u, 64u, 8);

    SceneLoadOptions lo{};
    lo.resolution = 1;
    lo.depths_dir = "none";
    lo.masks_dir = "none";
    auto scene = load_scene(ctx, tmp.string(), lo);

    TrainConfig tc{};
    tc.iterations = 80u;
    tc.quality_preset = QualityPreset::Quality;
    ScheduleOverrides ov{};
    ov.bg_noise_explicit = true;
    tc.bg_noise = 0.0f;
    apply_training_schedule(tc, ov);

    MetalRasterizer rast(ctx);
    LiveTrainSession sess(ctx, rast, std::move(scene), tc, false, true, false, false, 128);
    // Measure deterministic view-0 PSNR/SSIM before and after training.
    auto eval_view0 = [&](float& psnr, float& ssim) {
        const auto& v0 = sess.scene().train_views[0];
        rast.forward_training(v0.camera, v0.width, v0.height, sess.background(), 1.0f, sess.trainer().pred_buf());
        sess.trainer().eval_psnr_ssim(sess.trainer().pred_buf(), v0.image_chw, v0.width, v0.height, psnr, ssim);
    };
    float p0 = 0.0f, s0 = 0.0f, p1 = 0.0f, s1 = 0.0f;
    eval_view0(p0, s0);
    sess.step(80u);
    eval_view0(p1, s1);

    std::printf("  view0 PSNR: %.2f -> %.2f dB  SSIM: %.4f -> %.4f  final_cbm=%.3f  gaussians=%u\n",
                p0, p1, s0, s1, rast.compact_box_mult(), sess.gaussian_count());
    check(std::isfinite(p1) && p1 > p0 + 1.0f, "Quality profile view-0 PSNR did not improve");
    check(std::fabs(rast.compact_box_mult() - 1.0f) < 1e-5f, "final compact_box_mult did not anneal to 1.0");

    sess.save_checkpoint(out.string());
    std::ifstream cfg_f(out / "config.json");
    const std::string cfg_txt((std::istreambuf_iterator<char>(cfg_f)), std::istreambuf_iterator<char>());
    check(cfg_txt.find("1.0") != std::string::npos || cfg_txt.find("\"compact_box_mult\": 1") != std::string::npos,
          "config.json did not persist annealed compact_box_mult=1.0: " + cfg_txt);

    fs::remove_all(tmp);
    fs::remove_all(out);
    std::printf("  OK\n");
}

void test_adam_fp16_sh_and_growth_cap(MetalContext& ctx) {
    std::printf("[6/6] Testing FP16 SH Adam stability (eps=1e-15) & gradient-ranked growth cap...\n");
    // 6a. FP16 SH Adam stability with tiny, zero, and NaN gradients over 200 steps.
    {
        const uint32_t N = 256;
        MetalBuffer param = ctx.make_buffer(N * sizeof(float));
        MetalBuffer grad = ctx.make_buffer(N * sizeof(float));
        MetalBuffer mh = ctx.make_buffer(N * sizeof(uint16_t));
        MetalBuffer rh = ctx.make_buffer(N * sizeof(uint16_t));
        std::memset(param.data(), 0, N * sizeof(float));
        std::memset(mh.data(), 0, N * sizeof(uint16_t));
        std::memset(rh.data(), 0, N * sizeof(uint16_t));
        float* g = grad.data_as<float>();
        for (uint32_t i = 0; i < N; ++i) {
            if (i % 16 == 0) g[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 4 == 0) g[i] = 1.0e-9f;
            else if (i % 4 == 1) g[i] = -1.0e-7f;
            else if (i % 4 == 2) g[i] = 1.0e-5f;
            else g[i] = 0.0f;
        }
        const float b1 = 0.9f, b2 = 0.999f;
        for (uint32_t step = 1; step <= 200; ++step) {
            const double bc1 = 1.0 - std::pow(double(b1), double(step));
            const double bc2 = 1.0 - std::pow(double(b2), double(step));
            AdamUniforms u{};
            u.count = N;
            u.step = step;
            u.lr = 0.00025f;
            u.beta1 = b1;
            u.beta2 = b2;
            u.eps = 1.0e-15f;  // deliberately hazardous input
            u.inv_bc1 = static_cast<float>(1.0 / bc1);
            u.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));
            void* cb = ctx.begin_command_buffer();
            ctx.dispatch_compute(cb, "adam_step_sh_rest_fp16",
                                 {param.binding(), grad.binding(), mh.binding(), rh.binding()},
                                 {{&u, sizeof(u)}}, N, 1, 1, 128, 1, 1);
            MetalContext::commit_and_wait(cb);
        }
        const float* p = param.data_as<float>();
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            check(std::isfinite(p[i]), "adam_step_sh_rest_fp16 produced non-finite value");
            max_abs = std::max(max_abs, std::fabs(p[i]));
        }
        check(max_abs < 5.0f, "adam_step_sh_rest_fp16 exploded: " + std::to_string(max_abs));
    }

    // 6b. Gradient-ranked cap picks tail high-grad splats instead of head low-grad splats.
    {
        const uint32_t P = 12;
        std::vector<float> xyz(3u * P, 0.0f), sc(3u * P, -1.0f), rot(4u * P, 0.0f),
                           op(P, 2.0f), dc(3u * P, 0.5f), rest(45u * P, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3u * i] = float(i) * 10.0f;  // unique X tag per Gaussian
            rot[4u * i] = 1.0f;
        }
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 0, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.reset_optimizer();
        DensityManager dm(ctx, rast, tr);
        dm.reset_stats();
        auto* ds = dm.densification_stats_buf().data_as<DensificationStats>();
        for (uint32_t i = 0; i < P; ++i) {
            const float g = (i >= 9u) ? 5.0f : 0.1f;  // top 3 are at the very tail (9, 10, 11)
            ds[i].grad_accum = g;
            ds[i].grad_abs_accum = g;
            ds[i].denom = 1u;
            ds[i].max_screen_extent = 0.0f;
        }
        TrainConfig cfg{};
        cfg.max_gaussians = 15u;  // only room for 3 splits
        cfg.densify_grad_abs_threshold = 0.001f;
        cfg.densify_grad_consistency_mult = 1.0f;
        cfg.max_growth_ratio_per_step = 0.0f;
        cfg.mass_conserving_split = true;
        cfg.densify_child_shrink = 0.70710678f;
        cfg.densify_child_offset = 0.5f;
        const auto ev = dm.run_long_axis_split(cfg, 1.0f, false, false);
        check(ev.count_after == 15u, "gradient-ranked cap did not produce exact count 15");
        const float* out_x = rast.means3D_buf().data_as<float>();
        // Head splats 0..8 must remain untouched at i*10.0f; tail splats 9..11 must have displaced.
        for (uint32_t i = 0; i < 9u; ++i) {
            check(std::fabs(out_x[3u * i] - float(i) * 10.0f) < 1e-4f,
                  "low-grad head splat was erroneously split at index " + std::to_string(i));
        }
        for (uint32_t i = 9u; i < 12u; ++i) {
            check(std::fabs(out_x[3u * i] - float(i) * 10.0f) > 0.05f,
                  "high-grad tail splat was NOT split at index " + std::to_string(i));
        }
    }

    // 6c. Topology-triggered 3D Mip filter recomputation survives past mip_freeze_iter.
    {
        const fs::path tmp = fs::temp_directory_path() / "igs_wave13_mip_freeze_test";
        fs::remove_all(tmp);
        write_colmap_fixture(tmp, 64u, 64u, 64u, 64u, 4);

        SceneLoadOptions lo{};
        lo.resolution = 1;
        lo.depths_dir = "none";
        lo.masks_dir = "none";
        auto scene = load_scene(ctx, tmp.string(), lo);

        TrainConfig tc{};
        tc.iterations = 20u;
        tc.quality_preset = QualityPreset::Fast;
        tc.use_mip_splatting = true;
        tc.mip_freeze_fraction = 0.5f;  // freeze at iter 10
        tc.densify_until_iter = 5u;
        tc.prune_iterations = {15u};    // prune AFTER freeze
        tc.prune_min_opacity = 0.0f;

        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(scene), tc, false, true, false, false, 128);
        sess.step(20u);

        check(rast.has_filter_3d(), "3D Mip filter lost after post-freeze prune");
        const float* f3d = rast.filter_3d_var_buf().data_as<float>();
        uint32_t nonzero = 0u;
        for (uint32_t i = 0; i < rast.gaussian_count(); ++i) {
            if (f3d[i] > 0.0f) ++nonzero;
        }
        check(nonzero == rast.gaussian_count() && nonzero > 0u,
              "3D Mip filter buffer remained zeroed after post-freeze prune");
        fs::remove_all(tmp);
    }
    std::printf("  OK\n");
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("Wave 13 verification on %s\n", ctx.device_name().c_str());
        test_ssim11_loss_and_grads(ctx);
        test_schedule_and_annealing();
        test_loader_never_upscales(ctx);
        test_brush_style_refinement(ctx);
        test_live_session_quality_e2e(ctx);
        test_adam_fp16_sh_and_growth_cap(ctx);
        std::printf("ALL WAVE 13 TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave 13 test failed: %s\n", e.what());
        return 1;
    }
}
