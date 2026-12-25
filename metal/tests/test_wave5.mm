#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_structure_tensor.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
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

void write_png_rgba(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgba) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
        CGImageRef img = CGImageCreate(
            W, H, 8, 32, W * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) |
                static_cast<CGBitmapInfo>(kCGImageAlphaLast),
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
        if (!ok) throw std::runtime_error("Failed to write RGBA PNG: " + path);
    }
}

void write_png_gray(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& gray) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        std::vector<uint8_t> copy = gray;
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGContextRef gc = CGBitmapContextCreate(
            copy.data(), W, H, 8, W, cs, static_cast<CGBitmapInfo>(kCGImageAlphaNone));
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
        if (!ok) throw std::runtime_error("Failed to write gray PNG: " + path);
    }
}

CameraParams make_orbit_cam(float angle_deg, float radius = 3.5f, float height = 0.0f, float tan_fov = 0.55f) {
    const float th = angle_deg * float(M_PI / 180.0);
    const float px = radius * std::sin(th);
    const float py = height;
    const float pz = -radius * std::cos(th);
    auto norm3 = [](std::array<float, 3> v) {
        const float n = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        return std::array<float, 3>{v[0]/n, v[1]/n, v[2]/n};
    };
    auto cross3 = [](std::array<float, 3> a, std::array<float, 3> b) {
        return std::array<float, 3>{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
    };
    const std::array<float, 3> fwd = norm3({-px, -py, -pz});
    const std::array<float, 3> right = norm3(cross3({0, 1, 0}, fwd));
    const std::array<float, 3> down = cross3(fwd, right);
    float w2c[4][4] = {};
    for (int c = 0; c < 3; ++c) {
        w2c[0][c] = right[c];
        w2c[1][c] = down[c];
        w2c[2][c] = fwd[c];
    }
    w2c[0][3] = -(right[0]*px + right[1]*py + right[2]*pz);
    w2c[1][3] = -(down[0]*px + down[1]*py + down[2]*pz);
    w2c[2][3] = -(fwd[0]*px + fwd[1]*py + fwd[2]*pz);
    w2c[3][3] = 1.0f;
    CameraParams cam{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            cam.viewmatrix[r*4 + c] = w2c[c][r];
    cam.campos[0] = px; cam.campos[1] = py; cam.campos[2] = pz;
    cam.tan_fovx = tan_fov; cam.tan_fovy = tan_fov;
    return cam;
}

void test_1_masked_loss_parity_and_fd(MetalContext& ctx) {
    MetalRasterizer rast(ctx);
    MetalTrainer trainer(ctx, rast);
    const uint32_t W = 40, H = 30;
    const size_t plane = size_t(W) * H;
    const size_t n = plane * 3u;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(0.1f, 0.9f);

    std::vector<float> pred(n), targ_f(n);
    std::vector<uint8_t> targ_u8(n), mask_all1(plane, 255u), mask_all0(plane, 0u), mask_hole(plane, 255u);
    for (size_t i = 0; i < n; ++i) {
        pred[i] = dist(rng);
        float t = dist(rng);
        if (std::fabs(pred[i] - t) < 0.05f) t = (pred[i] > 0.5f) ? 0.15f : 0.85f;
        targ_f[i] = t;
        targ_u8[i] = static_cast<uint8_t>(std::clamp(std::lround(t * 255.0f), 0l, 255l));
    }
    uint32_t valid_hole = 0u;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            if ((x >= 12 && x < 24 && y >= 8 && y < 20) || (x == y)) mask_hole[y * W + x] = 0u;
            else ++valid_hole;
        }
    }

    MetalBuffer bp = ctx.make_buffer(n * 4), btf = ctx.make_buffer(n * 4), btu = ctx.make_buffer(n);
    MetalBuffer bm1 = ctx.make_buffer(plane), bm0 = ctx.make_buffer(plane), bmh = ctx.make_buffer(plane);
    MetalBuffer g0, g1;
    std::memcpy(bp.data(), pred.data(), n * 4);
    std::memcpy(btf.data(), targ_f.data(), n * 4);
    std::memcpy(btu.data(), targ_u8.data(), n);
    std::memcpy(bm1.data(), mask_all1.data(), plane);
    std::memcpy(bm0.data(), mask_all0.data(), plane);
    std::memcpy(bmh.data(), mask_hole.data(), plane);

    LossConfig lc{0.8f, 0.2f, 0.05f, 1e-4f, 9e-4f};

    // All-1 mask matches unmasked (both FP32 and u8).
    float l_un = trainer.compute_loss(bp, btf, W, H, lc, g0);
    float mse_un = trainer.last_mse();
    float l_m1 = trainer.compute_loss(bp, btf, W, H, lc, g1, nullptr, &bm1, uint32_t(plane));
    float mse_m1 = trainer.last_mse();
    double max_gd = 0.0;
    for (size_t i = 0; i < n; ++i) max_gd = std::max(max_gd, std::fabs(double(g0.data_as<float>()[i]) - double(g1.data_as<float>()[i])));
    check(std::fabs(l_un - l_m1) < 1e-6f && std::fabs(mse_un - mse_m1) < 1e-6f && max_gd < 1e-6,
          "all-1 mask FP32 must match unmasked");

    float lu_un = trainer.compute_loss(bp, btu, W, H, lc, g0);
    float lu_m1 = trainer.compute_loss(bp, btu, W, H, lc, g1, nullptr, &bm1, uint32_t(plane));
    check(std::fabs(lu_un - lu_m1) < 1e-6f, "all-1 mask u8 must match unmasked");

    // Hole mask: exact 0 grad on masked pixels & zero leakage from corrupting masked pixels.
    float lh_ref = trainer.compute_loss(bp, btf, W, H, lc, g0, nullptr, &bmh, valid_hole);
    std::vector<float> gh_ref(g0.data_as<float>(), g0.data_as<float>() + n);
    for (size_t p = 0; p < plane; ++p) {
        if (mask_hole[p] == 0u) {
            for (size_t c = 0; c < 3u; ++c) {
                check(gh_ref[c * plane + p] == 0.0f, "masked pixel gradient must be exact 0");
            }
        }
    }
    auto pred_corrupt = pred;
    auto targ_corrupt = targ_f;
    auto targ_u8_corrupt = targ_u8;
    for (size_t p = 0; p < plane; ++p) {
        if (mask_hole[p] == 0u) {
            for (size_t c = 0; c < 3u; ++c) {
                pred_corrupt[c * plane + p] = 99.0f;
                targ_corrupt[c * plane + p] = -42.0f;
                targ_u8_corrupt[c * plane + p] = 255u;
            }
        }
    }
    MetalBuffer bpc = ctx.make_buffer(n * 4), btc = ctx.make_buffer(n * 4), btuc = ctx.make_buffer(n);
    std::memcpy(bpc.data(), pred_corrupt.data(), n * 4);
    std::memcpy(btc.data(), targ_corrupt.data(), n * 4);
    std::memcpy(btuc.data(), targ_u8_corrupt.data(), n);
    float lh_corrupt = trainer.compute_loss(bpc, btc, W, H, lc, g1, nullptr, &bmh, valid_hole);
    double max_leak = 0.0;
    for (size_t i = 0; i < n; ++i) max_leak = std::max(max_leak, std::fabs(double(gh_ref[i]) - double(g1.data_as<float>()[i])));
    check(std::fabs(lh_ref - lh_corrupt) < 1e-6f && max_leak < 1e-6, "masked pixel corruption leaked into loss/grad");

    float lu_ref = trainer.compute_loss(bp, btu, W, H, lc, g0, nullptr, &bmh, valid_hole);
    float lu_corrupt = trainer.compute_loss(bpc, btuc, W, H, lc, g1, nullptr, &bmh, valid_hole);
    check(std::fabs(lu_ref - lu_corrupt) < 1e-6f, "u8 masked pixel corruption leaked");

    // Central FD on interior, mask-adjacent, and masked pixels.
    std::vector<size_t> probes = {
        0 * plane + 5 * W + 5,    // interior unmasked
        1 * plane + 8 * W + 11,   // left-adjacent to hole (x=11, hole starts x=12)
        2 * plane + 7 * W + 15,   // top-adjacent to hole
        0 * plane + 10 * W + 14,  // inside hole (must be 0)
    };
    const float eps = 1.0e-3f;
    double max_fd_err = 0.0;
    for (size_t idx : probes) {
        std::vector<float> pp = pred, pm = pred;
        pp[idx] += eps; pm[idx] -= eps;
        std::memcpy(bp.data(), pp.data(), n * 4);
        const float lp = trainer.compute_loss(bp, btf, W, H, lc, g1, nullptr, &bmh, valid_hole);
        std::memcpy(bp.data(), pm.data(), n * 4);
        const float lm = trainer.compute_loss(bp, btf, W, H, lc, g1, nullptr, &bmh, valid_hole);
        const double fd = (double(lp) - double(lm)) / (2.0 * double(eps));
        const double an = double(gh_ref[idx]);
        const double err = std::fabs(fd - an);
        max_fd_err = std::max(max_fd_err, err);
        if (err > 2.0e-4) {
            std::fprintf(stderr, "FD probe %zu: an=%.8e fd=%.8e err=%.8e\n", idx, an, fd, err);
            check(false, "masked fused loss FD mismatch");
        }
    }

    // All-0 mask yields exact 0 loss/grad, zero NaNs.
    std::memcpy(bp.data(), pred.data(), n * 4);
    float l_zero = trainer.compute_loss(bp, btf, W, H, lc, g1, nullptr, &bm0, 0u);
    check(l_zero == 0.0f && trainer.last_mse() == 0.0f, "all-0 mask must yield 0 loss/mse");
    for (size_t i = 0; i < n; ++i) check(g1.data_as<float>()[i] == 0.0f, "all-0 mask grad must be 0");

    std::printf("  [PASS] Test 1 (Masked loss parity/leak/FD)    all1_gdiff=%.2e  leak=%.2e  max_fd_err=%.2e\n",
                max_gd, max_leak, max_fd_err);
}

void test_2_masked_ssim_psnr(MetalContext& ctx) {
    MetalRasterizer rast(ctx);
    MetalTrainer trainer(ctx, rast);
    const uint32_t W = 48, H = 36;
    const size_t plane = size_t(W) * H, n = plane * 3u;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> dist(0.05f, 0.95f);

    std::vector<float> pred(n), targ(n), pred_c(n), targ_c(n);
    std::vector<uint8_t> targ_u8(n), targ_u8_c(n), mask(plane, 255u);
    uint32_t valid = 0u;
    for (size_t i = 0; i < n; ++i) {
        pred[i] = pred_c[i] = dist(rng);
        targ[i] = targ_c[i] = std::clamp(pred[i] + (dist(rng) - 0.5f) * 0.2f, 0.0f, 1.0f);
        targ_u8[i] = targ_u8_c[i] = static_cast<uint8_t>(std::lround(targ[i] * 255.0f));
    }
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t p = y * W + x;
            if (x >= 16 && x < 30 && y >= 10 && y < 24) {
                mask[p] = 0u;
                for (size_t c = 0; c < 3u; ++c) {
                    pred_c[c * plane + p] = 1.0f;
                    targ_c[c * plane + p] = 0.0f;
                    targ_u8_c[c * plane + p] = 0u;
                }
            } else ++valid;
        }
    }
    MetalBuffer bp = ctx.make_buffer(n * 4), bt = ctx.make_buffer(n * 4), btu = ctx.make_buffer(n);
    MetalBuffer bpc = ctx.make_buffer(n * 4), btc = ctx.make_buffer(n * 4), btuc = ctx.make_buffer(n);
    MetalBuffer bm = ctx.make_buffer(plane);
    std::memcpy(bp.data(), pred.data(), n * 4); std::memcpy(bt.data(), targ.data(), n * 4);
    std::memcpy(btu.data(), targ_u8.data(), n);
    std::memcpy(bpc.data(), pred_c.data(), n * 4); std::memcpy(btc.data(), targ_c.data(), n * 4);
    std::memcpy(btuc.data(), targ_u8_c.data(), n);
    std::memcpy(bm.data(), mask.data(), plane);

    float p0, s0, p1, s1, pu0, su0, pu1, su1;
    trainer.eval_psnr_ssim(bp, bt, W, H, p0, s0, &bm, valid);
    trainer.eval_psnr_ssim(bpc, btc, W, H, p1, s1, &bm, valid);
    trainer.eval_psnr_ssim(bp, btu, W, H, pu0, su0, &bm, valid);
    trainer.eval_psnr_ssim(bpc, btuc, W, H, pu1, su1, &bm, valid);
    check(std::fabs(p0 - p1) < 1e-5f && std::fabs(s0 - s1) < 1e-6f, "FP32 masked SSIM/PSNR leaked");
    check(std::fabs(pu0 - pu1) < 1e-5f && std::fabs(su0 - su1) < 1e-6f, "u8 masked SSIM/PSNR leaked");
    std::printf("  [PASS] Test 2 (Masked 11x11 SSIM/PSNR)        psnr=%.2f dB  ssim=%.5f  diff=%.2e\n",
                p0, s0, std::fabs(s0 - s1));
}

void test_3_masked_training_ignores_occluder(MetalContext& ctx) {
    const uint32_t P = 12, W = 96, H = 72;
    const size_t plane = size_t(W) * H;
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.28f)), rot(P * 4, 0.0f),
                       op(P, 3.0f), dc(P * 3), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        const float a = float(i) * float(2.0 * M_PI / P);
        xyz[3 * i + 0] = 0.6f * std::cos(a);
        xyz[3 * i + 1] = 0.4f * std::sin(2.0f * a);
        xyz[3 * i + 2] = 0.6f * std::sin(a);
        rot[4 * i + 0] = 1.0f;
        // Distinct green/blue/amber colors (far from magenta occluder (1,0,1)).
        dc[3 * i + 0] = ((i % 3 == 0 ? 0.1f : 0.2f) - 0.5f) / 0.28209479f;
        dc[3 * i + 1] = (0.75f - 0.5f) / 0.28209479f;
        dc[3 * i + 2] = ((i % 2 == 0 ? 0.2f : 0.6f) - 0.5f) / 0.28209479f;
    }

    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    std::array<float, 3> bg{0.05f, 0.1f, 0.05f};
    std::vector<CameraParams> cams;
    std::vector<MetalBuffer> clean_imgs(4), occ_imgs(4), masks(4);
    std::vector<uint32_t> valids(4, 0u);
    for (int v = 0; v < 4; ++v) {
        cams.push_back(make_orbit_cam(float(v) * 90.0f));
        std::vector<float> img;
        rast.render_to_buffer(cams[v], W, H, bg, 1.0f, img);
        clean_imgs[v] = ctx.make_buffer(img.size() * 4);
        std::memcpy(clean_imgs[v].data(), img.data(), img.size() * 4);
        std::vector<float> occ = img;
        std::vector<uint8_t> m(plane, 255u);
        uint32_t vp = 0u;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t p = y * W + x;
                if (x >= 34 && x < 62 && y >= 22 && y < 50) {
                    m[p] = 0u;
                    occ[0 * plane + p] = 1.0f;
                    occ[1 * plane + p] = 0.0f;
                    occ[2 * plane + p] = 1.0f;
                } else ++vp;
            }
        }
        occ_imgs[v] = ctx.make_buffer(occ.size() * 4);
        std::memcpy(occ_imgs[v].data(), occ.data(), occ.size() * 4);
        masks[v] = ctx.make_buffer(plane);
        std::memcpy(masks[v].data(), m.data(), plane);
        valids[v] = vp;
    }

    // Re-init colors to neutral gray so training must reconstruct from masked views.
    std::fill(dc.begin(), dc.end(), 0.0f);
    rast.upload_gaussians(gs);
    MetalTrainer trainer(ctx, rast);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    ac.lr_xyz = 0.0f; ac.lr_scales = 0.0f; ac.lr_rotations = 0.0f;
    ac.lr_opacities = 0.0f; ac.lr_sh_dc = 0.08f; ac.lr_sh_rest = 0.0f;
    for (int it = 0; it < 150; ++it) {
        const int v = it % 4;
        trainer.train_step(cams[v], W, H, bg, occ_imgs[v], lc, ac, 1.0f, false, &masks[v], valids[v]);
    }

    // Check unmasked PSNR > 28 dB and center patch is NOT magenta.
    double min_psnr = 999.0, max_mag_sim = 0.0;
    for (int v = 0; v < 4; ++v) {
        rast.forward_training(cams[v], W, H, bg, 1.0f, trainer.pred_buf());
        float psnr = 0.0f, ssim = 0.0f;
        trainer.eval_psnr_ssim(trainer.pred_buf(), clean_imgs[v], W, H, psnr, ssim, &masks[v], valids[v]);
        min_psnr = std::min(min_psnr, double(psnr));
        const float* pr = trainer.pred_buf().data_as<float>();
        const float* cl = clean_imgs[v].data_as<float>();
        double d_clean = 0.0, d_mag = 0.0;
        size_t cnt = 0;
        for (uint32_t y = 24; y < 48; ++y) {
            for (uint32_t x = 36; x < 60; ++x) {
                const size_t p = y * W + x;
                const double r = pr[p], g = pr[plane + p], b = pr[2 * plane + p];
                d_clean += std::fabs(r - cl[p]) + std::fabs(g - cl[plane + p]) + std::fabs(b - cl[2 * plane + p]);
                d_mag += std::fabs(r - 1.0) + std::fabs(g - 0.0) + std::fabs(b - 1.0);
                ++cnt;
            }
        }
        d_clean /= cnt; d_mag /= cnt;
        check(d_clean < 0.2 && d_mag > 0.8, "occluded center learned magenta instead of true scene");
        max_mag_sim = std::max(max_mag_sim, d_clean);
    }
    check(min_psnr > 28.0, "masked training unmasked PSNR < 28 dB");
    std::printf("  [PASS] Test 3 (Masked training vs occluder)   min_unmasked_psnr=%.2f dB  center_err=%.3f\n",
                min_psnr, max_mag_sim);
}

void test_4_undistortion_and_border_mask(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_wave5_undist";
    fs::remove_all(dir);
    fs::create_directories(dir + "/images");
    fs::create_directories(dir + "/sparse/0");

    const uint32_t W = 320, H = 240;
    const double fx = 220.0, fy = 220.0, cx = 170.0, cy = 110.0;
    // Use pincushion distortion (k1 > 0) so corner pinhole rays fall outside the distorted frame
    // and exercise automatic out-of-bounds border masking as well as interior undistortion accuracy.
    const double k1 = 0.25, k2 = -0.05, p1 = 0.01, p2 = -0.01;
    auto checker = [&](double x, double y) -> uint8_t {
        const double u = fx * x + 0.5 * double(W - 1);
        const double v = fy * y + 0.5 * double(H - 1);
        // Smooth band-limited checkerboard so sub-pixel bilinear sampling reflects true geometric accuracy.
        const double val = 0.5 + 0.42 * std::sin(u * 2.0 * M_PI / 40.0) * std::sin(v * 2.0 * M_PI / 40.0);
        return static_cast<uint8_t>(std::clamp(std::lround(val * 255.0), 0l, 255l));
    };
    auto distort = [&](double x, double y, double& xd, double& yd) {
        const double r2 = x * x + y * y, r4 = r2 * r2;
        const double rad = 1.0 + k1 * r2 + k2 * r4;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    };

    // Synthesize distorted image by fixed-point inverting OPENCV distortion.
    std::vector<uint8_t> dist_rgb(size_t(W) * H * 3u);
    std::vector<uint8_t> gt_rgb(size_t(W) * H * 3u);
    for (uint32_t v = 0; v < H; ++v) {
        for (uint32_t u = 0; u < W; ++u) {
            const double xd = (double(u) - cx) / fx;
            const double yd = (double(v) - cy) / fy;
            double x = xd, y = yd;
            for (int it = 0; it < 30; ++it) {
                double fxv = 0, fyv = 0;
                distort(x, y, fxv, fyv);
                x += (xd - fxv) * 0.5;
                y += (yd - fyv) * 0.5;
            }
            const uint8_t c_d = checker(x, y);
            const size_t p = (size_t(v) * W + u) * 3u;
            dist_rgb[p] = dist_rgb[p + 1] = dist_rgb[p + 2] = c_d;

            const uint8_t c_g = checker((double(u) - 0.5 * (W - 1)) / fx, (double(v) - 0.5 * (H - 1)) / fy);
            gt_rgb[p] = gt_rgb[p + 1] = gt_rgb[p + 2] = c_g;
        }
    }
    write_png_rgb(dir + "/images/0000.png", W, H, dist_rgb);
    {
        std::ofstream cf(dir + "/sparse/0/cameras.txt");
        cf << "1 OPENCV " << W << " " << H << " " << fx << " " << fy << " " << cx << " " << cy
           << " " << k1 << " " << k2 << " " << p1 << " " << p2 << "\n";
        std::ofstream imf(dir + "/sparse/0/images.txt");
        imf << "1 1 0 0 0 0 0 0 1 0000.png\n\n";
        std::ofstream pf(dir + "/sparse/0/points3D.txt");
        pf << "1 0 0 3 128 128 128 0.1 1 0\n";
    }

    SceneLoadOptions opts{};
    opts.undistort = true;
    auto scene = load_scene(ctx, dir, opts);
    check(scene.undistorted_view_count == 1, "expected 1 undistorted view");
    check(scene.train_views[0].has_mask, "expected auto border validity mask on undistortion");

    const uint8_t* und = scene.train_views[0].image_chw.data_as<uint8_t>();
    const uint8_t* msk = scene.train_views[0].mask_chw.data_as<uint8_t>();
    const size_t plane = size_t(W) * H;
    double mse = 0.0;
    size_t cnt = 0, oob_cnt = 0;
    for (size_t i = 0; i < plane; ++i) {
        if (msk[i] == 0u) ++oob_cnt;
    }
    // Check PSNR across the valid interior (excluding 1-px checkerboard transition edges).
    for (uint32_t y = 40; y < 200; ++y) {
        for (uint32_t x = 50; x < 270; ++x) {
            const size_t p = size_t(y) * W + x;
            if (msk[p] == 0u) continue;
            const double d = (double(und[p]) - double(gt_rgb[3 * p])) / 255.0;
            mse += d * d;
            ++cnt;
        }
    }
    mse /= double(cnt);
    const double psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
    check(psnr > 30.0, "undistorted pattern PSNR too low (< 30 dB)");
    check(oob_cnt > 0u, "expected out-of-bounds pixels masked to 0");
    fs::remove_all(dir);
    std::printf("  [PASS] Test 4 (OPENCV undistortion + border)    interior_psnr=%.2f dB  oob_masked=%zu\n",
                psnr, oob_cnt);
}

void test_5_transforms_json_and_mask_mips(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_wave5_nerf";
    fs::remove_all(dir);
    fs::create_directories(dir + "/images");
    fs::create_directories(dir + "/masks");
    const uint32_t W = 64, H = 64;

    std::ofstream jf(dir + "/transforms.json");
    jf << "{\n  \"w\": 64, \"h\": 64, \"camera_angle_x\": 0.9, \"ply_file_path\": \"points3D.ply\",\n  \"frames\": [\n";
    for (int i = 0; i < 8; ++i) {
        const float th = float(i) * float(2.0 * M_PI / 8.0);
        const float r = 3.0f;
        const float px = r * std::sin(th), py = 0.0f, pz = r * std::cos(th);
        // OpenGL c2w: camera looks along -Z, so +Z (back) points toward (px, 0, pz).
        const float bx = std::sin(th), bz = std::cos(th);
        const float rx = bz, rz = -bx;
        // Consistent multi-view foreground color across all 8 views (so sh=0 converges cleanly).
        std::vector<uint8_t> rgb(size_t(W) * H * 3u);
        for (size_t p = 0; p < size_t(W) * H; ++p) {
            rgb[3 * p + 0] = 200u;
            rgb[3 * p + 1] = 130u;
            rgb[3 * p + 2] = 90u;
        }
        std::vector<uint8_t> msk(size_t(W) * H, 255u);
        for (uint32_t y = 20; y < 44; ++y)
            for (uint32_t x = 20; x < 44; ++x)
                msk[y * W + x] = 0u;
        const std::string stem = "frame_000" + std::to_string(i);
        write_png_rgb(dir + "/images/" + stem + ".png", W, H, rgb);
        write_png_gray(dir + "/masks/" + stem + ".png", W, H, msk);
        jf << "    {\n"
           << "      \"file_path\": \"images/" << stem << ".png\",\n"
           << "      \"mask_path\": \"masks/" << stem << ".png\",\n"
           << "      \"transform_matrix\": [\n"
           << "        [" << rx << ", 0, " << bx << ", " << px << "],\n"
           << "        [0, 1, 0, " << py << "],\n"
           << "        [" << rz << ", 0, " << bz << ", " << pz << "],\n"
           << "        [0, 0, 0, 1]\n"
           << "      ]\n    }" << (i + 1 < 8 ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();

    // ASCII PLY with x y z red green blue.
    std::ofstream pf(dir + "/points3D.ply");
    pf << "ply\nformat ascii 1.0\nelement vertex 64\n"
       << "property float x\nproperty float y\nproperty float z\n"
       << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> pd(-0.4f, 0.4f);
    for (int i = 0; i < 64; ++i) pf << pd(rng) << " " << pd(rng) << " " << pd(rng) << " 128 128 128\n";
    pf.close();

    SceneLoadOptions opts{};
    opts.eval_split = false;
    auto scene = load_scene(ctx, dir, opts);
    check(scene.dataset_type == "transforms.json", "expected transforms.json detection");
    check(scene.train_views.size() == 8 && scene.masked_view_count == 8, "expected 8 masked views");
    check(scene.points_xyz.size() == 64u * 3u, "expected 64 ASCII PLY points");

    const auto& v0 = scene.train_views[0];
    // View 0 sits at (0,0,3) looking at origin -> origin should have positive view z in OpenCV.
    const float oz = v0.camera.viewmatrix[2]*0 + v0.camera.viewmatrix[6]*0 + v0.camera.viewmatrix[10]*0 + v0.camera.viewmatrix[14];
    check(std::fabs(v0.position[2] - 3.0) < 1e-4 && oz > 2.9f, "OpenGL->OpenCV camera pose mismatch");
    // Conservative 2x2 erosion check on half/quarter mips.
    const uint32_t expected_full = 64 * 64 - 24 * 24;
    check(v0.valid_pixels == expected_full, "full valid_pixels mismatch");
    check(v0.valid_pixels_half == (32 * 32 - 12 * 12), "half mask erosion mismatch");
    check(v0.valid_pixels_quarter == (16 * 16 - 6 * 6), "quarter mask erosion mismatch");

    // 40-step training convergence check.
    const uint32_t P = 64;
    std::vector<float> sc(P * 3, std::log(0.25f)), rot(P * 4, 0.0f), op(P, 2.0f),
                       dc(P * 3, 0.0f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) rot[4 * i] = 1.0f;
    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 0, 0.5f, scene.points_xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    MetalTrainer trainer(ctx, rast);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{}; ac.lr_sh_dc = 0.08f; ac.lr_xyz = 0.005f;
    float first_l = 0.0f, last_l = 0.0f;
    for (int it = 0; it < 40; ++it) {
        const auto& v = scene.train_views[it % 8];
        auto r = trainer.train_step(v.camera, v.width, v.height, {0, 0, 0}, v.image_chw, lc, ac, 1.0f, false, &v.mask_chw, v.valid_pixels);
        if (it == 0) first_l = r.loss;
        last_l = r.loss;
    }
    check(last_l < first_l * 0.6f, "transforms.json masked training did not converge");
    fs::remove_all(dir);
    std::printf("  [PASS] Test 5 (transforms.json + mask mips)     oz=%.2f  loss=%.4f->%.4f\n",
                oz, first_l, last_l);
}

void test_6_appearance_fd_and_exposure(MetalContext& ctx) {
    MetalRasterizer rast(ctx);
    MetalTrainer trainer(ctx, rast);
    trainer.init_appearance(2);
    const float init_p[12] = {1.1f, -0.05f, 0.03f, 0.04f,
                              0.02f, 0.92f, -0.04f, -0.03f,
                              -0.03f, 0.06f, 1.08f, 0.02f};
    trainer.set_appearance_params(0, init_p);
    const uint32_t W = 24, H = 18;
    const size_t n = size_t(W) * H * 3u;
    std::mt19937 rng(55);
    std::uniform_real_distribution<float> dist(0.05f, 0.95f);
    std::vector<float> raw(n), dapp(n);
    for (size_t i = 0; i < n; ++i) { raw[i] = dist(rng); dapp[i] = dist(rng) - 0.5f; }
    MetalBuffer b_raw = ctx.make_buffer(n * 4), b_dapp = ctx.make_buffer(n * 4), b_app, b_draw;
    std::memcpy(b_raw.data(), raw.data(), n * 4);
    std::memcpy(b_dapp.data(), dapp.data(), n * 4);

    float g_an[12]{};
    trainer.apply_appearance_backward(b_raw, b_dapp, 0, W, H, b_draw, g_an);
    const float eps = 1.0e-3f;
    double max_p_err = 0.0, max_x_err = 0.0;
    auto dot_loss = [&](const MetalBuffer& out) {
        double s = 0.0;
        const float* p = out.data_as<float>();
        for (size_t i = 0; i < n; ++i) s += double(p[i]) * double(dapp[i]);
        return s;
    };
    for (int k = 0; k < 12; ++k) {
        float pp[12], pm[12];
        std::memcpy(pp, init_p, sizeof(pp)); std::memcpy(pm, init_p, sizeof(pm));
        pp[k] += eps; pm[k] -= eps;
        trainer.set_appearance_params(0, pp);
        trainer.apply_appearance_forward(b_raw, 0, W, H, b_app);
        const double lp = dot_loss(b_app);
        trainer.set_appearance_params(0, pm);
        trainer.apply_appearance_forward(b_raw, 0, W, H, b_app);
        const double lm = dot_loss(b_app);
        const double fd = (lp - lm) / (2.0 * eps);
        max_p_err = std::max(max_p_err, std::fabs(fd - double(g_an[k])));
    }
    trainer.set_appearance_params(0, init_p);
    for (size_t idx : {size_t(0), size_t(100), n - 1}) {
        std::vector<float> rp = raw, rm = raw;
        rp[idx] += eps; rm[idx] -= eps;
        std::memcpy(b_raw.data(), rp.data(), n * 4);
        trainer.apply_appearance_forward(b_raw, 0, W, H, b_app);
        const double lp = dot_loss(b_app);
        std::memcpy(b_raw.data(), rm.data(), n * 4);
        trainer.apply_appearance_forward(b_raw, 0, W, H, b_app);
        const double lm = dot_loss(b_app);
        const double fd = (lp - lm) / (2.0 * eps);
        max_x_err = std::max(max_x_err, std::fabs(fd - double(b_draw.data_as<float>()[idx])));
    }
    check(max_p_err < 2e-2 && max_x_err < 2e-4, "appearance affine FD mismatch");

    // 2-view exposure-drift recovery check.
    const uint32_t P = 8, VW = 48, VH = 36;
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.35f)), rot(P * 4, 0.0f),
                       op(P, 3.0f), dc(P * 3, 0.0f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = (float(i % 4) - 1.5f) * 0.5f;
        xyz[3 * i + 1] = (i < 4 ? -0.4f : 0.4f);
        xyz[3 * i + 2] = 0.0f;
        rot[4 * i] = 1.0f;
    }
    GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    CameraParams c0 = make_orbit_cam(0.0f);
    std::vector<float> base_img;
    rast.render_to_buffer(c0, VW, VH, {0.1f, 0.1f, 0.1f}, 1.0f, base_img);
    MetalBuffer t0 = ctx.make_buffer(base_img.size() * 4), t1 = ctx.make_buffer(base_img.size() * 4);
    std::memcpy(t0.data(), base_img.data(), base_img.size() * 4);
    for (size_t i = 0; i < base_img.size(); ++i)
        t1.data_as<float>()[i] = std::min(1.0f, base_img[i] * 1.4f + 0.05f);

    MetalTrainer tr2(ctx, rast);
    tr2.init_appearance(2);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{}; ac.lr_xyz = 0; ac.lr_scales = 0; ac.lr_rotations = 0; ac.lr_opacities = 0;
    ac.lr_sh_dc = 0.0f; ac.lr_sh_rest = 0.0f; ac.appearance_lr = 0.03f; ac.appearance_reg = 0.0f;
    float l_init = 0.0f, l_final = 0.0f;
    for (int it = 0; it < 60; ++it) {
        std::vector<CameraParams> cs{c0};
        std::vector<const MetalBuffer*> ts{it % 2 == 0 ? &t0 : &t1};
        std::vector<uint32_t> ws{VW}, hs{VH}, vids{uint32_t(it % 2)};
        BatchOptions bo{}; bo.view_ids = &vids;
        auto r = tr2.train_batch_step_ex(cs, ts, ws, hs, {0.1f, 0.1f, 0.1f}, lc, ac, bo);
        if (it == 1) l_init = r.loss;
        if (it == 59) l_final = r.loss;
    }
    float ap1[12]{};
    tr2.get_appearance_params(1, ap1);
    check(l_final < l_init * 0.25f && ap1[0] > 1.1f && ap1[5] > 1.1f && ap1[10] > 1.1f,
          "appearance failed to recover view-1 exposure offset");
    std::printf("  [PASS] Test 6 (Appearance FD + exposure fix)    p_err=%.2e  x_err=%.2e  loss=%.4f->%.4f  a00=%.2f\n",
                max_p_err, max_x_err, l_init, l_final, ap1[0]);
}

void test_7_opacity_regularization(MetalContext& ctx) {
    const uint32_t P = 16, W = 32, H = 32;
    std::vector<float> xyz(P * 3, 0.0f), sc(P * 3, std::log(0.2f)), rot(P * 4, 0.0f),
                       op(P, 2.0f), dc(P * 3, 0.0f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i] = (float(i) - 7.5f) * 0.2f;
        rot[4 * i] = 1.0f;
    }
    CameraParams cam = make_orbit_cam(0.0f);
    MetalBuffer zero_mask = ctx.make_buffer(W * H);
    std::memset(zero_mask.data(), 0, W * H);
    MetalBuffer targ = ctx.make_buffer(size_t(W) * H * 3u * 4);
    std::memset(targ.data(), 0, targ.size_bytes());
    LossConfig lc{1.0f, 0.0f, 0.0f, 1e-4f, 9e-4f};

    auto run_with = [&](float op_reg) {
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 0, 0.5f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        AdamConfig ac{};
        ac.lr_xyz = 0; ac.lr_scales = 0; ac.lr_rotations = 0;
        ac.lr_opacities = 0.05f; ac.lr_sh_dc = 0; ac.lr_sh_rest = 0; ac.opacity_reg = op_reg;
        for (int it = 0; it < 10; ++it) {
            tr.train_step(cam, W, H, {0, 0, 0}, targ, lc, ac, 1.0f, false, &zero_mask, 0u);
        }
        return rast.opacities_buf().data_as<float>()[0];
    };
    const float op_noreg = run_with(0.0f);
    const float op_reg = run_with(5.0f);
    check(std::fabs(op_noreg - 2.0f) < 1e-6f && op_reg < 1.85f && op_reg > 1.50f,
          "opacity_reg did not apply smooth decoupled decay");
    std::printf("  [PASS] Test 7 (Opacity regularization)          noreg=%.4f  reg=%.4f\n", op_noreg, op_reg);
}

void test_8_low_vram_lru_parity(MetalContext& ctx) {
    const std::string dir = "/tmp/igs_wave5_lru";
    fs::remove_all(dir);
    fs::create_directories(dir + "/images");
    fs::create_directories(dir + "/masks");
    fs::create_directories(dir + "/sparse/0");

    const uint32_t W = 512, H = 512;  // 768 KB RGB + 256 KB mask = 1.0 MB per view
    std::ofstream cf(dir + "/sparse/0/cameras.txt");
    cf << "1 PINHOLE " << W << " " << H << " 400 400 256 256\n";
    cf.close();
    std::ofstream imf(dir + "/sparse/0/images.txt");
    for (int i = 0; i < 4; ++i) {
        std::vector<uint8_t> rgb(size_t(W) * H * 3u);
        std::vector<uint8_t> msk(size_t(W) * H, 255u);
        for (size_t p = 0; p < size_t(W) * H; ++p) {
            rgb[3 * p + 0] = static_cast<uint8_t>((p + i * 37) & 255);
            rgb[3 * p + 1] = static_cast<uint8_t>((p * 3 + i * 71) & 255);
            rgb[3 * p + 2] = static_cast<uint8_t>((i * 53) & 255);
            if (((p / W) < 40) && ((p % W) < (40 + uint32_t(i * 10)))) msk[p] = 0u;
        }
        const std::string name = "v" + std::to_string(i) + ".png";
        write_png_rgb(dir + "/images/" + name, W, H, rgb);
        write_png_gray(dir + "/masks/" + name, W, H, msk);
        imf << (i + 1) << " 1 0 0 0 0 0 " << i << " 1 " << name << "\n\n";
    }
    imf.close();
    std::ofstream pf(dir + "/sparse/0/points3D.txt");
    pf << "1 0 0 3 128 128 128 0.1 1 0\n";
    pf.close();

    SceneLoadOptions o_ref{}; o_ref.image_cache_mb = 0;
    SceneLoadOptions o_lru{}; o_lru.image_cache_mb = 1;  // forces evictions!
    auto s_ref = load_scene(ctx, dir, o_ref);
    auto s_lru = load_scene(ctx, dir, o_lru);
    ViewImageCache cache(1ull * 1024ull * 1024ull);

    for (size_t i = 0; i < s_ref.train_views.size(); ++i) {
        check(!s_lru.train_views[i].image_chw.valid(), "expected full-res evicted in low-VRAM mode");
        const MetalBuffer* img_p = nullptr;
        const MetalBuffer* msk_p = nullptr;
        uint32_t vp = 0u;
        cache.get_full_res(ctx, s_lru.train_views[i], img_p, msk_p, vp);
        check(cache.entry_count() == 1u, "expected LRU cache eviction to 1 entry");
        check(img_p->size_bytes() == s_ref.train_views[i].image_chw.size_bytes(), "LRU img size mismatch");
        check(std::memcmp(img_p->data(), s_ref.train_views[i].image_chw.data(), img_p->size_bytes()) == 0,
              "LRU img bytes mismatch");
        check(msk_p && vp == s_ref.train_views[i].valid_pixels, "LRU valid_pixels mismatch");
        check(std::memcmp(msk_p->data(), s_ref.train_views[i].mask_chw.data(), msk_p->size_bytes()) == 0,
              "LRU mask bytes mismatch");
    }
    // Also verify pinned Handle lifetime across eviction for multi-view batches.
    auto h0 = cache.acquire_full_res(ctx, s_lru.train_views[0]);
    auto h1 = cache.acquire_full_res(ctx, s_lru.train_views[1]);
    check(cache.entry_count() == 1u, "expected LRU cache eviction to 1 entry with pinned handles");
    check(std::memcmp(h0.img->data(), s_ref.train_views[0].image_chw.data(), h0.img->size_bytes()) == 0,
          "evicted pinned handle h0 img corrupted");
    check(h0.mask && std::memcmp(h0.mask->data(), s_ref.train_views[0].mask_chw.data(), h0.mask->size_bytes()) == 0,
          "evicted pinned handle h0 mask corrupted");
    check(std::memcmp(h1.img->data(), s_ref.train_views[1].image_chw.data(), h1.img->size_bytes()) == 0,
          "pinned handle h1 img corrupted");

    fs::remove_all(dir);
    std::printf("  [PASS] Test 8 (Low-VRAM LRU + pinned handles)   entries=%zu  bytes=%zu\n",
                cache.entry_count(), cache.used_bytes());
}

void test_9_codex_wave5_regressions(MetalContext& ctx) {
    // 9a: Paired transforms_train.json + transforms_test.json sharing filename stem r_0.png.
    {
        const std::string dir = "/tmp/igs_wave5_paired";
        fs::remove_all(dir);
        fs::create_directories(dir + "/train");
        fs::create_directories(dir + "/test");
        const uint32_t W = 32, H = 32;
        std::vector<uint8_t> rgb(size_t(W) * H * 3u, 120u);
        write_png_rgb(dir + "/train/r_0.png", W, H, rgb);
        write_png_rgb(dir + "/test/r_0.png", W, H, rgb);
        auto write_tj = [&](const std::string& p, const std::string& fp, float tz) {
            std::ofstream f(p);
            f << "{\n\"w\":32,\"h\":32,\"camera_angle_x\":0.9,\"frames\":[\n"
              << "{\"file_path\":\"" << fp << "\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1," << tz << "],[0,0,0,1]]}\n]}\n";
        };
        write_tj(dir + "/transforms_train.json", "train/r_0.png", 2.0f);
        write_tj(dir + "/transforms_test.json", "test/r_0.png", 3.0f);
        SceneLoadOptions opts{};
        opts.eval_split = true;
        auto sc = load_scene(ctx, dir, opts);
        check(sc.train_views.size() == 1 && sc.test_views.size() == 1, "paired transforms load failed");
        check(sc.train_views[0].stem != sc.test_views[0].stem, "paired transforms stems must be disambiguated");
        fs::remove_all(dir);
    }

    // 9b: Zero-coefficient OPENCV_FISHEYE must still trigger fisheye->pinhole remapping.
    {
        const std::string dir = "/tmp/igs_wave5_fish";
        fs::remove_all(dir);
        fs::create_directories(dir + "/images");
        fs::create_directories(dir + "/sparse/0");
        const uint32_t W = 64, H = 48;
        std::vector<uint8_t> rgb(size_t(W) * H * 3u, 180u);
        write_png_rgb(dir + "/images/0000.png", W, H, rgb);
        {
            std::ofstream cf(dir + "/sparse/0/cameras.txt");
            cf << "1 OPENCV_FISHEYE 64 48 40 40 32 24 0 0 0 0\n";
        }
        {
            std::ofstream imf(dir + "/sparse/0/images.txt");
            imf << "1 1 0 0 0 0 0 0 1 0000.png\n\n";
        }
        {
            std::ofstream pf(dir + "/sparse/0/points3D.txt");
            pf << "1 0 0 3 128 128 128 0.1 1 0\n";
        }
        SceneLoadOptions opts{};
        opts.undistort = true;
        auto sc = load_scene(ctx, dir, opts);
        check(sc.undistorted_view_count == 1 && sc.train_views[0].needs_undistort,
              "zero-coeff OPENCV_FISHEYE must still remap to pinhole");
        fs::remove_all(dir);
    }

    // 9c: Mask-aware structure tensor must have zero leakage from masked RGB pixels.
    {
        const uint32_t W = 64, H = 48;
        const size_t plane = size_t(W) * H;
        std::vector<uint8_t> img_a(plane * 3u), img_b(plane * 3u), mask(plane, 255u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t p = y * W + x;
                const uint8_t v = static_cast<uint8_t>(127 + 80.0 * std::sin(double(x) * 0.4) * std::cos(double(y) * 0.3));
                img_a[p] = img_a[plane + p] = img_a[2 * plane + p] = v;
                img_b[p] = img_b[plane + p] = img_b[2 * plane + p] = v;
                if (x >= 20 && x < 44 && y >= 14 && y < 34) {
                    mask[p] = 0u;
                    const uint8_t noise = ((x + y) & 1) ? 255u : 0u;
                    img_b[p] = noise;
                    img_b[plane + p] = uint8_t(255u - noise);
                    img_b[2 * plane + p] = noise;
                }
            }
        }
        MetalBuffer ba = ctx.make_buffer(img_a.size());
        MetalBuffer bb = ctx.make_buffer(img_b.size());
        MetalBuffer bm = ctx.make_buffer(mask.size());
        std::memcpy(ba.data(), img_a.data(), img_a.size());
        std::memcpy(bb.data(), img_b.data(), img_b.size());
        std::memcpy(bm.data(), mask.data(), mask.size());
        MetalBuffer sa, sb;
        compute_structure_tensor_map(ctx, ba, W, H, sa, &bm);
        compute_structure_tensor_map(ctx, bb, W, H, sb, &bm);
        double max_err = 0.0;
        for (size_t p = 0; p < plane; ++p) {
            if (mask[p] == 0u) continue;
            max_err = std::max(max_err, std::fabs(double(sa.data_as<float>()[p]) - double(sb.data_as<float>()[p])));
        }
        check(max_err < 1.0e-6, "masked RGB leaked into structure tensor map");
        std::printf("  [PASS] Test 9 (Codex regressions: paired/fish/ST) max_st_leak=%.2e\n", max_err);
    }

    // 9d: Off-center pinhole principal point in transforms.json must recenter & auto-mask border.
    {
        const std::string dir = "/tmp/igs_wave5_pp";
        fs::remove_all(dir);
        fs::create_directories(dir + "/images");
        const uint32_t W = 64, H = 48;
        std::vector<uint8_t> rgb(size_t(W) * H * 3u, 0u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t p = (size_t(y) * W + x) * 3u;
                // Bright vertical stripe at x = 42 (where cx = 42 -> must land at center x = 31/32!).
                if (x >= 40 && x <= 44) { rgb[p] = 255u; rgb[p + 1] = 200u; rgb[p + 2] = 50u; }
            }
        }
        write_png_rgb(dir + "/images/0000.png", W, H, rgb);
        {
            std::ofstream jf(dir + "/transforms.json");
            jf << "{\n\"w\":64,\"h\":48,\"fl_x\":40,\"fl_y\":40,\"cx\":42,\"cy\":23.5,\"frames\":[\n"
               << "{\"file_path\":\"images/0000.png\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n]}\n";
        }
        auto sc = load_scene(ctx, dir);
        check(sc.undistorted_view_count == 1 && sc.train_views[0].has_mask,
              "off-center pinhole must recenter and auto-mask border");
        const uint8_t* und = sc.train_views[0].image_chw.data_as<uint8_t>();
        const uint8_t* msk = sc.train_views[0].mask_chw.data_as<uint8_t>();
        check(und[24 * W + 32] > 220u, "stripe at cx=42 should be recentered near x=32");
        check(msk[24 * W + 63] == 0u, "shifted out-of-bounds right border must be masked 0");
        fs::remove_all(dir);
    }

    // 9e: Fallback dilation mask mip must exclude ignored RGB pixels.
    {
        const std::string dir = "/tmp/igs_wave5_mipmask";
        fs::remove_all(dir);
        fs::create_directories(dir + "/images");
        fs::create_directories(dir + "/masks");
        const uint32_t W = 32, H = 32;
        std::vector<uint8_t> rgb(size_t(W) * H * 3u, 0u);
        std::vector<uint8_t> msk(size_t(W) * H, 0u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t p = size_t(y) * W + x;
                // Sparse single valid pixels (no full 2x2 valid block -> triggers dilation fallback!).
                if ((x % 2u == 0u) && (y % 2u == 0u)) {
                    msk[p] = 255u;
                    rgb[3 * p + 0] = 60u; rgb[3 * p + 1] = 180u; rgb[3 * p + 2] = 90u;
                } else {
                    // Ignored pixels filled with bright magenta contamination.
                    rgb[3 * p + 0] = 255u; rgb[3 * p + 1] = 0u; rgb[3 * p + 2] = 255u;
                }
            }
        }
        write_png_rgb(dir + "/images/0000.png", W, H, rgb);
        write_png_gray(dir + "/masks/0000.png", W, H, msk);
        {
            std::ofstream jf(dir + "/transforms.json");
            jf << "{\n\"w\":32,\"h\":32,\"camera_angle_x\":0.9,\"frames\":[\n"
               << "{\"file_path\":\"images/0000.png\",\"mask_path\":\"masks/0000.png\","
               << "\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n]}\n";
        }
        auto sc = load_scene(ctx, dir);
        const auto& v = sc.train_views[0];
        check(v.valid_pixels_half > 0u, "expected fallback valid pixels in half mip");
        const uint8_t* half_rgb = v.image_chw_half.data_as<uint8_t>();
        const uint8_t* half_msk = v.mask_chw_half.data_as<uint8_t>();
        const size_t hplane = size_t(v.width_half) * v.height_half;
        for (size_t i = 0; i < hplane; ++i) {
            if (half_msk[i] != 0u) {
                check(half_rgb[i] == 60u && half_rgb[hplane + i] == 180u && half_rgb[2 * hplane + i] == 90u,
                      "fallback mask mip RGB contaminated by ignored magenta pixels");
            }
        }
        fs::remove_all(dir);
        std::printf("  [PASS] Test 9d/9e (PP recenter + mask-avg mip)  half_valid=%u\n", v.valid_pixels_half);
    }

    // 9f: External mask must be applied before resizing RGB (zero leakage at -r 2 and non-integer widths).
    {
        const uint32_t W = 64, H = 64;
        auto make_scene = [&](const std::string& dir, uint8_t bad_r, uint8_t bad_g, uint8_t bad_b, int res_arg) {
            fs::remove_all(dir);
            fs::create_directories(dir + "/images");
            fs::create_directories(dir + "/masks");
            std::vector<uint8_t> rgb(size_t(W) * H * 3u, 0u);
            std::vector<uint8_t> msk(size_t(W) * H, 0u);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t p = size_t(y) * W + x;
                    // Odd-aligned boundary at x=31 so 2x2 and fractional downscale blocks straddle the mask edge.
                    if (x < 31u) {
                        msk[p] = 255u;
                        rgb[3 * p + 0] = 40u; rgb[3 * p + 1] = 80u; rgb[3 * p + 2] = 120u;
                    } else {
                        msk[p] = 0u;
                        rgb[3 * p + 0] = bad_r; rgb[3 * p + 1] = bad_g; rgb[3 * p + 2] = bad_b;
                    }
                }
            }
            write_png_rgb(dir + "/images/0000.png", W, H, rgb);
            write_png_gray(dir + "/masks/0000.png", W, H, msk);
            std::ofstream jf(dir + "/transforms.json");
            jf << "{\n\"w\":64,\"h\":64,\"camera_angle_x\":0.9,\"frames\":[\n"
               << "{\"file_path\":\"images/0000.png\",\"mask_path\":\"masks/0000.png\","
               << "\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n]}\n";
            jf.close();
            SceneLoadOptions opts{};
            opts.resolution = res_arg;
            return load_scene(ctx, dir, opts);
        };
        int max_diff = 0;
        for (int res_arg : {2, 48}) {
            const std::string da = "/tmp/igs_wave5_mres_a", db = "/tmp/igs_wave5_mres_b";
            auto sa = make_scene(da, 255u, 0u, 0u, res_arg);
            auto sb = make_scene(db, 0u, 255u, 255u, res_arg);
            const auto& va = sa.train_views[0];
            const auto& vb = sb.train_views[0];
            const size_t plane = size_t(va.width) * va.height;
            check(va.width == (res_arg == 2 ? 32u : 48u), "unexpected masked downscale width");
            check(std::memcmp(va.mask_chw.data(), vb.mask_chw.data(), plane) == 0, "mask mismatch across scenes");
            const uint8_t* ra = va.image_chw.data_as<uint8_t>();
            const uint8_t* rb = vb.image_chw.data_as<uint8_t>();
            const uint8_t* m = va.mask_chw.data_as<uint8_t>();
            for (size_t i = 0; i < plane; ++i) {
                if (m[i] == 0u) continue;
                for (size_t c = 0; c < 3u; ++c) {
                    max_diff = std::max(max_diff, std::abs(int(ra[c * plane + i]) - int(rb[c * plane + i])));
                }
                check(ra[i] == 40u && ra[plane + i] == 80u && ra[2 * plane + i] == 120u,
                      "masked downscale RGB contaminated by ignored pixels");
            }
            fs::remove_all(da);
            fs::remove_all(db);
        }
        check(max_diff == 0, "masked downscale was not bit-exact invariant to ignored RGB");

        // 9f-alpha: --alpha_masks downscale must ignore alpha=127 neighbors before resizing RGB.
        auto make_alpha_scene = [&](const std::string& dir, uint8_t bad_r, uint8_t bad_g, uint8_t bad_b) {
            fs::remove_all(dir);
            fs::create_directories(dir + "/images");
            std::vector<uint8_t> rgba(size_t(W) * H * 4u, 0u);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t p = size_t(y) * W + x;
                    if (x < 31u) {
                        rgba[4 * p + 0] = 40u; rgba[4 * p + 1] = 80u; rgba[4 * p + 2] = 120u; rgba[4 * p + 3] = 255u;
                    } else {
                        rgba[4 * p + 0] = bad_r; rgba[4 * p + 1] = bad_g; rgba[4 * p + 2] = bad_b; rgba[4 * p + 3] = 127u;
                    }
                }
            }
            write_png_rgba(dir + "/images/0000.png", W, H, rgba);
            std::ofstream jf(dir + "/transforms.json");
            jf << "{\n\"w\":64,\"h\":64,\"camera_angle_x\":0.9,\"frames\":[\n"
               << "{\"file_path\":\"images/0000.png\","
               << "\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n]}\n";
            jf.close();
            SceneLoadOptions opts{};
            opts.resolution = 2;
            opts.alpha_masks = true;
            opts.masks_dir = "none";
            return load_scene(ctx, dir, opts);
        };
        {
            const std::string da = "/tmp/igs_wave5_ares_a", db = "/tmp/igs_wave5_ares_b";
            auto sa = make_alpha_scene(da, 255u, 0u, 0u);
            auto sb = make_alpha_scene(db, 0u, 255u, 255u);
            const auto& va = sa.train_views[0];
            const auto& vb = sb.train_views[0];
            const size_t plane = size_t(va.width) * va.height;
            check(va.has_mask && std::memcmp(va.mask_chw.data(), vb.mask_chw.data(), plane) == 0,
                  "alpha downscale mask mismatch");
            const uint8_t* ra = va.image_chw.data_as<uint8_t>();
            const uint8_t* rb = vb.image_chw.data_as<uint8_t>();
            const uint8_t* m = va.mask_chw.data_as<uint8_t>();
            for (size_t i = 0; i < plane; ++i) {
                if (m[i] == 0u) continue;
                for (size_t c = 0; c < 3u; ++c) {
                    max_diff = std::max(max_diff, std::abs(int(ra[c * plane + i]) - int(rb[c * plane + i])));
                }
                check(std::abs(int(ra[i]) - 40) <= 1 && std::abs(int(ra[plane + i]) - 80) <= 1 &&
                      std::abs(int(ra[2 * plane + i]) - 120) <= 1,
                      "alpha downscale RGB contaminated by alpha=127 pixels");
            }
            check(max_diff == 0, "alpha downscale was not bit-exact invariant to ignored RGB");
            fs::remove_all(da);
            fs::remove_all(db);
        }

        // 9g: Streaming release during load (train keeps mips only; test releases full-res immediately).
        const std::string ds = "/tmp/igs_wave5_stream_load";
        fs::remove_all(ds);
        fs::create_directories(ds + "/images");
        fs::create_directories(ds + "/masks");
        {
            std::ofstream jf(ds + "/transforms.json");
            jf << "{\n\"w\":64,\"h\":64,\"camera_angle_x\":0.9,\"frames\":[\n";
            for (int i = 0; i < 4; ++i) {
                std::vector<uint8_t> rgb(size_t(W) * H * 3u, static_cast<uint8_t>(40 + i * 20));
                std::vector<uint8_t> msk(size_t(W) * H, 255u);
                const std::string nm = "000" + std::to_string(i) + ".png";
                write_png_rgb(ds + "/images/" + nm, W, H, rgb);
                write_png_gray(ds + "/masks/" + nm, W, H, msk);
                jf << "{\"file_path\":\"images/" << nm << "\",\"mask_path\":\"masks/" << nm << "\","
                   << "\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1," << (2.0 + 0.1 * i) << "],[0,0,0,1]]}"
                   << (i < 3 ? "," : "") << "\n";
            }
            jf << "]}\n";
        }
        SceneLoadOptions so{};
        so.eval_split = true;
        so.resolution = 2;
        so.image_cache_mb = 1;
        auto ss = load_scene(ctx, ds, so);
        check(ss.test_views.size() == 1 && ss.train_views.size() == 3, "unexpected streaming eval split");
        check(!ss.test_views[0].image_chw.valid() && !ss.test_views[0].mask_chw.valid() &&
              !ss.test_views[0].image_chw_half.valid(), "test view should release full-res and skip mips");
        for (const auto& tv : ss.train_views) {
            check(!tv.image_chw.valid() && !tv.mask_chw.valid(), "train view should release full-res during load");
            check(tv.image_chw_half.valid() && tv.image_chw_quarter.valid(), "train view should retain mips");
        }
        ViewImageCache vc(1ull * 1024ull * 1024ull);
        auto ht = vc.acquire_full_res(ctx, ss.test_views[0]);
        check(ht.img && ht.img->valid() && ht.mask && ht.mask->valid(), "cache failed to re-decode test view");
        fs::remove_all(ds);
        std::printf("  [PASS] Test 9f/9g (mask-before-resize + stream)   max_diff=%d\n", max_diff);
    }

    // 9h: OPENCV_FISHEYE transforms.json must inherit global k3/k4 even when p1/p2 placeholders exist.
    {
        const std::string dir = "/tmp/igs_wave5_fish_global";
        fs::remove_all(dir);
        fs::create_directories(dir + "/images");
        const uint32_t W = 32, H = 32;
        std::vector<uint8_t> rgb(size_t(W) * H * 3u, 128u);
        write_png_rgb(dir + "/images/0000.png", W, H, rgb);
        {
            std::ofstream jf(dir + "/transforms.json");
            jf << "{\n\"w\":32,\"h\":32,\"fl_x\":24,\"fl_y\":24,\"cx\":15.5,\"cy\":15.5,"
               << "\"camera_model\":\"OPENCV_FISHEYE\","
               << "\"k1\":0.0,\"k2\":0.0,\"k3\":0.15,\"k4\":0.02,\"p1\":0.0,\"p2\":0.0,"
               << "\"frames\":[\n"
               << "{\"file_path\":\"images/0000.png\",\"transform_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n]}\n";
        }
        auto sc = load_scene(ctx, dir);
        const auto& v = sc.train_views[0];
        check(v.dist_model_id == 5, "expected OPENCV_FISHEYE model id 5");
        check(std::fabs(v.dist_params[2] - 0.15) < 1e-9 && std::fabs(v.dist_params[3] - 0.02) < 1e-9,
              "global k3/k4 were overridden by p1/p2 placeholders");
        fs::remove_all(dir);
        std::printf("  [PASS] Test 9h (fisheye global k3/k4 select)    k3=%.2f  k4=%.2f\n",
                    v.dist_params[2], v.dist_params[3]);
    }
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("InstantGS Metal Wave 5 Test Suite on %s\n\n", ctx.device_name().c_str());
        test_1_masked_loss_parity_and_fd(ctx);
        test_2_masked_ssim_psnr(ctx);
        test_3_masked_training_ignores_occluder(ctx);
        test_4_undistortion_and_border_mask(ctx);
        test_5_transforms_json_and_mask_mips(ctx);
        test_6_appearance_fd_and_exposure(ctx);
        test_7_opacity_regularization(ctx);
        test_8_low_vram_lru_parity(ctx);
        test_9_codex_wave5_regressions(ctx);
        std::printf("\nALL WAVE 5 TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
