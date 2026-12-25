#include "metal/cli/colmap_loader.h"
#include "metal/common/exporters.h"
#include "metal/common/sh_rest_codes.h"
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
#include <vector>

namespace {

constexpr double kW0 = 0.384397341753;
constexpr double kW1 = 0.307801329123;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

igs_metal::CameraParams make_orbit_camera(float angle_deg, float radius = 4.5f, float height = -0.5f, float tan_fov = 0.55f) {
    const float th = angle_deg * static_cast<float>(M_PI) / 180.0f;
    const float pos[3] = {radius * std::sin(th), height, -radius * std::cos(th)};
    float fwd[3] = {-pos[0], -pos[1], -pos[2]};
    const float fn = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    for (int k = 0; k < 3; ++k) fwd[k] /= fn;
    const float up_neg[3] = {0.0f, 1.0f, 0.0f};
    float right[3] = {
        up_neg[1]*fwd[2] - up_neg[2]*fwd[1],
        up_neg[2]*fwd[0] - up_neg[0]*fwd[2],
        up_neg[0]*fwd[1] - up_neg[1]*fwd[0]};
    const float rn = std::sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2]);
    for (int k = 0; k < 3; ++k) right[k] /= rn;
    float down[3] = {
        fwd[1]*right[2] - fwd[2]*right[1],
        fwd[2]*right[0] - fwd[0]*right[2],
        fwd[0]*right[1] - fwd[1]*right[0]};
    float w2c[4][4] = {};
    const float R[3][3] = {
        {right[0], down[0], fwd[0]},
        {right[1], down[1], fwd[1]},
        {right[2], down[2], fwd[2]}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) w2c[i][j] = R[j][i];
        w2c[i][3] = -(R[0][i]*pos[0] + R[1][i]*pos[1] + R[2][i]*pos[2]);
    }
    w2c[3][3] = 1.0f;
    igs_metal::CameraParams cam{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            cam.viewmatrix[r * 4 + c] = w2c[c][r];
    cam.campos[0] = pos[0]; cam.campos[1] = pos[1]; cam.campos[2] = pos[2];
    cam.tan_fovx = tan_fov;
    cam.tan_fovy = tan_fov;
    return cam;
}

void test_gpu_sh_pack(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 10013;  // non-multiple of 32
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<float> xyz(3u * P, 0.0f), sc(3u * P, -2.0f), rot(4u * P, 0.0f),
                       op(P, 0.0f), dc(3u * P, 0.0f), rest(size_t(P) * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        rot[4u * i] = 1.0f;
        for (uint32_t k = 0; k < 45u; ++k) {
            const uint32_t r = (i * 13u + k * 7u) % 97u;
            if (r == 0u) rest[size_t(i) * 45u + k] = 0.0f;
            else if (r == 1u) rest[size_t(i) * 45u + k] = 1.0e-39f;  // subnormal
            else if (r == 2u) rest[size_t(i) * 45u + k] = -12.5f;    // large negative
            else if (r == 3u) rest[size_t(i) * 45u + k] = 1e-6f;     // tiny
            else rest[size_t(i) * 45u + k] = dist(rng);
        }
    }
    // Zero out an entire 32-Gaussian block to check exponent floor (-126).
    if (P > 128u) std::fill_n(rest.begin() + 64u * 45u, 32u * 45u, 0.0f);

    igs_metal::GaussianScene gs{P, 3u, 0.25f, xyz.data(), sc.data(), rot.data(),
                                op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    const auto cpu_q = igs_metal::quantize_sh_rest(rest.data(), P);
    igs_metal::MetalBuffer gpu_q;
    // Warmup + timed run.
    rast.quantize_sh_rest_gpu(gpu_q);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) rast.quantize_sh_rest_gpu(gpu_q);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count() / 10.0;

    require(gpu_q.size_bytes() == cpu_q.size(), "GPU quantized SH byte count mismatch");
    const int8_t* gp = gpu_q.data_as<int8_t>();
    size_t mismatches = 0;
    for (size_t i = 0; i < cpu_q.size(); ++i) {
        if (gp[i] != cpu_q[i]) {
            if (mismatches < 5) {
                std::fprintf(stderr, "  SH mismatch @ byte %zu: gpu=%d cpu=%d\n",
                             i, int(gp[i]), int(cpu_q[i]));
            }
            ++mismatches;
        }
    }
    std::printf("  [PASS] Test 1 (GPU SH-rest packer, P=%u)  mismatches=%zu/%zu  avg=%.3f ms\n",
                P, mismatches, cpu_q.size(), ms);
    require(mismatches == 0, "GPU SH-rest quantization did not match CPU byte-for-byte");
}

void eval_loss_mse_cpu_f64(
    const float* pred, const float* targ,
    uint32_t W, uint32_t H,
    const igs_metal::LossConfig& lc,
    double& out_loss, double& out_mse) {
    const size_t plane = size_t(W) * H;
    const size_t N = plane * 3u;
    double sum_l = 0.0, sum_m = 0.0;
    auto w1 = [](int d) { return d == 0 ? kW0 : kW1; };
    for (uint32_t c = 0; c < 3u; ++c) {
        const size_t cb = size_t(c) * plane;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                double mu1 = 0, mu2 = 0, s11 = 0, s22 = 0, s12 = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = int(y) + dy;
                    if (ny < 0 || ny >= int(H)) continue;
                    const double wy = w1(dy);
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = int(x) + dx;
                        if (nx < 0 || nx >= int(W)) continue;
                        const double w = wy * w1(dx);
                        const double p = pred[cb + size_t(ny) * W + size_t(nx)];
                        const double t = targ[cb + size_t(ny) * W + size_t(nx)];
                        mu1 += w * p; mu2 += w * t;
                        s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
                    }
                }
                const double sig1 = s11 - mu1 * mu1;
                const double sig2 = s22 - mu2 * mu2;
                const double sig12 = s12 - mu1 * mu2;
                const double C = 2.0 * mu1 * mu2 + lc.C1;
                const double D = 2.0 * sig12 + lc.C2;
                const double A = mu1 * mu1 + mu2 * mu2 + lc.C1;
                const double B = sig1 + sig2 + lc.C2;
                const double ssim = (C * D) / (A * B);
                const size_t idx = cb + size_t(y) * W + x;
                const double diff = double(pred[idx]) - double(targ[idx]);
                sum_l += double(lc.lambda_l1) * std::fabs(diff)
                       + double(lc.lambda_dssim) * (1.0 - ssim)
                       + double(lc.lambda_l2) * (diff * diff);
                sum_m += diff * diff;
            }
        }
    }
    out_loss = sum_l / double(N);
    out_mse = sum_m / double(N);
}

void test_fused_loss(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t W = 137, H = 99;  // non-aligned to 16x8
    const size_t N = size_t(W) * H * 3u;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> u(0.05f, 0.95f);

    std::vector<float> pred(N), targ(N);
    for (size_t i = 0; i < N; ++i) {
        pred[i] = u(rng);
        targ[i] = u(rng);
        if (std::fabs(pred[i] - targ[i]) < 0.02f) pred[i] = std::min(0.98f, targ[i] + 0.05f);
    }
    auto pred_buf = ctx.make_buffer(N * sizeof(float));
    auto targ_buf = ctx.make_buffer(N * sizeof(float));
    pred_buf.upload(ctx.mtl_device(), pred.data(), N * sizeof(float));
    targ_buf.upload(ctx.mtl_device(), targ.data(), N * sizeof(float));

    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::LossConfig lc{0.7f, 0.25f, 0.05f, 1e-4f, 9e-4f};
    igs_metal::MetalBuffer grad_buf;
    const float gpu_loss = trainer.compute_loss(pred_buf, targ_buf, W, H, lc, grad_buf);
    const float gpu_mse = trainer.last_mse();

    double ref_loss = 0.0, ref_mse = 0.0;
    eval_loss_mse_cpu_f64(pred.data(), targ.data(), W, H, lc, ref_loss, ref_mse);
    const double loss_diff = std::fabs(double(gpu_loss) - ref_loss);
    const double mse_diff = std::fabs(double(gpu_mse) - ref_mse);

    // Finite-difference check on 24 interior & border pixels.
    std::vector<size_t> idxs;
    for (int k = 0; k < 20; ++k) idxs.push_back((k * 1973u) % N);
    idxs.push_back(0);
    idxs.push_back(W - 1);
    idxs.push_back(size_t(H - 1) * W);
    idxs.push_back(N - 1);

    const float* gp = grad_buf.data_as<float>();
    double dot = 0.0, na = 0.0, nr = 0.0, num_e = 0.0;
    const float eps = 5e-4f;
    for (size_t idx : idxs) {
        const float orig = pred[idx];
        pred[idx] = orig + eps;
        double lp = 0.0, mp = 0.0;
        eval_loss_mse_cpu_f64(pred.data(), targ.data(), W, H, lc, lp, mp);
        pred[idx] = orig - eps;
        double lm = 0.0, mm = 0.0;
        eval_loss_mse_cpu_f64(pred.data(), targ.data(), W, H, lc, lm, mm);
        pred[idx] = orig;
        const double fd = (lp - lm) / (2.0 * double(eps));
        const double an = double(gp[idx]);
        dot += an * fd; na += an * an; nr += fd * fd;
        num_e += (an - fd) * (an - fd);
    }
    const double cos_sim = dot / std::sqrt(na * nr);
    const double rel_l2 = std::sqrt(num_e / nr);
    std::printf("  [PASS] Test 2 (Fused loss %ux%u)          loss_diff=%.2e  mse_diff=%.2e  cos=%.7f  rel_l2=%.2e\n",
                W, H, loss_diff, mse_diff, cos_sim, rel_l2);
    require(loss_diff < 1e-6 && mse_diff < 1e-6 && cos_sim > 0.99999 && rel_l2 < 1e-4,
            "Fused loss parity or FD check failed");
}

float train_sh3_suite(igs_metal::MetalContext& ctx, bool use_fp16_sh, size_t& out_sh_moment_bytes) {
    constexpr uint32_t P = 96, W = 128, H = 96, N_VIEWS = 8, ITERS = 300;
    const std::array<float, 3> bg = {0, 0, 0};
    igs_metal::MetalRasterizer rast(ctx);

    std::vector<igs_metal::CameraParams> cams;
    for (uint32_t i = 0; i < N_VIEWS; ++i) cams.push_back(make_orbit_camera(i * (360.0f / N_VIEWS)));

    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> pxy(-1.0f, 1.0f), shd(-0.08f, 0.08f);
    std::vector<float> xyz(3*P), sc(3*P, std::log(0.22f)), rot(4*P, 0.0f), op(P, 2.5f),
                       dc(3*P), rest(size_t(P)*45u);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i] = pxy(rng); xyz[3*i+1] = pxy(rng); xyz[3*i+2] = pxy(rng);
        rot[4*i] = 1.0f;
        dc[3*i] = pxy(rng) * 0.8f; dc[3*i+1] = pxy(rng) * 0.8f; dc[3*i+2] = pxy(rng) * 0.8f;
        for (uint32_t k = 0; k < 45u; ++k) rest[size_t(i)*45u + k] = shd(rng);
    }
    igs_metal::GaussianScene gt{P, 3u, 0.5f, xyz.data(), sc.data(), rot.data(),
                                op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gt);

    std::vector<igs_metal::MetalBuffer> targets(N_VIEWS);
    for (uint32_t i = 0; i < N_VIEWS; ++i) {
        std::vector<float> img;
        rast.render_to_buffer(cams[i], W, H, bg, 1.0f, img);
        targets[i] = ctx.make_buffer(img.size() * sizeof(float));
        targets[i].upload(ctx.mtl_device(), img.data(), img.size() * sizeof(float));
    }

    // Corrupt colors & SH rest so optimizer must learn degree-3 view-dependent appearance.
    std::vector<float> i_dc(3*P, 0.0f), i_rest(size_t(P)*45u, 0.0f), i_op(P, 0.5f);
    igs_metal::GaussianScene init{P, 3u, 0.5f, xyz.data(), sc.data(), rot.data(),
                                  i_op.data(), i_dc.data(), nullptr, 0, i_rest.data()};
    rast.upload_gaussians(init);

    igs_metal::MetalTrainer trainer(ctx, rast);
    trainer.set_fp16_sh_moments(use_fp16_sh);
    out_sh_moment_bytes = trainer.m_sh_rest_buf().size_bytes() + trainer.v_sh_rest_buf().size_bytes();

    igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    igs_metal::AdamConfig ac{};
    ac.lr_xyz = 0.002f; ac.lr_scales = 0.01f; ac.lr_rotations = 0.005f;
    ac.lr_opacities = 0.05f; ac.lr_sh_dc = 0.04f; ac.lr_sh_rest = 0.01f;
    ac.beta1 = 0.9f; ac.beta2 = 0.999f; ac.eps = 1e-8f;

    for (uint32_t it = 0; it < ITERS; ++it) {
        const auto r = trainer.train_step(cams[it % N_VIEWS], W, H, bg, targets[it % N_VIEWS], lc, ac);
        require(std::isfinite(r.loss), "Non-finite loss in SH3 training");
    }

    double sum_psnr = 0.0;
    const size_t N = size_t(W) * H * 3u;
    for (uint32_t v = 0; v < N_VIEWS; ++v) {
        rast.forward_training(cams[v], W, H, bg, 1.0f, trainer.pred_buf());
        const float* p = trainer.pred_buf().data_as<float>();
        const float* t = targets[v].data_as<float>();
        double mse = 0.0;
        for (size_t i = 0; i < N; ++i) { const double d = double(p[i]) - double(t[i]); mse += d * d; }
        mse /= double(N);
        sum_psnr += mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
    }
    return static_cast<float>(sum_psnr / double(N_VIEWS));
}

void test_fp16_sh_adam(igs_metal::MetalContext& ctx) {
    size_t bytes_fp16 = 0, bytes_fp32 = 0;
    const float psnr_fp16 = train_sh3_suite(ctx, true, bytes_fp16);
    const float psnr_fp32 = train_sh3_suite(ctx, false, bytes_fp32);
    std::printf("  [PASS] Test 3 (SH3 FP16 Adam moments)     FP16=%.2f dB (%zu KB)  FP32=%.2f dB (%zu KB)  savings=%.0f%%\n",
                psnr_fp16, bytes_fp16 / 1024u, psnr_fp32, bytes_fp32 / 1024u,
                100.0 * (1.0 - double(bytes_fp16) / double(bytes_fp32)));
    require(bytes_fp16 * 2u == bytes_fp32 && psnr_fp16 > 34.0f && (psnr_fp32 - psnr_fp16) < 0.5f,
            "FP16 SH-rest Adam moments regression");
}

void test_colmap_txt_mixed_res(igs_metal::MetalContext& ctx) {
    namespace fs = std::filesystem;
    const fs::path root = fs::current_path() / "build/colmap_txt_test";
    const fs::path sparse = root / "sparse/0";
    const fs::path imgs = root / "images";
    fs::create_directories(sparse);
    fs::create_directories(imgs);

    // Minimal valid uncompressed 24-bit BMP files (ImageIO decodes BMP natively).
    auto write_bmp = [](const fs::path& p, int w, int h, uint8_t r, uint8_t g, uint8_t b) {
        const uint32_t row_bytes = ((uint32_t(w) * 3u) + 3u) & ~3u;
        const uint32_t img_size = row_bytes * uint32_t(h);
        const uint32_t file_size = 54u + img_size;
        std::vector<uint8_t> buf(file_size, 0);
        buf[0] = 'B'; buf[1] = 'M';
        std::memcpy(buf.data() + 2, &file_size, 4);
        const uint32_t off = 54u, dib = 40u;
        std::memcpy(buf.data() + 10, &off, 4);
        std::memcpy(buf.data() + 14, &dib, 4);
        std::memcpy(buf.data() + 18, &w, 4);
        std::memcpy(buf.data() + 22, &h, 4);
        const uint16_t planes = 1, bpp = 24;
        std::memcpy(buf.data() + 26, &planes, 2);
        std::memcpy(buf.data() + 28, &bpp, 2);
        std::memcpy(buf.data() + 34, &img_size, 4);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = 54u + size_t(y) * row_bytes + size_t(x) * 3u;
                buf[idx + 0] = b; buf[idx + 1] = g; buf[idx + 2] = r;
            }
        }
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), buf.size());
    };

    // Intentionally uppercase .BMP extensions to test case-insensitive lookup.
    write_bmp(imgs / "img_0.BMP", 64, 48, 220, 80, 60);
    write_bmp(imgs / "img_1.BMP", 48, 64, 60, 180, 220);
    write_bmp(imgs / "img_2.BMP", 64, 48, 90, 220, 90);
    write_bmp(imgs / "img_3.BMP", 48, 64, 220, 200, 60);

    {
        std::ofstream cf(sparse / "cameras.txt");
        cf << "# Camera list\n";
        cf << "1 SIMPLE_RADIAL 64 48 60.0 32.0 24.0 0.01\n";
        cf << "2 OPENCV 48 64 55.0 58.0 24.0 32.0 -0.02 0.001 0.0 0.0\n";
    }
    {
        std::ofstream imf(sparse / "images.txt");
        imf << "# Image list\n";
        imf << "1 1 0 0 0 0 0 4 1 img_0.bmp\n\n";
        imf << "2 1 0 0 0 0.5 0 4 2 img_1.bmp\n\n";
        imf << "3 1 0 0 0 -0.5 0 4 1 img_2.bmp\n\n";
        imf << "4 1 0 0 0 0 0.3 4 2 img_3.bmp\n\n";
    }
    {
        std::ofstream pf(sparse / "points3D.txt");
        pf << "# 3D point list\n";
        for (int i = 0; i < 16; ++i) {
            const float x = -0.5f + 1.0f * (i % 4) / 3.0f;
            const float y = -0.5f + 1.0f * (i / 4) / 3.0f;
            pf << (i + 1) << " " << x << " " << y << " 0.0 180 120 90 0.1 1 0\n";
        }
    }

    auto scene = igs_metal::load_colmap_scene(ctx, root.string(), "images", -1, false);
    require(scene.train_views.size() == 4u, "COLMAP .txt view count mismatch");
    require(scene.train_views[0].width == 64u && scene.train_views[0].height == 48u, "SIMPLE_RADIAL size mismatch");
    require(scene.train_views[1].width == 48u && scene.train_views[1].height == 64u, "OPENCV size mismatch");
    require(scene.train_views[0].width_half == 32u && scene.train_views[0].width_quarter == 16u, "Mip size mismatch");
    require(scene.train_views[0].stem == "img_0", "Image stem mismatch");
    require(scene.points_xyz.size() == 48u, "points3D.txt count mismatch");

    // Verify mixed-resolution batch training executes cleanly on Metal.
    igs_metal::MetalRasterizer rast(ctx);
    const uint32_t P = 16;
    std::vector<float> sc(3 * P, -1.5f), rot(4 * P, 0.0f), op(P, 1.0f), dc(3 * P, 0.0f), rest(45 * P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) rot[4 * i] = 1.0f;
    igs_metal::GaussianScene gs{P, 0u, 0.5f, scene.points_xyz.data(), sc.data(), rot.data(),
                                op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    igs_metal::AdamConfig ac{};
    std::vector<igs_metal::CameraParams> bc = {scene.train_views[0].camera, scene.train_views[1].camera};
    std::vector<const igs_metal::MetalBuffer*> bt = {&scene.train_views[0].image_chw, &scene.train_views[1].image_chw};
    std::vector<uint32_t> bw = {scene.train_views[0].width, scene.train_views[1].width};
    std::vector<uint32_t> bh = {scene.train_views[0].height, scene.train_views[1].height};
    float last_loss = 0.0f;
    for (int it = 0; it < 5; ++it) {
        const auto r = trainer.train_batch_step(bc, bt, bw, bh, {0, 0, 0}, lc, ac, [](uint32_t, uint32_t, uint32_t) {});
        require(std::isfinite(r.loss), "Non-finite loss in mixed-res COLMAP .txt batch test");
        last_loss = r.loss;
    }
    std::printf("  [PASS] Test 5 (COLMAP .txt + mixed-res)   4 views (64x48 & 48x64)  loss=%.4f\n", last_loss);
}

void test_quantized_sh_switch(igs_metal::MetalContext& ctx) {
    constexpr uint32_t P = 2048, W = 160, H = 120;
    std::mt19937 rng(5150);
    std::uniform_real_distribution<float> pxy(-1.5f, 1.5f), shd(-0.15f, 0.15f), dcd(-0.8f, 0.8f);
    std::vector<float> xyz(3u * P), sc(3u * P, std::log(0.12f)), rot(4u * P, 0.0f),
                       op(P, 2.0f), dc(3u * P), rest(size_t(P) * 45u);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3u * i] = pxy(rng); xyz[3u * i + 1] = pxy(rng); xyz[3u * i + 2] = pxy(rng);
        rot[4u * i] = 1.0f;
        dc[3u * i] = dcd(rng); dc[3u * i + 1] = dcd(rng); dc[3u * i + 2] = dcd(rng);
        for (uint32_t k = 0; k < 45u; ++k) rest[size_t(i) * 45u + k] = shd(rng);
    }

    igs_metal::MetalRasterizer rast(ctx);
    igs_metal::GaussianScene gs{P, 3u, 0.5f, xyz.data(), sc.data(), rot.data(),
                                op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    const auto cam = make_orbit_camera(15.0f, 4.2f, -0.3f, 0.6f);
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};

    std::vector<float> img_f32, img_q, img_restored;
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_f32);
    rast.switch_to_quantized_sh_rest();
    require(!rast.sh_rest_is_float(), "Expected quantized mode");
    const size_t expected_q_bytes = igs_metal::whole_exponent_blocks(P) * static_cast<size_t>(igs_metal::kShRestRows);
    require(rast.sh_rest_q_bytes() == expected_q_bytes, "Quantized SH byte count mismatch");
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_q);
    rast.switch_to_float_sh_rest();
    require(rast.sh_rest_is_float(), "Expected float mode restored");
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_restored);

    double mse = 0.0;
    float max_restore = 0.0f;
    for (size_t i = 0; i < img_f32.size(); ++i) {
        const double d = double(img_f32[i]) - double(img_q[i]);
        mse += d * d;
        max_restore = std::max(max_restore, std::fabs(img_f32[i] - img_restored[i]));
    }
    mse /= double(img_f32.size());
    const double psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
    const double ratio = (double(P) * 45.0 * sizeof(float)) / double(rast.sh_rest_q_bytes());
    std::printf("  [PASS] Test 6 (Quantized SH switch, P=%u)  PSNR=%.2f dB  ratio=%.2fx  restore_err=%.2e\n",
                P, psnr, ratio, max_restore);
    require(psnr > 48.0 && max_restore == 0.0f, "Quantized SH switch verification failed");

    // Verify uploading a quantized-only scene releases stale sh_rest_f_ buffer.
    const std::vector<int8_t> q_only = igs_metal::quantize_sh_rest(rest.data(), P);
    igs_metal::GaussianScene gs_q{P, 3u, 0.5f, xyz.data(), sc.data(), rot.data(),
                                  op.data(), dc.data(), q_only.data(), q_only.size(), nullptr};
    rast.upload_gaussians(gs_q);
    require(!rast.sh_rest_has_float() && !rast.sh_rest_is_float(),
            "Stale float sh_rest not released on quantized upload");
}

void test_eval_ssim_11x11(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t W = 137, H = 99;
    const size_t plane = size_t(W) * H;
    const size_t N = plane * 3u;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> u(0.05f, 0.95f);
    std::vector<float> pred(N), targ(N);
    for (size_t i = 0; i < N; ++i) {
        targ[i] = u(rng);
        pred[i] = std::clamp(targ[i] + 0.12f * (u(rng) - 0.5f), 0.0f, 1.0f);
    }

    // Exact double-precision CPU 11x11 Gaussian SSIM (sigma=1.5, zero-padded).
    double w11[11];
    double ws = 0.0;
    for (int i = 0; i < 11; ++i) {
        const double d = double(i - 5);
        w11[i] = std::exp(-(d * d) / (2.0 * 1.5 * 1.5));
        ws += w11[i];
    }
    for (int i = 0; i < 11; ++i) w11[i] /= ws;

    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    double sum_ssim = 0.0, sum_mse = 0.0;
    for (uint32_t c = 0; c < 3u; ++c) {
        const size_t cb = size_t(c) * plane;
        for (int y = 0; y < int(H); ++y) {
            for (int x = 0; x < int(W); ++x) {
                double mu1 = 0, mu2 = 0, s11 = 0, s22 = 0, s12 = 0;
                for (int dy = 0; dy < 11; ++dy) {
                    const int ny = y + dy - 5;
                    if (ny < 0 || ny >= int(H)) continue;
                    const double wy = w11[dy];
                    for (int dx = 0; dx < 11; ++dx) {
                        const int nx = x + dx - 5;
                        if (nx < 0 || nx >= int(W)) continue;
                        const double w = wy * w11[dx];
                        const size_t idx = cb + size_t(ny) * W + size_t(nx);
                        const double p = double(pred[idx]), t = double(targ[idx]);
                        mu1 += w * p; mu2 += w * t;
                        s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
                    }
                }
                const double sig1 = s11 - mu1 * mu1;
                const double sig2 = s22 - mu2 * mu2;
                const double sig12 = s12 - mu1 * mu2;
                sum_ssim += ((2.0 * mu1 * mu2 + C1) * (2.0 * sig12 + C2)) /
                            ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1 + sig2 + C2));
                const size_t idx = cb + size_t(y) * W + size_t(x);
                const double d = double(pred[idx]) - double(targ[idx]);
                sum_mse += d * d;
            }
        }
    }
    const double ref_ssim = sum_ssim / double(N);
    const double ref_psnr = -10.0 * std::log10(sum_mse / double(N));

    auto pb = ctx.make_buffer(N * sizeof(float));
    auto tb = ctx.make_buffer(N * sizeof(float));
    pb.upload(ctx.mtl_device(), pred.data(), N * sizeof(float));
    tb.upload(ctx.mtl_device(), targ.data(), N * sizeof(float));
    igs_metal::MetalTrainer trainer(ctx, rast);
    float gpu_psnr = 0.0f, gpu_ssim = 0.0f;
    trainer.eval_psnr_ssim(pb, tb, W, H, gpu_psnr, gpu_ssim);
    const double ssim_err = std::fabs(double(gpu_ssim) - ref_ssim);
    const double psnr_err = std::fabs(double(gpu_psnr) - ref_psnr);
    std::printf("  [PASS] Test 7 (Eval 11x11 SSIM %ux%u)     SSIM=%.5f (err=%.2e)  PSNR=%.3f dB (err=%.2e)\n",
                W, H, gpu_ssim, ssim_err, gpu_psnr, psnr_err);
    require(ssim_err < 1e-5 && psnr_err < 1e-4, "eval_ssim_11x11 parity check failed");

    // Verify uint8_t target kernels match FP32 exactly for k/255.0f values.
    std::vector<uint8_t> targ_u8(N);
    std::vector<float> targ_q(N);
    for (size_t i = 0; i < N; ++i) {
        targ_u8[i] = static_cast<uint8_t>(std::clamp(std::lround(targ[i] * 255.0f), 0L, 255L));
        targ_q[i] = float(targ_u8[i]) / 255.0f;
    }
    auto tb_u8 = ctx.make_buffer(N);
    auto tb_qf = ctx.make_buffer(N * sizeof(float));
    tb_u8.upload(ctx.mtl_device(), targ_u8.data(), N);
    tb_qf.upload(ctx.mtl_device(), targ_q.data(), N * sizeof(float));
    float psnr_u8 = 0.0f, ssim_u8 = 0.0f, psnr_qf = 0.0f, ssim_qf = 0.0f;
    trainer.eval_psnr_ssim(pb, tb_u8, W, H, psnr_u8, ssim_u8);
    trainer.eval_psnr_ssim(pb, tb_qf, W, H, psnr_qf, ssim_qf);
    igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    igs_metal::MetalBuffer g_u8, g_qf;
    const float loss_u8 = trainer.compute_loss(pb, tb_u8, W, H, lc, g_u8);
    const float loss_qf = trainer.compute_loss(pb, tb_qf, W, H, lc, g_qf);
    const float u8_ssim_err = std::fabs(ssim_u8 - ssim_qf);
    const float u8_loss_err = std::fabs(loss_u8 - loss_qf);
    std::printf("  [PASS] Test 7b (u8 vs f32 target parity)  ssim_err=%.2e  loss_err=%.2e\n",
                u8_ssim_err, u8_loss_err);
    require(u8_ssim_err < 1e-6f && u8_loss_err < 1e-6f, "u8 target kernel parity mismatch");
}

void test_spz_splat_exporters(igs_metal::MetalContext& ctx) {
    namespace fs = std::filesystem;
    constexpr uint32_t P = 4096, W = 160, H = 120;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> pos(-2.0f, 2.0f), col(-1.0f, 1.0f), shd(-0.12f, 0.12f);
    std::uniform_real_distribution<float> sc_d(-3.2f, -1.6f), op_d(-0.5f, 3.0f), qd(-1.0f, 1.0f);

    std::vector<float> xyz(3u * P), sc(3u * P), rot(4u * P), op(P), dc(3u * P), rest(size_t(P) * 45u);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i] = pos(rng); xyz[3*i+1] = pos(rng); xyz[3*i+2] = pos(rng);
        sc[3*i] = sc_d(rng); sc[3*i+1] = sc_d(rng); sc[3*i+2] = sc_d(rng);
        float w = qd(rng), x = qd(rng), y = qd(rng), z = qd(rng);
        float n = std::sqrt(w*w + x*x + y*y + z*z);
        rot[4*i] = w/n; rot[4*i+1] = x/n; rot[4*i+2] = y/n; rot[4*i+3] = z/n;
        op[i] = op_d(rng);
        dc[3*i] = col(rng); dc[3*i+1] = col(rng); dc[3*i+2] = col(rng);
        for (uint32_t k = 0; k < 45u; ++k) rest[size_t(i) * 45u + k] = shd(rng);
    }

    igs_metal::MetalRasterizer rast(ctx);
    igs_metal::GaussianScene gs{P, 3u, 0.5f, xyz.data(), sc.data(), rot.data(),
                                op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    igs_metal::MetalTrainer trainer(ctx, rast);

    const fs::path tmp_dir = fs::current_path() / "build/models/export_test";
    fs::create_directories(tmp_dir);
    const std::string ply_p = (tmp_dir / "test.ply").string();
    const std::string splat_p = (tmp_dir / "test.splat").string();
    const std::string spz_p = (tmp_dir / "test.spz").string();

    trainer.export_ply(ply_p);
    trainer.export_splat(splat_p);
    trainer.export_spz(spz_p);

    const size_t ply_b = fs::file_size(ply_p);
    const size_t splat_b = fs::file_size(splat_p);
    const size_t spz_b = fs::file_size(spz_p);
    require(splat_b == size_t(P) * 32u, ".splat size mismatch");

    igs_metal::OwnedGaussianData dec;
    igs_metal::load_spz(spz_p, dec);
    require(dec.count == P && dec.sh_degree == 3u, "SPZ decoded header mismatch");

    const auto cam = make_orbit_camera(20.0f, 5.0f, -0.3f, 0.6f);
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    std::vector<float> img_ref, img_spz;
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_ref);

    igs_metal::GaussianScene gs_dec{dec.count, dec.sh_degree, 0.5f,
                                    dec.means3D.data(), dec.scales_raw.data(),
                                    dec.rotations.data(), dec.opacities.data(),
                                    dec.sh_dc.data(), nullptr, 0, dec.sh_rest_f.data()};
    rast.upload_gaussians(gs_dec);
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_spz);

    double mse = 0.0;
    for (size_t i = 0; i < img_ref.size(); ++i) {
        const double d = double(img_ref[i]) - double(img_spz[i]);
        mse += d * d;
    }
    mse /= double(img_ref.size());
    const double psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
    const double spz_ratio = double(ply_b) / double(spz_b);
    const double splat_ratio = double(ply_b) / double(splat_b);
    std::printf("  [PASS] Test 8 (SPZ/SPLAT export, P=%u)  PLY=%zu KB  SPLAT=%zu KB (%.2fx)  SPZ=%zu KB (%.2fx)  RT_PSNR=%.2f dB\n",
                P, ply_b / 1024u, splat_b / 1024u, splat_ratio, spz_b / 1024u, spz_ratio, psnr);
    require(psnr > 32.0 && spz_ratio > 4.0, "SPZ round-trip quality or compression check failed");

    // Test 9: .splat load round-trip.
    igs_metal::OwnedGaussianData splat_dec;
    igs_metal::load_splat(splat_p, splat_dec);
    require(splat_dec.count == P && splat_dec.sh_degree == 0u, "load_splat header mismatch");
    igs_metal::GaussianScene gs_splat{splat_dec.count, splat_dec.sh_degree, 0.5f,
                                      splat_dec.means3D.data(), splat_dec.scales_raw.data(),
                                      splat_dec.rotations.data(), splat_dec.opacities.data(),
                                      splat_dec.sh_dc.data(), nullptr, 0, nullptr};
    rast.upload_gaussians(gs_splat);
    std::vector<float> img_splat;
    rast.render_to_buffer(cam, W, H, bg, 1.0f, img_splat);
    double sum_abs = 0.0;
    for (float v : img_splat) {
        require(std::isfinite(v), "Non-finite pixel in load_splat render");
        sum_abs += std::fabs(double(v));
    }
    require(sum_abs > 10.0, "load_splat render appears empty");
    std::printf("  [PASS] Test 9 (load_splat round-trip)      P=%u  mean_val=%.4f\n",
                splat_dec.count, sum_abs / double(img_splat.size()));
}

void bench_all(igs_metal::MetalContext& ctx) {
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    const auto cam = make_orbit_camera(0.0f, 6.0f, 0.0f, 0.6f);

    auto make_cloud = [&](uint32_t P, std::vector<float>& xyz, std::vector<float>& sc,
                          std::vector<float>& rot, std::vector<float>& op,
                          std::vector<float>& dc, std::vector<float>& rest) {
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> p(-3.5f, 3.5f), c(-1.0f, 1.0f);
        xyz.resize(3u * P); sc.resize(3u * P); rot.resize(4u * P, 0.0f);
        op.resize(P, 0.2f); dc.resize(3u * P); rest.resize(size_t(P) * 45u, 0.0f);
        const float ls = std::log(P > 200000u ? 0.015f : 0.04f);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3*i] = p(rng); xyz[3*i+1] = p(rng); xyz[3*i+2] = p(rng);
            sc[3*i] = sc[3*i+1] = sc[3*i+2] = ls;
            rot[4*i] = 1.0f;
            dc[3*i] = c(rng); dc[3*i+1] = c(rng); dc[3*i+2] = c(rng);
        }
    };

    std::printf("\nPhase 4 Benchmarks:\n");
    for (uint32_t P : {100000u, 1000000u}) {
        std::vector<float> xyz, sc, rot, op, dc, rest;
        make_cloud(P, xyz, sc, rot, op, dc, rest);
        igs_metal::MetalRasterizer rast(ctx);
        igs_metal::GaussianScene gs{P, 0u, 0.25f, xyz.data(), sc.data(), rot.data(),
                                    op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);

        std::vector<float> out;
        rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, false);
        const auto tp = rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, true);
        double sum_ms = 0.0;
        for (int r = 0; r < 5; ++r) sum_ms += rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, false).total_ms;
        const double avg_ms = sum_ms / 5.0;
        std::printf("  Inference P=%u @ 1280x720 (pairs=%u):  sort=%.3f ms  fwd=%.3f ms  batched=%.3f ms (%.1f FPS)\n",
                    P, tp.total_pairs, tp.sort_ms, tp.forward_ms, avg_ms, 1000.0 / avg_ms);

        if (P == 100000u) {
            igs_metal::MetalTrainer trainer(ctx, rast);
            igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
            igs_metal::AdamConfig ac{};
            for (auto [W, H] : {std::pair{800u, 600u}, std::pair{1280u, 720u}}) {
                auto targ = ctx.make_buffer(size_t(W) * H * 3u * sizeof(float));
                std::fill_n(targ.data_as<float>(), size_t(W) * H * 3u, 0.5f);
                trainer.train_step(cam, W, H, bg, targ, lc, ac, 1.0f, false);
                const auto sp = trainer.train_step(cam, W, H, bg, targ, lc, ac, 1.0f, true);
                double fsum = 0.0;
                for (int r = 0; r < 8; ++r) {
                    fsum += trainer.train_step(cam, W, H, bg, targ, lc, ac, 1.0f, false).total_ms;
                }
                const double favg = fsum / 8.0;
                std::printf("  Train P=%u @ %ux%u (pairs=%u):  fwd=%.3f  loss=%.3f  bwd_r=%.3f  bwd_p=%.3f  adam=%.3f  fused=%.3f ms (%.1f it/s)\n",
                            P, W, H, sp.pairs, sp.forward_ms, sp.loss_ms,
                            sp.backward_render_ms, sp.backward_preprocess_ms, sp.adam_ms,
                            favg, 1000.0 / favg);
            }
        }
    }
}

void test_radix_sort_u32(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t N = 500000;
    std::mt19937 rng(98765);
    std::uniform_int_distribution<uint32_t> full_dist(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<uint32_t> clust_dist(0u, 63u);

    std::vector<uint32_t> keys(N), vals(N);
    std::vector<std::pair<uint32_t, uint32_t>> ref(N);
    for (uint32_t i = 0; i < N; ++i) {
        // Mix clustered low-entropy keys (stress stability) with full 32-bit random keys.
        const uint32_t k = (i & 3u) == 0u ? (clust_dist(rng) << 16u) | (clust_dist(rng) & 0xFFFFu) : full_dist(rng);
        keys[i] = k;
        vals[i] = i;
        ref[i] = {k, i};
    }
    std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    auto kb = ctx.make_buffer(size_t(N) * sizeof(uint32_t));
    auto vb = ctx.make_buffer(size_t(N) * sizeof(uint32_t));
    kb.upload(ctx.mtl_device(), keys.data(), size_t(N) * sizeof(uint32_t));
    vb.upload(ctx.mtl_device(), vals.data(), size_t(N) * sizeof(uint32_t));

    igs_metal::MetalBuffer* out_k = nullptr;
    igs_metal::MetalBuffer* out_v = nullptr;
    rast.radix_sort_pairs_u32(kb, vb, N, &out_k, &out_v);
    const uint32_t* gk = out_k->data_as<uint32_t>();
    const uint32_t* gv = out_v->data_as<uint32_t>();
    for (uint32_t i = 0; i < N; ++i) {
        if (gk[i] != ref[i].first || gv[i] != ref[i].second) {
            std::fprintf(stderr, "Mismatch at %u: gpu=(%u,%u) ref=(%u,%u)\n",
                         i, gk[i], gv[i], ref[i].first, ref[i].second);
            require(false, "32-bit packed radix sort mismatch");
        }
    }
    std::printf("  [PASS] Test 10 (32-bit packed radix sort, N=%u) exact match\n", N);
}

}  // namespace

int main() {
    igs_metal::MetalContext ctx;
    std::printf("InstantGS Metal Phase 4 Optimization Suite on %s\n\n", ctx.device_name().c_str());

    igs_metal::MetalRasterizer rast(ctx);
    test_gpu_sh_pack(ctx, rast);
    test_fused_loss(ctx, rast);
    test_fp16_sh_adam(ctx);
    test_colmap_txt_mixed_res(ctx);
    test_quantized_sh_switch(ctx);
    test_eval_ssim_11x11(ctx, rast);
    test_spz_splat_exporters(ctx);
    test_radix_sort_u32(ctx, rast);
    bench_all(ctx);

    std::printf("\nALL PHASE 4 TESTS PASSED.\n");
    return 0;
}
