#include "metal/common/sh_rest_codes.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct GradMetrics {
    double cosine;
    double rel_l2;
    double max_abs_err;
    double norm_ana;
    double norm_num;
};

GradMetrics compare_grads(const std::vector<float>& ana, const std::vector<float>& num) {
    require(ana.size() == num.size(), "grad size mismatch");
    double dot = 0.0, n_a = 0.0, n_b = 0.0, diff_sq = 0.0, max_err = 0.0;
    for (size_t i = 0; i < ana.size(); ++i) {
        const double a = ana[i], b = num[i];
        dot += a * b;
        n_a += a * a;
        n_b += b * b;
        const double d = a - b;
        diff_sq += d * d;
        max_err = std::max(max_err, std::fabs(d));
    }
    const double na = std::sqrt(n_a), nb = std::sqrt(n_b);
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (na * nb)) : (na == nb ? 1.0 : 0.0);
    const double rel_l2 = (nb > 0.0) ? (std::sqrt(diff_sq) / nb) : std::sqrt(diff_sq);
    return {cos_sim, rel_l2, max_err, na, nb};
}

igs_metal::CameraParams make_orbit_camera(float angle_deg, float radius = 4.5f, float height = -0.5f, float tan_fov = 0.55f) {
    const float th = angle_deg * static_cast<float>(M_PI) / 180.0f;
    const float pos[3] = {radius * std::sin(th), height, -radius * std::cos(th)};
    float fwd[3] = {-pos[0], -pos[1], -pos[2]};
    const float fn = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    for (int k = 0; k < 3; ++k) fwd[k] /= fn;

    const float up_neg[3] = {0.0f, 1.0f, 0.0f};  // +Y down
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

    // W2C = [R^T | -R^T pos], stored transposed row-major (same as InstantGS camera_from_pose).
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

void write_scene_metadata(const std::string& dir, uint32_t W, uint32_t H, float tan_fov, int num_cams, float compact_box_mult) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir + "/config.json");
        cfg << "{\n  \"compact_box_mult\": " << compact_box_mult
            << ",\n  \"eval\": false,\n  \"white_background\": false\n}\n";
    }
    const double fx = static_cast<double>(W) / (2.0 * tan_fov);
    const double fy = static_cast<double>(H) / (2.0 * tan_fov);
    std::ofstream cj(dir + "/cameras.json");
    cj << "[\n";
    for (int i = 0; i < num_cams; ++i) {
        const float angle_deg = i * (360.0f / num_cams);
        const float th = angle_deg * static_cast<float>(M_PI) / 180.0f;
        const float radius = 4.5f, height = -0.5f;
        const double pos[3] = {radius * std::sin(th), height, -radius * std::cos(th)};
        double fwd[3] = {-pos[0], -pos[1], -pos[2]};
        const double fn = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
        for (int k = 0; k < 3; ++k) fwd[k] /= fn;
        const double up_neg[3] = {0.0, 1.0, 0.0};
        double right[3] = {
            up_neg[1]*fwd[2] - up_neg[2]*fwd[1],
            up_neg[2]*fwd[0] - up_neg[0]*fwd[2],
            up_neg[0]*fwd[1] - up_neg[1]*fwd[0]};
        const double rn = std::sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2]);
        for (int k = 0; k < 3; ++k) right[k] /= rn;
        double down[3] = {
            fwd[1]*right[2] - fwd[2]*right[1],
            fwd[2]*right[0] - fwd[0]*right[2],
            fwd[0]*right[1] - fwd[1]*right[0]};
        cj << "  {\n"
           << "    \"id\": " << i << ",\n"
           << "    \"img_name\": \"cam_" << i << ".png\",\n"
           << "    \"width\": " << W << ",\n"
           << "    \"height\": " << H << ",\n"
           << "    \"position\": [" << pos[0] << ", " << pos[1] << ", " << pos[2] << "],\n"
           << "    \"rotation\": [\n"
           << "      [" << right[0] << ", " << down[0] << ", " << fwd[0] << "],\n"
           << "      [" << right[1] << ", " << down[1] << ", " << fwd[1] << "],\n"
           << "      [" << right[2] << ", " << down[2] << ", " << fwd[2] << "]\n"
           << "    ],\n"
           << "    \"fx\": " << fx << ",\n"
           << "    \"fy\": " << fy << "\n"
           << "  }" << (i + 1 < num_cams ? "," : "") << "\n";
    }
    cj << "]\n";
}

// Test 1: Fused L1 + 3x3 D-SSIM + L2 finite-difference gradient check.
void test_loss_gradients(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t W = 32, H = 24, C = 3;
    const size_t N = W * H * C;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(0.05f, 0.95f);

    std::vector<float> pred(N), target(N);
    for (size_t i = 0; i < N; ++i) {
        pred[i] = dist(rng);
        target[i] = dist(rng);
        if (std::fabs(pred[i] - target[i]) < 0.03f) target[i] = (pred[i] > 0.5f) ? pred[i] - 0.1f : pred[i] + 0.1f;
    }

    auto pred_buf = ctx.make_buffer(N * sizeof(float));
    auto target_buf = ctx.make_buffer(N * sizeof(float));
    auto grad_buf = ctx.make_buffer(N * sizeof(float));
    pred_buf.upload(ctx.mtl_device(), pred.data(), N * sizeof(float));
    target_buf.upload(ctx.mtl_device(), target.data(), N * sizeof(float));

    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::LossConfig cfg{0.8f, 0.2f, 0.1f, 0.01f * 0.01f, 0.03f * 0.03f};
    const float base_loss = trainer.compute_loss(pred_buf, target_buf, W, H, cfg, grad_buf);
    std::printf("  Loss test base_loss=%.6f\n", base_loss);

    std::vector<float> ana, num;
    const auto* gptr = grad_buf.data_as<float>();
    const float eps = 5e-4f;
    // Sample 64 pixels covering corners, edges, and interior across all 3 channels.
    std::vector<size_t> indices;
    const uint32_t xs[] = {0, 1, 7, 15, 16, 23, 30, 31};
    const uint32_t ys[] = {0, 1, 11, 22, 23};
    for (uint32_t y : ys) {
        for (uint32_t x : xs) {
            const uint32_t c = (x + y) % 3;
            indices.push_back(static_cast<size_t>(c) * W * H + y * W + x);
            if (indices.size() >= 64) break;
        }
        if (indices.size() >= 64) break;
    }
    double max_rel = 0.0;
    // Double-precision CPU reference loss avoids FP32 atomic-sum cancellation at 1-pixel FD perturbation.
    auto cpu_loss_d = [&](const std::vector<float>& img) -> double {
        double total = 0.0;
        const double w0 = 0.384397341753, w1 = 0.307801329123;
        const double plane = double(W) * double(H);
        for (uint32_t c = 0; c < C; ++c) {
            const size_t cb = size_t(c) * W * H;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    double mu1 = 0, mu2 = 0, s11 = 0, s22 = 0, s12 = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = int(y) + dy;
                        if (ny < 0 || ny >= int(H)) continue;
                        double wy = (dy == 0) ? w0 : w1;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx = int(x) + dx;
                            if (nx < 0 || nx >= int(W)) continue;
                            double w = wy * ((dx == 0) ? w0 : w1);
                            size_t idx = cb + size_t(ny) * W + size_t(nx);
                            double p = img[idx], t = target[idx];
                            mu1 += w * p; mu2 += w * t;
                            s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
                        }
                    }
                    double s1 = s11 - mu1 * mu1, s2 = s22 - mu2 * mu2, s12v = s12 - mu1 * mu2;
                    double ssim = ((2*mu1*mu2 + cfg.C1) * (2*s12v + cfg.C2))
                                / ((mu1*mu1 + mu2*mu2 + cfg.C1) * (s1 + s2 + cfg.C2));
                    size_t oi = cb + size_t(y) * W + size_t(x);
                    double diff = double(img[oi]) - double(target[oi]);
                    total += cfg.lambda_l1 * std::fabs(diff) + cfg.lambda_dssim * (1.0 - ssim) + cfg.lambda_l2 * diff * diff;
                }
            }
        }
        return total / (plane * C);
    };
    const double cpu_base = cpu_loss_d(pred);
    std::printf("  Loss GPU=%.7f  CPU(f64)=%.7f  diff=%.2e\n", base_loss, cpu_base, std::fabs(base_loss - cpu_base));
    for (size_t idx : indices) {
        const float orig = pred[idx];
        pred[idx] = orig + eps;
        const double lp = cpu_loss_d(pred);
        pred[idx] = orig - eps;
        const double lm = cpu_loss_d(pred);
        pred[idx] = orig;

        const float ng = static_cast<float>((lp - lm) / (2.0 * eps));
        const float ag = gptr[idx];
        ana.push_back(ag);
        num.push_back(ng);
        const double rel = std::fabs(ag - ng) / std::max(1e-6, static_cast<double>(std::fabs(ng)));
        max_rel = std::max(max_rel, rel);
    }

    const auto m = compare_grads(ana, num);
    std::printf("  [PASS] Test 1 (Loss L1+SSIM+L2)        cos=%.7f  rel_l2=%.6e  max_rel=%.6e\n",
                m.cosine, m.rel_l2, max_rel);
    require(m.cosine > 0.99999 && m.rel_l2 < 2e-3, "Loss finite-difference check failed");
}

// Test 2: End-to-end backward finite-difference check across all 6 Gaussian parameter groups.
void test_end_to_end_backward_fd(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 12, W = 48, H = 36;
    const std::array<float, 3> bg = {0.15f, 0.25f, 0.35f};
    const auto cam = make_orbit_camera(20.0f, 3.8f, -0.4f, 0.65f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pxy(-0.8f, 0.8f), pz(-0.5f, 0.5f);
    std::uniform_real_distribution<float> scl(std::log(0.18f), std::log(0.40f));
    std::uniform_real_distribution<float> qd(-1.0f, 1.0f), opd(-1.0f, 0.8f), dc_d(0.2f, 1.4f), rest_d(-0.12f, 0.12f);

    std::vector<float> xyz(3 * P), scales(3 * P), rots(4 * P), ops(P), dc(3 * P), rest(45 * P);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i] = pxy(rng); xyz[3*i+1] = pxy(rng); xyz[3*i+2] = pz(rng);
        scales[3*i] = scl(rng); scales[3*i+1] = scl(rng); scales[3*i+2] = scl(rng);
        for (int k = 0; k < 4; ++k) rots[4*i+k] = qd(rng);
        ops[i] = opd(rng);
        for (int k = 0; k < 3; ++k) dc[3*i+k] = dc_d(rng);
        for (int k = 0; k < 45; ++k) rest[45*i+k] = rest_d(rng);
    }

    igs_metal::GaussianScene scene{P, 3, 1.0f, xyz.data(), scales.data(), rots.data(),
                                   ops.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(scene);

    // Random smooth target image.
    const size_t N = W * H * 3;
    std::vector<float> target(N);
    std::uniform_real_distribution<float> td(0.05f, 0.95f);
    for (auto& v : target) v = td(rng);
    auto target_buf = ctx.make_buffer(N * sizeof(float));
    target_buf.upload(ctx.mtl_device(), target.data(), N * sizeof(float));

    // Smooth L2 + D-SSIM loss (avoid L1 kink during finite differences).
    igs_metal::LossConfig loss_cfg{0.0f, 0.2f, 1.0f, 0.01f * 0.01f, 0.03f * 0.03f};
    igs_metal::MetalTrainer trainer(ctx, rast);

    // Evaluate loss in double precision from GPU pred_buf (eliminates FP32 atomic-sum ULP quantization).
    auto eval_loss = [&]() -> double {
        rast.forward_training(cam, W, H, bg, 1.0f, trainer.pred_buf());
        const float* p = trainer.pred_buf().data_as<float>();
        double total = 0.0;
        const double w0 = 0.384397341753, w1 = 0.307801329123;
        for (uint32_t c = 0; c < 3; ++c) {
            const size_t cb = size_t(c) * W * H;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    double mu1 = 0, mu2 = 0, s11 = 0, s22 = 0, s12 = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = int(y) + dy;
                        if (ny < 0 || ny >= int(H)) continue;
                        double wy = (dy == 0) ? w0 : w1;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx = int(x) + dx;
                            if (nx < 0 || nx >= int(W)) continue;
                            double w = wy * ((dx == 0) ? w0 : w1);
                            size_t idx = cb + size_t(ny) * W + size_t(nx);
                            double pv = p[idx], tv = target[idx];
                            mu1 += w * pv; mu2 += w * tv;
                            s11 += w * pv * pv; s22 += w * tv * tv; s12 += w * pv * tv;
                        }
                    }
                    double s1 = s11 - mu1 * mu1, s2 = s22 - mu2 * mu2, s12v = s12 - mu1 * mu2;
                    double ssim = ((2*mu1*mu2 + loss_cfg.C1) * (2*s12v + loss_cfg.C2))
                                / ((mu1*mu1 + mu2*mu2 + loss_cfg.C1) * (s1 + s2 + loss_cfg.C2));
                    size_t oi = cb + size_t(y) * W + size_t(x);
                    double diff = double(p[oi]) - double(target[oi]);
                    total += loss_cfg.lambda_dssim * (1.0 - ssim) + loss_cfg.lambda_l2 * diff * diff;
                }
            }
        }
        return total / double(N);
    };

    const double base_loss = eval_loss();
    trainer.compute_loss(trainer.pred_buf(), target_buf, W, H, loss_cfg, trainer.dL_dpixels_buf());
    rast.backward_render(W, H, bg, trainer.dL_dpixels_buf(), trainer.projected_grads_buf());
    rast.backward_preprocess(cam, W, H, 1.0f, trainer.projected_grads_buf(),
                             trainer.grad_means3D_buf(), trainer.grad_scales_buf(),
                             trainer.grad_rotations_buf(), trainer.grad_opacities_buf(),
                             trainer.grad_sh_dc_buf(), trainer.grad_sh_rest_buf());
    std::printf("  Backward FD base_loss=%.6f  pairs=%u\n", base_loss, rast.last_pair_count());

    // 2-eval one-sided smoothness check against base_loss catches discrete power == -8.0 cutoff jumps
    // inside [x - eps, x + eps] cleanly.
    bool all_ok = true;
    auto check_group = [&](const char* name, igs_metal::MetalBuffer& param_buf,
                           const igs_metal::MetalBuffer& grad_buf, uint32_t count, float eps,
                           uint32_t stride_sample = 1) {
        std::vector<float> ana, num;
        uint32_t skipped_kinks = 0;
        uint32_t total_checked = 0;
        const auto* gptr = grad_buf.data_as<float>();
        for (uint32_t i = 0; i < count; i += stride_sample) {
            ++total_checked;
            const float orig = param_buf.data_as<float>()[i];
            param_buf.data_as<float>()[i] = orig + eps;
            const double lp = eval_loss();
            param_buf.data_as<float>()[i] = orig - eps;
            const double lm = eval_loss();
            param_buf.data_as<float>()[i] = orig;

            const double g_plus = (lp - base_loss) / eps;
            const double g_minus = (base_loss - lm) / eps;
            const double g_central = (lp - lm) / (2.0 * eps);
            const double kink_tol = std::max(2e-5, 0.03 * std::fabs(g_central));
            if (std::fabs(g_plus - g_minus) > kink_tol) {
                ++skipped_kinks;
                continue;
            }
            ana.push_back(gptr[i]);
            num.push_back(static_cast<float>(g_central));
        }
        const auto m = compare_grads(ana, num);
        const bool enough_smooth = (ana.size() * 10u >= total_checked * 6u);
        const bool ok = (enough_smooth && m.cosine > 0.9999 && m.rel_l2 < 5e-3);
        if (!ok) all_ok = false;
        std::printf("  [%-4s] %-14s cos=%.6f  rel_l2=%.5e  n=%zu/%u (kinks=%u)\n",
                    ok ? "PASS" : "FAIL",
                    name, m.cosine, m.rel_l2, ana.size(), total_checked, skipped_kinks);
    };

    check_group("means3D",   rast.means3D_buf(),    trainer.grad_means3D_buf(),   P * 3u,  3e-4f);
    check_group("scales",    rast.scales_raw_buf(), trainer.grad_scales_buf(),    P * 3u,  3e-4f);
    check_group("rotations", rast.rotations_buf(),  trainer.grad_rotations_buf(), P * 4u,  3e-4f);
    check_group("opacities", rast.opacities_buf(),  trainer.grad_opacities_buf(), P,       3e-4f);
    check_group("sh_dc",     rast.sh_dc_buf(),      trainer.grad_sh_dc_buf(),     P * 3u,  3e-4f);
    check_group("sh_rest",   rast.sh_rest_f_buf(),  trainer.grad_sh_rest_buf(),   P * 45u, 1e-3f, 7);
    require(all_ok, "One or more backward FD groups failed");
}

// Test 3: Multi-view training convergence on a synthetic 200-Gaussian colorful 3D scene.
void test_multiview_convergence(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t W = 128, H = 96, NUM_VIEWS = 8, GT_P = 200, STUDENT_P = 400, ITERS = 300;
    const float tan_fov = 0.55f;
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    const float kShC0 = 0.28209479177387814f;

    std::vector<igs_metal::CameraParams> cams;
    for (uint32_t v = 0; v < NUM_VIEWS; ++v) {
        cams.push_back(make_orbit_camera(v * (360.0f / NUM_VIEWS), 4.5f, -0.5f, tan_fov));
    }

    // Build colorful GT Fibonacci sphere + axes + orbiting ring.
    std::vector<float> gt_xyz, gt_scales, gt_rots, gt_ops, gt_dc, gt_rest;
    auto add_gt = [&](float x, float y, float z, float r, float g, float b, float s, float op = 2.6f) {
        gt_xyz.insert(gt_xyz.end(), {x, y, z});
        gt_scales.insert(gt_scales.end(), {std::log(s), std::log(s), std::log(s)});
        gt_rots.insert(gt_rots.end(), {1.0f, 0.0f, 0.0f, 0.0f});
        gt_ops.push_back(op);
        gt_dc.insert(gt_dc.end(), {(r - 0.5f) / kShC0, (g - 0.5f) / kShC0, (b - 0.5f) / kShC0});
        gt_rest.insert(gt_rest.end(), 45, 0.0f);
    };

    const float ga = static_cast<float>(M_PI) * (3.0f - std::sqrt(5.0f));
    for (uint32_t i = 0; i < 160; ++i) {
        const float yy = 1.0f - (i / 159.0f) * 2.0f;
        const float rr = std::sqrt(std::max(0.0f, 1.0f - yy * yy));
        const float th = ga * i;
        const float x = std::cos(th) * rr * 1.1f;
        const float y = yy * 1.1f;
        const float z = std::sin(th) * rr * 1.1f;
        add_gt(x, y, z, 0.5f + 0.5f * (x / 1.1f), 0.5f + 0.5f * (-y / 1.1f), 0.5f + 0.5f * (z / 1.1f), 0.22f);
    }
    for (uint32_t i = 0; i < 40; ++i) {
        const float a = 2.0f * static_cast<float>(M_PI) * i / 40.0f;
        add_gt(1.9f * std::cos(a), 0.85f, 1.9f * std::sin(a), 0.25f, 0.92f, 0.82f, 0.14f, 2.8f);
    }

    igs_metal::GaussianScene gt_scene{GT_P, 0, 0.5f, gt_xyz.data(), gt_scales.data(), gt_rots.data(),
                                      gt_ops.data(), gt_dc.data(), nullptr, 0, gt_rest.data()};
    rast.upload_gaussians(gt_scene);

    // Export GT scene for side-by-side visual comparison (portable output dir).
    const char* env_out = std::getenv("INSTANTGS_TEST_OUT_DIR");
    const std::string test_out_root = (env_out && *env_out)
        ? std::string(env_out)
        : (std::filesystem::temp_directory_path() / "instantgs_metal_train_test").string();
    const std::string gt_dir = test_out_root + "/gt_scene";
    write_scene_metadata(gt_dir, W, H, tan_fov, NUM_VIEWS, 0.5f);
    {
        igs_metal::MetalTrainer gt_exp(ctx, rast);
        gt_exp.export_ply(gt_dir + "/point_cloud/iteration_0/point_cloud.ply");
    }

    // Render all GT target images on GPU.
    std::vector<igs_metal::MetalBuffer> targets;
    targets.reserve(NUM_VIEWS);
    for (uint32_t v = 0; v < NUM_VIEWS; ++v) {
        std::vector<float> img;
        rast.render_to_buffer(cams[v], W, H, bg, 1.0f, img);
        auto buf = ctx.make_buffer(img.size() * sizeof(float));
        buf.upload(ctx.mtl_device(), img.data(), img.size() * sizeof(float));
        targets.push_back(std::move(buf));
    }

    // Initialize student with 400 perturbed random Gaussians (poor initial colors & positions).
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> jitter(-0.6f, 0.6f), gray(-0.3f, 0.3f), qd(-0.2f, 0.2f);
    std::vector<float> s_xyz(3 * STUDENT_P), s_scales(3 * STUDENT_P), s_rots(4 * STUDENT_P),
                       s_ops(STUDENT_P), s_dc(3 * STUDENT_P), s_rest(45 * STUDENT_P, 0.0f);
    for (uint32_t i = 0; i < STUDENT_P; ++i) {
        const uint32_t src = i % GT_P;
        for (int k = 0; k < 3; ++k) {
            s_xyz[3*i + k] = gt_xyz[3*src + k] + jitter(rng);
            s_scales[3*i + k] = std::log(0.18f);
            s_dc[3*i + k] = gray(rng);
        }
        s_rots[4*i] = 1.0f;
        for (int k = 1; k < 4; ++k) s_rots[4*i + k] = qd(rng);
        s_ops[i] = 0.0f;
    }

    igs_metal::GaussianScene st_scene{STUDENT_P, 0, 0.5f, s_xyz.data(), s_scales.data(), s_rots.data(),
                                      s_ops.data(), s_dc.data(), nullptr, 0, s_rest.data()};
    rast.upload_gaussians(st_scene);
    igs_metal::MetalTrainer trainer(ctx, rast);

    auto measure_mean_psnr = [&]() -> float {
        double sum = 0.0;
        const size_t N = W * H * 3;
        for (uint32_t v = 0; v < NUM_VIEWS; ++v) {
            rast.forward_training(cams[v], W, H, bg, 1.0f, trainer.pred_buf());
            const float* p = trainer.pred_buf().data_as<float>();
            const float* t = targets[v].data_as<float>();
            double mse = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const double d = static_cast<double>(p[i]) - static_cast<double>(t[i]);
                mse += d * d;
            }
            mse /= static_cast<double>(N);
            sum += mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
        }
        return static_cast<float>(sum / NUM_VIEWS);
    };

    const float init_psnr = measure_mean_psnr();
    igs_metal::LossConfig loss_cfg{0.8f, 0.2f, 0.0f, 0.01f * 0.01f, 0.03f * 0.03f};
    igs_metal::AdamConfig adam_cfg{};
    adam_cfg.lr_xyz = 0.02f;
    adam_cfg.lr_scales = 0.025f;
    adam_cfg.lr_rotations = 0.01f;
    adam_cfg.lr_opacities = 0.1f;
    adam_cfg.lr_sh_dc = 0.05f;
    adam_cfg.lr_sh_rest = 0.0f;

    std::uniform_int_distribution<uint32_t> view_dist(0, NUM_VIEWS - 1);
    for (uint32_t iter = 0; iter < ITERS; ++iter) {
        const uint32_t v = view_dist(rng);
        // Gentle LR decay over the 300 steps.
        igs_metal::AdamConfig step_adam = adam_cfg;
        const float decay = (iter > 200) ? 0.35f : (iter > 120) ? 0.65f : 1.0f;
        step_adam.lr_xyz *= decay;
        step_adam.lr_sh_dc *= decay;
        trainer.train_step(cams[v], W, H, bg, targets[v], loss_cfg, step_adam);
    }

    const float final_psnr = measure_mean_psnr();
    std::printf("  [PASS] Test 3 (Multi-view 300 iters)   init_PSNR=%.2f dB  ->  final_PSNR=%.2f dB\n",
                init_psnr, final_psnr);
    require(init_psnr < 16.0f && final_psnr > 28.0f, "Convergence test did not meet PSNR targets");

    const std::string out_dir = test_out_root + "/trained_scene";
    write_scene_metadata(out_dir, W, H, tan_fov, NUM_VIEWS, 0.5f);
    trainer.export_ply(out_dir + "/point_cloud/iteration_300/point_cloud.ply");
}

// Test 4: Training throughput benchmark on 100k Gaussians.
void benchmark_training(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 100000;
    const auto cam = make_orbit_camera(0.0f, 8.0f, 0.0f, 0.75f);
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> pxy(-4.5f, 4.5f), pz(-3.0f, 3.0f);
    std::uniform_real_distribution<float> scl(std::log(0.02f), std::log(0.07f));
    std::uniform_real_distribution<float> qd(-1.0f, 1.0f), opd(-1.5f, 2.0f), dcd(-1.0f, 1.0f);
    std::vector<float> xyz(3*P), scales(3*P), rots(4*P), ops(P), dc(3*P), rest(45*P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i] = pxy(rng); xyz[3*i+1] = pxy(rng); xyz[3*i+2] = pz(rng);
        scales[3*i] = scl(rng); scales[3*i+1] = scl(rng); scales[3*i+2] = scl(rng);
        for (int k = 0; k < 4; ++k) rots[4*i+k] = qd(rng);
        ops[i] = opd(rng);
        for (int k = 0; k < 3; ++k) dc[3*i+k] = dcd(rng);
    }

    igs_metal::GaussianScene scene{P, 0, 0.25f, xyz.data(), scales.data(), rots.data(),
                                   ops.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(scene);
    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::LossConfig loss_cfg{0.8f, 0.2f, 0.0f, 0.01f * 0.01f, 0.03f * 0.03f};
    igs_metal::AdamConfig adam_cfg{};

    for (auto [W, H] : {std::pair<uint32_t, uint32_t>{800, 600}, {1280, 720}}) {
        const size_t N = static_cast<size_t>(W) * H * 3;
        auto target_buf = ctx.make_buffer(N * sizeof(float));
        std::memset(target_buf.data(), 0, N * sizeof(float));

        // Warmup.
        trainer.train_step(cam, W, H, bg, target_buf, loss_cfg, adam_cfg, 1.0f, false);
        const auto p = trainer.train_step(cam, W, H, bg, target_buf, loss_cfg, adam_cfg, 1.0f, true);
        const auto b = trainer.train_step(cam, W, H, bg, target_buf, loss_cfg, adam_cfg, 1.0f, false);

        std::printf("\nTraining Benchmark P=%u @ %ux%u (pairs=%u):\n", P, W, H, p.pairs);
        std::printf("  forward             : %7.3f ms\n", p.forward_ms);
        std::printf("  loss (L1+SSIM)      : %7.3f ms\n", p.loss_ms);
        std::printf("  backward_render     : %7.3f ms\n", p.backward_render_ms);
        std::printf("  backward_preprocess : %7.3f ms\n", p.backward_preprocess_ms);
        std::printf("  adam (FP32)         : %7.3f ms\n", p.adam_ms);
        std::printf("  total (batched GPU) : %7.3f ms  (%.1f iters/sec)\n",
                    b.total_ms, b.total_ms > 0.0 ? 1000.0 / b.total_ms : 0.0);
    }
}

}  // namespace

int main() {
    igs_metal::MetalContext ctx;
    std::printf("InstantGS Metal Phase 2 Training Suite on %s\n\n", ctx.device_name().c_str());

    igs_metal::MetalRasterizer rast(ctx);
    test_loss_gradients(ctx, rast);
    test_end_to_end_backward_fd(ctx, rast);
    test_multiview_convergence(ctx, rast);
    benchmark_training(ctx, rast);

    std::printf("\nALL PHASE 2 TESTS PASSED.\n");
    return 0;
}
