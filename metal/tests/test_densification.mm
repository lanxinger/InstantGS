#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_knn.h"
#include "metal/training/metal_structure_tensor.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr float kShC0 = 0.28209479177387814f;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

igs_metal::CameraParams make_orbit_camera(float angle_deg, float radius = 4.6f, float height = -0.6f, float tan_fov = 0.55f) {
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

void test_knn(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 2000;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-5.0f, 5.0f), cl(-0.3f, 0.3f);
    std::vector<float> xyz(3u * P);
    for (uint32_t i = 0; i < P; ++i) {
        if (i % 2 == 0) {
            xyz[3*i] = u(rng); xyz[3*i+1] = u(rng); xyz[3*i+2] = u(rng);
        } else {
            // Clustered around 3 centers to stress box pruning.
            const float cx = (i % 3 == 0) ? -2.0f : (i % 3 == 1) ? 0.0f : 2.5f;
            xyz[3*i] = cx + cl(rng); xyz[3*i+1] = cl(rng); xyz[3*i+2] = cl(rng);
        }
    }

    std::vector<float> gpu_d2;
    igs_metal::compute_knn3_mean_dist2(ctx, rast, xyz.data(), P, gpu_d2);

    float max_rel = 0.0f;
    for (uint32_t i = 0; i < P; ++i) {
        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f;
        const float px = xyz[3*i], py = xyz[3*i+1], pz = xyz[3*i+2];
        for (uint32_t j = 0; j < P; ++j) {
            if (j == i) continue;
            const float dx = xyz[3*j] - px, dy = xyz[3*j+1] - py, dz = xyz[3*j+2] - pz;
            const float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < b2) {
                if (d2 < b1) { b2 = b1; if (d2 < b0) { b1 = b0; b0 = d2; } else b1 = d2; }
                else b2 = d2;
            }
        }
        const float ref = std::max((b0 + b1 + b2) / 3.0f, 1.0e-7f);
        const float rel = std::fabs(gpu_d2[i] - ref) / ref;
        max_rel = std::max(max_rel, rel);
    }
    std::printf("  [PASS] Test 1 (Metal 3-NN KNN, P=%u)       max_rel_err=%.3e\n", P, max_rel);
    require(max_rel < 1e-5f, "Metal 3-NN KNN mismatch");
}

void test_structure_tensor(igs_metal::MetalContext& ctx) {
    constexpr uint32_t W = 128, H = 96;
    const size_t plane = W * H;
    auto make_img = [&](auto fn) {
        igs_metal::MetalBuffer buf = ctx.make_buffer(plane * 3u * sizeof(float));
        float* d = buf.data_as<float>();
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const float v = fn(x, y);
                const size_t p = y * W + x;
                d[p] = v; d[plane + p] = v; d[2*plane + p] = v;
            }
        }
        return buf;
    };

    auto flat_img = make_img([](uint32_t, uint32_t) { return 0.5f; });
    auto low_img = make_img([](uint32_t x, uint32_t) { return 0.5f + 0.4f * std::sin(float(x) * 0.12f); });
    auto high_img = make_img([](uint32_t x, uint32_t y) { return (((x / 2u) + (y / 2u)) & 1u) ? 0.9f : 0.1f; });

    igs_metal::MetalBuffer st_flat, st_low, st_high;
    igs_metal::compute_structure_tensor_map(ctx, flat_img, W, H, st_flat);
    igs_metal::compute_structure_tensor_map(ctx, low_img, W, H, st_low);
    igs_metal::compute_structure_tensor_map(ctx, high_img, W, H, st_high);

    auto mean_check = [&](const igs_metal::MetalBuffer& b) -> double {
        const float* p = b.data_as<float>();
        double s = 0.0;
        for (size_t i = 0; i < plane; ++i) {
            require(std::isfinite(p[i]), "Structure tensor produced NaN/Inf");
            s += p[i];
        }
        return s / double(plane);
    };

    const double mf = mean_check(st_flat);
    const double ml = mean_check(st_low);
    const double mh = mean_check(st_high);
    std::printf("  [PASS] Test 2 (Structure Tensor)          flat=%.2e  low=%.4f  high=%.4f (ratio=%.2fx)\n",
                mf, ml, mh, ml > 0 ? mh / ml : 0.0);
    require(mf < 1e-4 && mh > 2.0 * ml, "Structure tensor response check failed");
}

void test_densification_invariants(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 64, W = 64, H = 48;
    const auto cam = make_orbit_camera(0.0f, 4.0f, 0.0f, 0.6f);
    const std::array<float, 3> bg = {0, 0, 0};

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> pxy(-0.8f, 0.8f), pz(-0.4f, 0.4f), scl(-2.2f, -1.2f);
    std::vector<float> xyz(3*P), scales(3*P), rots(4*P), ops(P), dc(3*P), rest(45*P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i] = pxy(rng); xyz[3*i+1] = pxy(rng); xyz[3*i+2] = pz(rng);
        scales[3*i] = scl(rng); scales[3*i+1] = scl(rng); scales[3*i+2] = scl(rng);
        rots[4*i] = 1.0f; rots[4*i+1] = rots[4*i+2] = rots[4*i+3] = 0.0f;
        // Make 12 Gaussians low-opacity so prune must remove them.
        ops[i] = (i < 12) ? -6.0f : 2.0f;
        dc[3*i] = 0.6f; dc[3*i+1] = -0.3f; dc[3*i+2] = 0.4f;
    }

    igs_metal::GaussianScene s{P, 0, 0.5f, xyz.data(), scales.data(), rots.data(),
                               ops.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(s);
    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::DensityManager dm(ctx, rast, trainer);

    // 1. Prune removes exact 12 low-opacity Gaussians.
    const auto pr = dm.run_prune(0.05f, 0.0f);
    require(pr.pruned == 12u && pr.count_after == P - 12u, "Prune count mismatch");

    // 2. Morton reorder must preserve exact rendered image.
    std::vector<float> before, after;
    rast.render_to_buffer(cam, W, H, bg, 1.0f, before);
    dm.reorder_morton();
    rast.render_to_buffer(cam, W, H, bg, 1.0f, after);
    float max_diff = 0.0f;
    for (size_t i = 0; i < before.size(); ++i) max_diff = std::max(max_diff, std::fabs(before[i] - after[i]));
    require(max_diff < 1e-4f, "Morton reorder changed render output");

    // 3. Long-axis split doubles selected Gaussians and resets moments cleanly.
    auto target_buf = ctx.make_buffer(W * H * 3u * sizeof(float));
    std::fill_n(target_buf.data_as<float>(), W * H * 3u, 0.5f);
    igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    igs_metal::AdamConfig ac{};
    trainer.train_step(cam, W, H, bg, target_buf, lc, ac);
    dm.accumulate_step_stats(W, H);
    igs_metal::TrainConfig tc{};
    tc.densify_grad_abs_threshold = 1e-6f;
    tc.densify_grad_consistency_mult = 1.0f;
    const auto sp = dm.run_long_axis_split(tc, 1.0f, false, false);
    require(sp.split_children > 0u && sp.count_after == sp.count_before + sp.split_children,
            "Long-axis split invariant mismatch");

    std::printf("  [PASS] Test 3 (Prune/Morton/Split)        pruned=%u  morton_diff=%.2e  split=+%u\n",
                pr.pruned, max_diff, sp.split_children);
}

void test_dynamic_sparse_training(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t W = 192, H = 144, N_TRAIN = 12, N_TEST = 2, ITERS = 600;
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    const float tan_fov = 0.55f;

    std::vector<igs_metal::CameraParams> train_cams, test_cams;
    for (uint32_t i = 0; i < N_TRAIN; ++i) train_cams.push_back(make_orbit_camera(i * (360.0f / N_TRAIN), 4.8f, -0.6f, tan_fov));
    for (uint32_t i = 0; i < N_TEST; ++i) test_cams.push_back(make_orbit_camera(15.0f + i * 180.0f, 4.8f, -0.4f, tan_fov));

    // Multi-object GT scene (600 Gaussians: sphere + torus + 2 pillars).
    std::vector<float> gt_xyz, gt_sc, gt_rot, gt_op, gt_dc, gt_rest;
    auto add_g = [&](float x, float y, float z, float r, float g, float b, float s, float op = 2.8f) {
        gt_xyz.insert(gt_xyz.end(), {x, y, z});
        gt_sc.insert(gt_sc.end(), {std::log(s), std::log(s), std::log(s)});
        gt_rot.insert(gt_rot.end(), {1, 0, 0, 0});
        gt_op.push_back(op);
        gt_dc.insert(gt_dc.end(), {(r - 0.5f) / kShC0, (g - 0.5f) / kShC0, (b - 0.5f) / kShC0});
        gt_rest.insert(gt_rest.end(), 45, 0.0f);
    };
    const float ga = static_cast<float>(M_PI) * (3.0f - std::sqrt(5.0f));
    for (int i = 0; i < 360; ++i) {
        const float yy = 1.0f - (i / 359.0f) * 2.0f;
        const float rr = std::sqrt(std::max(0.0f, 1.0f - yy * yy));
        const float th = ga * i;
        const float x = std::cos(th) * rr * 1.0f, y = yy * 1.0f, z = std::sin(th) * rr * 1.0f;
        add_g(x, y, z, 0.5f + 0.45f * x, 0.5f - 0.45f * y, 0.5f + 0.45f * z, 0.16f);
    }
    for (int i = 0; i < 160; ++i) {
        const float a = 2.0f * float(M_PI) * i / 160.0f;
        add_g(1.85f * std::cos(a), 0.75f, 1.85f * std::sin(a), 0.25f, 0.92f, 0.80f, 0.13f);
    }
    for (int i = 0; i < 40; ++i) {
        const float y = -0.9f + 1.8f * (i / 39.0f);
        add_g(-1.45f, y, 0.0f, 0.95f, 0.45f, 0.18f, 0.14f);
        add_g( 1.45f, y, 0.0f, 0.35f, 0.65f, 1.0f, 0.14f);
    }

    igs_metal::GaussianScene gt_scene{600, 0, 0.5f, gt_xyz.data(), gt_sc.data(), gt_rot.data(),
                                      gt_op.data(), gt_dc.data(), nullptr, 0, gt_rest.data()};
    rast.upload_gaussians(gt_scene);

    std::vector<igs_metal::MetalBuffer> train_imgs(N_TRAIN), test_imgs(N_TEST), st_maps(N_TRAIN);
    auto render_target = [&](const igs_metal::CameraParams& cam, igs_metal::MetalBuffer& out) {
        std::vector<float> img;
        rast.render_to_buffer(cam, W, H, bg, 1.0f, img);
        out = ctx.make_buffer(img.size() * sizeof(float));
        out.upload(ctx.mtl_device(), img.data(), img.size() * sizeof(float));
    };
    for (uint32_t i = 0; i < N_TRAIN; ++i) {
        render_target(train_cams[i], train_imgs[i]);
        igs_metal::compute_structure_tensor_map(ctx, train_imgs[i], W, H, st_maps[i]);
    }
    for (uint32_t i = 0; i < N_TEST; ++i) render_target(test_cams[i], test_imgs[i]);

    // Initialize from ONLY 60 sparse noisy points using Metal 3-NN KNN!
    constexpr uint32_t INIT_P = 60;
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> jit(-0.25f, 0.25f), gray(-0.2f, 0.2f);
    std::vector<float> s_xyz(3 * INIT_P), s_sc(3 * INIT_P), s_rot(4 * INIT_P, 0.0f),
                       s_op(INIT_P, 0.0f), s_dc(3 * INIT_P), s_rest(45 * INIT_P, 0.0f);
    for (uint32_t i = 0; i < INIT_P; ++i) {
        const uint32_t src = (i * 10u) % 600u;
        for (int k = 0; k < 3; ++k) {
            s_xyz[3*i + k] = gt_xyz[3*src + k] + jit(rng);
            s_dc[3*i + k] = gray(rng);
        }
        s_rot[4*i] = 1.0f;
    }
    std::vector<float> dist2;
    igs_metal::compute_knn3_mean_dist2(ctx, rast, s_xyz.data(), INIT_P, dist2);
    for (uint32_t i = 0; i < INIT_P; ++i) {
        const float ls = std::log(std::sqrt(std::max(dist2[i], 1e-4f)) * 0.6f);
        s_sc[3*i] = s_sc[3*i+1] = s_sc[3*i+2] = ls;
    }

    igs_metal::GaussianScene st_scene{INIT_P, 0, 0.5f, s_xyz.data(), s_sc.data(), s_rot.data(),
                                      s_op.data(), s_dc.data(), nullptr, 0, s_rest.data()};
    rast.upload_gaussians(st_scene);
    igs_metal::MetalTrainer trainer(ctx, rast);
    igs_metal::DensityManager density(ctx, rast, trainer);

    igs_metal::TrainConfig cfg{};
    cfg.iterations = ITERS;
    cfg.densify_from_iter = 40;
    cfg.densify_until_iter = 420;
    cfg.densification_interval = 40;
    cfg.structure_densification_interval = 160;
    cfg.opacity_reset_after_structure_densify = 40;
    cfg.freq_stats_interval = 15;
    cfg.prune_iterations = {320, 460};
    cfg.densify_grad_abs_threshold = 0.00025f;
    cfg.densify_grad_consistency_mult = 1.0f;
    cfg.structure_grad_threshold = 0.00015f;
    cfg.structure_grad_abs_threshold = 0.00015f;
    cfg.percent_dense = 0.03f;
    cfg.prune_min_opacity = 0.04f;
    cfg.position_lr_init = 0.004f;
    cfg.position_lr_final = 0.0004f;
    cfg.scaling_lr_init = 0.03f;
    cfg.scaling_lr_final = 0.008f;
    cfg.feature_lr = 0.04f;
    cfg.feature_rest_lr = 0.002f;
    cfg.opacity_lr = 0.08f;
    cfg.adam_beta1 = 0.85f;
    cfg.adam_beta2 = 0.999f;

    auto mean_psnr = [&](const std::vector<igs_metal::CameraParams>& cams,
                         const std::vector<igs_metal::MetalBuffer>& imgs) -> float {
        double sum = 0.0;
        const size_t N = W * H * 3;
        for (size_t v = 0; v < cams.size(); ++v) {
            rast.forward_training(cams[v], W, H, bg, 1.0f, trainer.pred_buf());
            const float* p = trainer.pred_buf().data_as<float>();
            const float* t = imgs[v].data_as<float>();
            double mse = 0.0;
            for (size_t i = 0; i < N; ++i) { const double d = double(p[i]) - double(t[i]); mse += d * d; }
            mse /= double(N);
            sum += mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
        }
        return static_cast<float>(sum / double(cams.size()));
    };

    const float init_psnr = mean_psnr(train_cams, train_imgs);
    igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    std::uniform_int_distribution<size_t> vdist(0, N_TRAIN - 1);
    const float extent = 5.3f;

    for (uint32_t iter = 1; iter <= ITERS; ++iter) {
        rast.set_sh_degree(igs_metal::sh_degree_at_iter(iter, cfg));
        igs_metal::AdamConfig ac{};
        ac.lr_xyz = igs_metal::exp_lr_decay(iter, ITERS, cfg.position_lr_init, cfg.position_lr_final) * extent;
        ac.lr_scales = igs_metal::exp_lr_decay(iter, ITERS, cfg.scaling_lr_init, cfg.scaling_lr_final);
        ac.lr_rotations = igs_metal::exp_lr_decay(iter, ITERS, cfg.rotation_lr_init, cfg.rotation_lr_final);
        ac.lr_opacities = cfg.opacity_lr;
        ac.lr_sh_dc = cfg.feature_lr;
        ac.lr_sh_rest = cfg.feature_rest_lr;
        ac.beta1 = cfg.adam_beta1;
        ac.beta2 = cfg.adam_beta2;
        ac.eps = cfg.adam_eps;

        const size_t v0 = vdist(rng), v1 = vdist(rng);
        std::vector<igs_metal::CameraParams> bc = {train_cams[v0], train_cams[v1]};
        std::vector<const igs_metal::MetalBuffer*> bt = {&train_imgs[v0], &train_imgs[v1]};
        std::array<size_t, 2> bids = {v0, v1};
        const bool rec_freq = (iter <= cfg.densify_until_iter && iter % cfg.freq_stats_interval == 0);
        trainer.train_batch_step(bc, bt, W, H, bg, lc, ac, [&](uint32_t bv, uint32_t vw, uint32_t vh) {
            if (iter <= cfg.densify_until_iter) density.accumulate_step_stats(vw, vh);
            if (rec_freq) density.accumulate_freq_stats(bc[bv], vw, vh, st_maps[bids[bv]], cfg, iter * 17u + bv);
        });

        const bool in_d = (iter >= cfg.densify_from_iter && iter <= cfg.densify_until_iter);
        if (in_d && iter % cfg.structure_densification_interval == 0) {
            density.run_structure_densify(cfg, extent);
            density.reorder_morton();
        } else if (in_d && iter % cfg.densification_interval == 0) {
            density.run_long_axis_split(cfg, extent, true, true);
            density.reorder_morton();
        }
        if (in_d && iter == cfg.structure_densification_interval + cfg.opacity_reset_after_structure_densify) {
            density.apply_opacity_decay(cfg.opacity_reset_decay);
        }
        if (std::find(cfg.prune_iterations.begin(), cfg.prune_iterations.end(), iter) != cfg.prune_iterations.end()) {
            density.run_prune(cfg.prune_min_opacity, 0.0f);
            density.reorder_morton();
        }
    }

    const float train_psnr = mean_psnr(train_cams, train_imgs);
    const float test_psnr = mean_psnr(test_cams, test_imgs);
    const uint32_t final_P = rast.gaussian_count();
    std::printf("  [PASS] Test 4 (Dynamic 60->%u Gaussians)  init=%.2f dB  train=%.2f dB  test=%.2f dB\n",
                final_P, init_psnr, train_psnr, test_psnr);
    require(final_P > 250u && init_psnr < 16.0f && train_psnr > 28.0f && test_psnr > 26.0f,
            "Dynamic sparse training did not meet Phase 3 targets");
}

void test_codex_densification_regressions(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 16, W = 64, H = 48;
    const auto cam = make_orbit_camera(0.0f, 4.0f, 0.0f, 0.6f);
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};

    auto target_buf = ctx.make_buffer(W * H * 3u * sizeof(float));
    std::fill_n(target_buf.data_as<float>(), W * H * 3u, 0.9f);
    auto st_map = ctx.make_buffer(W * H * sizeof(float));
    std::fill_n(st_map.data_as<float>(), W * H, 1.0f);

    auto seed_scene = [&](uint32_t count, float q_z_deg, float s0, float s1, float s2) {
        std::vector<float> xyz(3 * count, 0.0f), sc(3 * count), rot(4 * count, 0.0f),
                           op(count, 2.0f), dc(3 * count, -0.5f), rest(45 * count, 0.0f);
        const float half = 0.5f * q_z_deg * float(M_PI) / 180.0f;
        const float qw = std::cos(half), qz = std::sin(half);
        for (uint32_t i = 0; i < count; ++i) {
            const float x = (count == 1u) ? 0.0f : (-0.9f + 1.8f * float(i % 4u) / 3.0f);
            const float y = (count == 1u) ? 0.0f : (-0.6f + 1.2f * float(i / 4u) / 3.0f);
            xyz[3 * i + 0] = x;
            xyz[3 * i + 1] = y;
            sc[3 * i + 0] = s0;
            sc[3 * i + 1] = s1;
            sc[3 * i + 2] = s2;
            rot[4 * i + 0] = qw;
            rot[4 * i + 3] = qz;
        }
        igs_metal::GaussianScene gs{count, 0, 0.5f, xyz.data(), sc.data(), rot.data(),
                                    op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
    };

    auto drive_stats = [&](igs_metal::MetalTrainer& trainer, igs_metal::DensityManager& dm, const igs_metal::TrainConfig& cfg) {
        igs_metal::LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
        igs_metal::AdamConfig ac{};
        ac.lr_xyz = 0.0f;
        ac.lr_scales = 0.0f;
        ac.lr_rotations = 0.0f;
        ac.lr_opacities = 0.0f;
        ac.lr_sh_dc = 0.0f;
        ac.lr_sh_rest = 0.0f;
        trainer.train_step(cam, W, H, bg, target_buf, lc, ac);
        dm.accumulate_step_stats(W, H);
        dm.accumulate_freq_stats(cam, W, H, st_map, cfg, 42u);
    };

    auto make_struct_cfg = [&](uint32_t max_g) {
        igs_metal::TrainConfig cfg{};
        cfg.max_gaussians = max_g;
        cfg.percent_dense = 0.01f;
        cfg.importance_score_threshold = 0.0f;
        cfg.structure_grad_threshold = 1e-9f;
        cfg.structure_grad_abs_threshold = 1e-9f;
        cfg.split_ratio_grad_threshold = 1e-9f;
        cfg.split_ratio_threshold = 0.0f;
        cfg.prune_ratio_threshold = 2.0f;  // never prune by low eta
        cfg.freq_opacity_threshold = 0.01f;
        cfg.freq_grad_threshold = 0.0f;
        cfg.prune_min_opacity = 0.01f;
        cfg.prune_max_scale = 0.0f;
        return cfg;
    };

    // Control: verify the same scene genuinely triggers splits when capacity allows.
    {
        seed_scene(P, 0.0f, std::log(0.45f), std::log(0.08f), std::log(0.08f));
        igs_metal::MetalTrainer trainer(ctx, rast);
        igs_metal::DensityManager dm(ctx, rast, trainer);
        const auto cfg = make_struct_cfg(P * 64u);
        drive_stats(trainer, dm, cfg);
        const auto ctrl = dm.run_structure_densify(cfg, 1.0f);
        require(ctrl.split_children > 0u, "Test 5 control failed: expected structure splits with ample capacity");
    }

    // 5a: When max_gaussians == P, structure densify must retain valid split parents (not delete them without children).
    {
        seed_scene(P, 0.0f, std::log(0.45f), std::log(0.08f), std::log(0.08f));
        igs_metal::MetalTrainer trainer(ctx, rast);
        igs_metal::DensityManager dm(ctx, rast, trainer);
        const auto cfg = make_struct_cfg(P);
        drive_stats(trainer, dm, cfg);
        const auto st = dm.run_structure_densify(cfg, 1.0f);
        require(st.count_after == P && st.split_children == 0u && st.pruned == 0u,
                "Test 5a failed: split parents were deleted when max_gaussians == P");
    }

    // 5b: When initial P > max_gaussians, run_structure_densify must not OOB write keep_tmp or crash.
    {
        seed_scene(P, 0.0f, std::log(0.45f), std::log(0.08f), std::log(0.08f));
        igs_metal::MetalTrainer trainer(ctx, rast);
        igs_metal::DensityManager dm(ctx, rast, trainer);
        const auto cfg = make_struct_cfg(P / 2u);
        drive_stats(trainer, dm, cfg);
        const auto st = dm.run_structure_densify(cfg, 1.0f);
        require(st.count_after == P && st.split_children == 0u && st.cloned == 0u && st.pruned == 0u,
                "Test 5b failed: initial P > max_gaussians mishandled");
    }

    // 5c: +45 deg Z-rotated Gaussian with largest local X scale splits along (+cos45, +sin45, 0), not transpose.
    float dot_axis = 0.0f;
    {
        seed_scene(1u, 45.0f, std::log(0.8f), std::log(0.05f), std::log(0.05f));
        igs_metal::MetalTrainer trainer(ctx, rast);
        igs_metal::DensityManager dm(ctx, rast, trainer);
        igs_metal::TrainConfig cfg{};
        cfg.densify_grad_abs_threshold = 0.0f;
        cfg.densify_grad_consistency_mult = 1.0f;
        cfg.densify_child_offset = 0.5f;
        drive_stats(trainer, dm, cfg);
        const auto sp = dm.run_long_axis_split(cfg, 1.0f, false, false);
        require(sp.count_after == 2u, "Test 5c failed: expected 1 split child");
        const float* xyz = rast.means3D_buf().data_as<float>();
        const float dx = xyz[0] - xyz[3];
        const float dy = xyz[1] - xyz[4];
        const float dz = xyz[2] - xyz[5];
        const float norm = std::sqrt(dx * dx + dy * dy + dz * dz);
        require(norm > 1e-4f, "Test 5c failed: split displacement was zero");
        const float ux = dx / norm, uy = dy / norm, uz = dz / norm;
        const float c45 = std::sqrt(0.5f);
        dot_axis = ux * c45 + uy * c45 + uz * 0.0f;
        require(dot_axis > 0.9999f, "Test 5c failed: split axis does not match +45 deg Z local X axis");
    }

    std::printf("  [PASS] Test 5 (Codex Regressions)          cap_keep=%u  overcap_safe=ok  axis_dot=%.6f\n",
                P, dot_axis);
}

}  // namespace

int main() {
    igs_metal::MetalContext ctx;
    std::printf("InstantGS Metal Phase 3 Suite on %s\n\n", ctx.device_name().c_str());

    igs_metal::MetalRasterizer rast(ctx);
    test_knn(ctx, rast);
    test_structure_tensor(ctx);
    test_densification_invariants(ctx, rast);
    test_dynamic_sparse_training(ctx, rast);
    test_codex_densification_regressions(ctx, rast);

    std::printf("\nALL PHASE 3 TESTS PASSED.\n");
    return 0;
}
