#include "metal/cli/color_match.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

using namespace igs_metal;

namespace {

struct SynthCloud {
    uint32_t count = 0;
    std::vector<float> xyz;
    std::vector<float> scales;
    std::vector<float> rots;
    std::vector<float> ops;
    std::vector<float> dc;
    std::vector<float> rest;
};

SynthCloud make_cloud(uint32_t n = 80, uint32_t seed = 17) {
    SynthCloud c{};
    c.count = n;
    c.xyz.resize(size_t(n) * 3u);
    c.scales.resize(size_t(n) * 3u);
    c.rots.resize(size_t(n) * 4u, 0.0f);
    c.ops.resize(n);
    c.dc.resize(size_t(n) * 3u);
    c.rest.resize(size_t(n) * IGS_SH_REST_VALUES, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> up(-0.75f, 0.75f);
    std::uniform_real_distribution<float> us(-2.4f, -1.7f);
    std::uniform_real_distribution<float> uc(-1.2f, 1.2f);
    for (uint32_t i = 0; i < n; ++i) {
        c.xyz[3u * i + 0u] = up(rng);
        c.xyz[3u * i + 1u] = up(rng);
        c.xyz[3u * i + 2u] = up(rng);
        c.scales[3u * i + 0u] = us(rng);
        c.scales[3u * i + 1u] = us(rng);
        c.scales[3u * i + 2u] = us(rng);
        c.rots[4u * i + 0u] = 1.0f;
        c.ops[i] = 1.2f;
        c.dc[3u * i + 0u] = uc(rng);
        c.dc[3u * i + 1u] = uc(rng);
        c.dc[3u * i + 2u] = uc(rng);
    }
    return c;
}

CameraParams make_lookat_camera(const std::array<double, 3>& eye, const std::array<double, 3>& target,
                                float tan_fovx = 0.5f, float tan_fovy = 0.375f) {
    auto sub = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    auto dot = [](std::array<double, 3> a, std::array<double, 3> b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    auto cross = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        };
    };
    auto norm = [&](std::array<double, 3> a) {
        const double l = std::sqrt(std::max(dot(a, a), 1.0e-18));
        return std::array<double, 3>{a[0] / l, a[1] / l, a[2] / l};
    };
    const auto fwd = norm(sub(target, eye));
    const auto right = norm(cross(fwd, {0.0, 1.0, 0.0}));
    const auto down = cross(fwd, right);
    // Row-major R_w2c = [right; down; fwd], viewmatrix = W2C^T.
    CameraParams cam{};
    cam.viewmatrix[0] = float(right[0]); cam.viewmatrix[4] = float(right[1]); cam.viewmatrix[8] = float(right[2]);
    cam.viewmatrix[1] = float(down[0]);  cam.viewmatrix[5] = float(down[1]);  cam.viewmatrix[9] = float(down[2]);
    cam.viewmatrix[2] = float(fwd[0]);   cam.viewmatrix[6] = float(fwd[1]);   cam.viewmatrix[10] = float(fwd[2]);
    cam.viewmatrix[12] = float(-dot(right, eye));
    cam.viewmatrix[13] = float(-dot(down, eye));
    cam.viewmatrix[14] = float(-dot(fwd, eye));
    cam.viewmatrix[15] = 1.0f;
    cam.campos[0] = float(eye[0]);
    cam.campos[1] = float(eye[1]);
    cam.campos[2] = float(eye[2]);
    cam.tan_fovx = tan_fovx;
    cam.tan_fovy = tan_fovy;
    cam.cx_offset_frac = 0.0f;
    cam.cy_offset_frac = 0.0f;
    return cam;
}

bool test_pp_finite_diff_and_recovery(MetalContext& ctx) {
    constexpr uint32_t W = 256, H = 192;
    const std::array<float, 3> bg{0.05f, 0.05f, 0.05f};
    SynthCloud cloud = make_cloud(96, 17);
    MetalRasterizer rast(ctx);
    GaussianScene gs{};
    gs.count = cloud.count;
    gs.sh_degree = 0;
    gs.compact_box_mult = 1.0f;  // Smooth continuous alpha cutoff for finite-difference check
    gs.means3D = cloud.xyz.data();
    gs.scales_raw = cloud.scales.data();
    gs.rotations = cloud.rots.data();
    gs.opacities = cloud.ops.data();
    gs.sh_dc = cloud.dc.data();
    gs.sh_rest_f = cloud.rest.data();
    rast.upload_gaussians(gs);

    CameraParams gt_cam = make_lookat_camera({0.0, 0.1, 3.0}, {0.0, 0.0, 0.0});
    MetalBuffer target_f32;
    rast.forward_training(gt_cam, W, H, bg, 1.0f, target_f32, false);
    const size_t n_chw = size_t(W) * H * 3u;
    std::vector<uint8_t> target_u8(n_chw);
    const float* pf = target_f32.data_as<float>();
    for (size_t i = 0; i < n_chw; ++i) {
        target_u8[i] = static_cast<uint8_t>(std::clamp(pf[i] * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    MetalBuffer target_buf;
    target_buf.upload(ctx.mtl_device(), target_u8.data(), n_chw);

    MetalTrainer trainer(ctx, rast);
    LossConfig lcfg{0.0f, 0.0f, 1.0f, 1e-4f, 9e-4f};  // Smooth L2 loss for exact FD comparison
    AdamConfig ac_zero{};
    ac_zero.lr_xyz = 0.0f; ac_zero.lr_scales = 0.0f; ac_zero.lr_rotations = 0.0f;
    ac_zero.lr_opacities = 0.0f; ac_zero.lr_sh_dc = 0.0f; ac_zero.lr_sh_rest = 0.0f;

    // 1) Finite-difference check on dL/dcx, dL/dcy at shifted principal point.
    CameraParams probe_cam = gt_cam;
    probe_cam.cx_offset_frac = 2.0f / float(W);
    probe_cam.cy_offset_frac = -1.5f / float(H);
    std::vector<std::array<float, 2>> pp_g;
    BatchOptions bo{};
    bo.compute_pose_grads = true;
    bo.out_pp_grads = &pp_g;
    bo.fuse_single_view = true;
    bo.async_pipeline = false;
    trainer.train_batch_step_ex({probe_cam}, {&target_buf}, {W}, {H}, bg, lcfg, ac_zero, bo);

    const float eps_px = 0.01f;
    auto eval_loss = [&](float dcx_px, float dcy_px) {
        CameraParams c = probe_cam;
        c.cx_offset_frac += dcx_px / float(W);
        c.cy_offset_frac += dcy_px / float(H);
        MetalBuffer pred, dL;
        RenderTimings ft{};
        rast.forward_training_prepare(c, W, H, 1.0f, pred, &ft, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_forward_training_render(enc, W, H, bg, pred, &ft);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        return trainer.compute_loss(pred, target_buf, W, H, lcfg, dL);
    };
    const float fd_x = (eval_loss(eps_px, 0.0f) - eval_loss(-eps_px, 0.0f)) / (2.0f * eps_px);
    const float fd_y = (eval_loss(0.0f, eps_px) - eval_loss(0.0f, -eps_px)) / (2.0f * eps_px);
    const float dot = pp_g[0][0] * fd_x + pp_g[0][1] * fd_y;
    const float n_ana = std::hypot(pp_g[0][0], pp_g[0][1]);
    const float n_fd = std::hypot(fd_x, fd_y);
    const float cos_sim = dot / std::max(n_ana * n_fd, 1.0e-12f);
    std::printf("[Wave17 1/4] PP FD check: ana=(%.6e, %.6e) fd=(%.6e, %.6e) cos=%.6f\n",
                pp_g[0][0], pp_g[0][1], fd_x, fd_y, cos_sim);
    if (cos_sim < 0.999f || std::fabs(n_ana - n_fd) / std::max(n_fd, 1.0e-9f) > 0.02f) {
        std::fprintf(stderr, "FAIL: principal point gradient mismatch!\n");
        return false;
    }

    // 2) Recovery of (+2.5, -2.0) px shifted principal point with SE(3) pose locked.
    ColmapView view{};
    view.id = 7;
    view.width = W;
    view.height = H;
    view.camera = gt_cam;
    view.camera.cx_offset_frac = 2.5f / float(W);
    view.camera.cy_offset_frac = -2.0f / float(H);
    const auto locked_vm = view.camera.viewmatrix;

    std::vector<ColmapView> views;
    views.push_back(std::move(view));
    CameraPoseOptimizer opt;
    opt.init(views);
    CameraParams cur_cam = views[0].camera;
    const std::array<float, 6> zero_pg{};
    float init_psnr = 0.0f, final_psnr = 0.0f;
    for (int step = 0; step < 60; ++step) {
        const auto res = trainer.train_batch_step_ex({cur_cam}, {&target_buf}, {W}, {H}, bg, lcfg, ac_zero, bo);
        if (step == 0) init_psnr = res.psnr;
        if (step == 59) final_psnr = res.psnr;
        const float lr_pp = 0.25f * std::pow(0.05f, float(step) / 60.0f);
        opt.step_view(0u, zero_pg, 0.0f, 0.0f, 0.0f, views[0], cur_cam, &pp_g[0], lr_pp);
    }
    const float err_x = std::fabs(views[0].camera.cx_offset_frac * float(W));
    const float err_y = std::fabs(views[0].camera.cy_offset_frac * float(H));
    float max_vm_diff = 0.0f;
    for (int k = 0; k < 16; ++k) {
        max_vm_diff = std::max(max_vm_diff, std::fabs(views[0].camera.viewmatrix[k] - locked_vm[k]));
    }
    std::printf("[Wave17 2/4] PP Recovery: err=(%.3f, %.3f) px, locked_vm_diff=%.2e, PSNR %.2f -> %.2f dB\n",
                err_x, err_y, max_vm_diff, init_psnr, final_psnr);
    if (err_x > 0.3f || err_y > 0.3f || max_vm_diff > 0.0f || final_psnr <= init_psnr + 8.0f) {
        std::fprintf(stderr, "FAIL: principal point recovery failed!\n");
        return false;
    }

    // 4b) IGSQ save/load round-trip preserves refined (cx_offset_frac, cy_offset_frac).
    const std::string tmp_opt = "/tmp/test_wave17_optimizer.bin";
    const float saved_cx = views[0].camera.cx_offset_frac;
    const float saved_cy = views[0].camera.cy_offset_frac;
    trainer.save_optimizer_state(tmp_opt, &views);
    views[0].camera.cx_offset_frac = 0.123f;
    views[0].camera.cy_offset_frac = -0.456f;
    const bool loaded = trainer.load_optimizer_state(tmp_opt, nullptr, nullptr, &views);
    std::filesystem::remove(tmp_opt);
    if (!loaded || views[0].camera.cx_offset_frac != saved_cx || views[0].camera.cy_offset_frac != saved_cy) {
        std::fprintf(stderr, "FAIL: IGSQ resume round-trip failed!\n");
        return false;
    }
    std::printf("[Wave17 4b ] IGSQ round-trip OK (cx=%.6f, cy=%.6f)\n", saved_cx, saved_cy);
    return true;
}

bool test_ema_math(MetalContext& ctx) {
    SynthCloud cloud = make_cloud(32, 23);
    MetalRasterizer rast(ctx);
    GaussianScene gs{};
    gs.count = cloud.count;
    gs.sh_degree = 0;
    gs.compact_box_mult = 1.0f;  // Smooth continuous alpha cutoff for finite-difference check
    gs.means3D = cloud.xyz.data();
    gs.scales_raw = cloud.scales.data();
    gs.rotations = cloud.rots.data();
    gs.opacities = cloud.ops.data();
    gs.sh_dc = cloud.dc.data();
    gs.sh_rest_f = cloud.rest.data();
    rast.upload_gaussians(gs);

    MetalTrainer trainer(ctx, rast);
    constexpr float decay = 0.8f;
    std::vector<std::array<double, 4>> ref(cloud.count);
    auto set_vals = [&](float offset) {
        float* sc = rast.scales_raw_buf().data_as<float>();
        float* op = rast.opacities_buf().data_as<float>();
        for (uint32_t i = 0; i < cloud.count; ++i) {
            sc[3u * i + 0u] = cloud.scales[3u * i + 0u] + offset;
            sc[3u * i + 1u] = cloud.scales[3u * i + 1u] - offset;
            sc[3u * i + 2u] = cloud.scales[3u * i + 2u] + 0.5f * offset;
            op[i] = cloud.ops[i] + 2.0f * offset;
        }
    };

    set_vals(0.0f);
    trainer.update_ema_scales_opacity(decay);
    for (uint32_t i = 0; i < cloud.count; ++i) {
        ref[i] = {cloud.scales[3u * i], cloud.scales[3u * i + 1u], cloud.scales[3u * i + 2u], cloud.ops[i]};
    }
    for (float off : {0.5f, -0.3f, 0.7f}) {
        set_vals(off);
        trainer.update_ema_scales_opacity(decay);
        for (uint32_t i = 0; i < cloud.count; ++i) {
            const double cur[4] = {
                double(cloud.scales[3u * i]) + off,
                double(cloud.scales[3u * i + 1u]) - off,
                double(cloud.scales[3u * i + 2u]) + 0.5 * off,
                double(cloud.ops[i]) + 2.0 * off,
            };
            for (int k = 0; k < 4; ++k) ref[i][k] = cur[k] * (1.0 - decay) + ref[i][k] * decay;
        }
    }
    set_vals(9.9f);
    trainer.apply_ema_scales_opacity();
    const float* sc = rast.scales_raw_buf().data_as<float>();
    const float* op = rast.opacities_buf().data_as<float>();
    double max_err = 0.0;
    for (uint32_t i = 0; i < cloud.count; ++i) {
        max_err = std::max(max_err, std::fabs(double(sc[3u * i + 0u]) - ref[i][0]));
        max_err = std::max(max_err, std::fabs(double(sc[3u * i + 1u]) - ref[i][1]));
        max_err = std::max(max_err, std::fabs(double(sc[3u * i + 2u]) - ref[i][2]));
        max_err = std::max(max_err, std::fabs(double(op[i]) - ref[i][3]));
    }
    std::printf("[Wave17 3/4] EMA math check: max_err=%.2e\n", max_err);
    if (max_err >= 1.0e-5) return false;

    // Verify count-preserving Morton reorder invalidates EMA so stale entries are never mixed.
    DensityManager density(ctx, rast, trainer);
    density.reorder_morton();
    if (trainer.ema_initialized()) {
        std::fprintf(stderr, "FAIL: reorder_morton() did not reset EMA!\n");
        return false;
    }
    return true;
}

bool test_color_match(MetalContext& ctx) {
    constexpr uint32_t W = 128, H = 96;
    constexpr size_t NV = 6, NP = 64;
    ColmapScene scene{};
    scene.points_xyz.resize(NP * 3u);
    std::vector<std::array<double, 3>> true_lin(NP);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> up(-0.5f, 0.5f);
    std::uniform_real_distribution<double> ul(0.18, 0.45);
    for (size_t i = 0; i < NP; ++i) {
        scene.points_xyz[3u * i + 0u] = up(rng);
        scene.points_xyz[3u * i + 1u] = up(rng);
        scene.points_xyz[3u * i + 2u] = up(rng);
        true_lin[i] = {ul(rng), ul(rng), ul(rng)};
    }
    const std::array<std::array<double, 3>, NV> gains = {{
        {0.70, 0.72, 0.68},
        {1.35, 1.30, 1.40},
        {0.85, 1.00, 1.20},
        {1.15, 0.90, 0.80},
        {1.00, 1.00, 1.00},
        {0.80, 0.85, 0.90},
    }};
    const size_t plane = size_t(W) * H;
    scene.train_views.resize(NV);
    for (size_t vi = 0; vi < NV; ++vi) {
        auto& v = scene.train_views[vi];
        v.id = int(vi);
        v.width = W;
        v.height = H;
        v.camera = make_lookat_camera({0.25 * double(vi) - 0.6, 0.0, 2.5}, {0.0, 0.0, 0.0});
        std::vector<uint8_t> img(plane * 3u, 128u);
        // Set pixel (0,0) to clipped white highlight (255) to verify shoulder preservation.
        img[0] = 255u; img[plane] = 255u; img[2u * plane] = 255u;
        for (size_t pi = 0; pi < NP; ++pi) {
            const double wx = scene.points_xyz[3u * pi];
            const double wy = scene.points_xyz[3u * pi + 1u];
            const double wz = scene.points_xyz[3u * pi + 2u];
            const auto& M = v.camera.viewmatrix;
            const double px = M[0] * wx + M[4] * wy + M[8] * wz + M[12];
            const double py = M[1] * wx + M[5] * wy + M[9] * wz + M[13];
            const double pz = M[2] * wx + M[6] * wy + M[10] * wz + M[14];
            const double fx = double(W) / (2.0 * double(v.camera.tan_fovx));
            const double fy = double(H) / (2.0 * double(v.camera.tan_fovy));
            const int ix = int(std::llround(fx * (px / pz) + double(camera_cx_px(v.camera, W))));
            const int iy = int(std::llround(fy * (py / pz) + double(camera_cy_px(v.camera, H))));
            if (ix < 1 || iy < 1 || ix >= int(W) - 1 || iy >= int(H) - 1) continue;
            for (int c = 0; c < 3; ++c) {
                const double srgb = color_match_detail::linear_to_srgb(true_lin[pi][c] * gains[vi][c]);
                img[size_t(c) * plane + size_t(iy) * W + size_t(ix)] =
                    static_cast<uint8_t>(std::clamp(std::llround(srgb * 255.0), 0ll, 255ll));
            }
        }
        v.image_chw.upload(ctx.mtl_device(), img.data(), img.size());
    }

    auto measure_spread = [&]() {
        double sum_var = 0.0;
        size_t n = 0;
        for (size_t pi = 0; pi < NP; ++pi) {
            const double wx = scene.points_xyz[3u * pi];
            const double wy = scene.points_xyz[3u * pi + 1u];
            const double wz = scene.points_xyz[3u * pi + 2u];
            for (int c = 0; c < 3; ++c) {
                std::vector<double> vals;
                for (const auto& v : scene.train_views) {
                    const auto& M = v.camera.viewmatrix;
                    const double px = M[0] * wx + M[4] * wy + M[8] * wz + M[12];
                    const double py = M[1] * wx + M[5] * wy + M[9] * wz + M[13];
                    const double pz = M[2] * wx + M[6] * wy + M[10] * wz + M[14];
                    const double fx = double(W) / (2.0 * double(v.camera.tan_fovx));
                    const double fy = double(H) / (2.0 * double(v.camera.tan_fovy));
                    const int ix = int(std::llround(fx * (px / pz) + double(camera_cx_px(v.camera, W))));
                    const int iy = int(std::llround(fy * (py / pz) + double(camera_cy_px(v.camera, H))));
                    if (ix < 1 || iy < 1 || ix >= int(W) - 1 || iy >= int(H) - 1) continue;
                    const uint8_t u8 = v.image_chw.data_as<uint8_t>()[size_t(c) * plane + size_t(iy) * W + size_t(ix)];
                    vals.push_back(std::log(std::max(color_match_detail::srgb_to_linear(double(u8) / 255.0), 1.0e-4)));
                }
                if (vals.size() < 3u) continue;
                double mean = 0.0;
                for (double x : vals) mean += x;
                mean /= double(vals.size());
                double var = 0.0;
                for (double x : vals) var += (x - mean) * (x - mean);
                sum_var += var / double(vals.size());
                ++n;
            }
        }
        return n > 0 ? sum_var / double(n) : 0.0;
    };

    const double var_before = measure_spread();
    const auto cm = apply_linear_color_match(scene);
    const double var_after = measure_spread();
    bool white_preserved = true;
    for (const auto& v : scene.train_views) {
        const uint8_t* p = v.image_chw.data_as<uint8_t>();
        if (p[0] < 254u || p[plane] < 254u || p[2u * plane] < 254u) white_preserved = false;
    }
    std::printf("[Wave17 4/4] ColorMatch: applied=%d tracks=%zu gains=%.3f..%.3f logvar %.5f -> %.5f white_ok=%d\n",
                cm.applied ? 1 : 0, cm.tracks_used, cm.min_gain, cm.max_gain, var_before, var_after, white_preserved ? 1 : 0);
    return cm.applied && white_preserved && var_after < var_before * 0.15;
}

}  // namespace

int main() {
    MetalContext ctx;
    bool ok = true;
    ok = test_pp_finite_diff_and_recovery(ctx) && ok;
    ok = test_ema_math(ctx) && ok;
    ok = test_color_match(ctx) && ok;
    std::printf("Wave 17 tests: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
