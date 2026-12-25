#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/metal_trainer.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace igs_metal;

CameraParams make_lookat_camera(const std::array<double, 3>& eye,
                                const std::array<double, 3>& target,
                                float tan_fovx = 0.6f,
                                float tan_fovy = 0.45f) {
    auto sub = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    auto cross = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
    };
    auto norm = [](std::array<double, 3> a) {
        double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<double, 3>{a[0] / n, a[1] / n, a[2] / n};
    };
    auto fwd = norm(sub(target, eye));
    std::array<double, 3> up{0.0, 1.0, 0.0};
    auto right = norm(cross(fwd, up));
    auto down = norm(cross(fwd, right));
    // W2C rotation rows: right, down, fwd
    double R[9] = {
        right[0], right[1], right[2],
        down[0],  down[1],  down[2],
        fwd[0],   fwd[1],   fwd[2],
    };
    double t[3] = {
        -(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]),
        -(R[3] * eye[0] + R[4] * eye[1] + R[5] * eye[2]),
        -(R[6] * eye[0] + R[7] * eye[1] + R[8] * eye[2]),
    };
    CameraParams c{};
    c.viewmatrix[0] = float(R[0]); c.viewmatrix[1] = float(R[3]); c.viewmatrix[2] = float(R[6]); c.viewmatrix[3] = 0.0f;
    c.viewmatrix[4] = float(R[1]); c.viewmatrix[5] = float(R[4]); c.viewmatrix[6] = float(R[7]); c.viewmatrix[7] = 0.0f;
    c.viewmatrix[8] = float(R[2]); c.viewmatrix[9] = float(R[5]); c.viewmatrix[10] = float(R[8]); c.viewmatrix[11] = 0.0f;
    c.viewmatrix[12] = float(t[0]); c.viewmatrix[13] = float(t[1]); c.viewmatrix[14] = float(t[2]); c.viewmatrix[15] = 1.0f;
    c.campos[0] = float(eye[0]); c.campos[1] = float(eye[1]); c.campos[2] = float(eye[2]);
    c.tan_fovx = tan_fovx;
    c.tan_fovy = tan_fovy;
    return c;
}

struct SyntheticCloud {
    std::vector<float> xyz, scales, rots, ops, dc, rest;
    uint32_t count = 0;
};

SyntheticCloud make_cloud(uint32_t P, uint32_t seed) {
    SyntheticCloud c;
    c.count = P;
    c.xyz.resize(P * 3u);
    c.scales.resize(P * 3u);
    c.rots.resize(P * 4u);
    c.ops.resize(P);
    c.dc.resize(P * 3u);
    c.rest.resize(P * IGS_SH_REST_VALUES);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u_pos(-0.9f, 0.9f);
    std::uniform_real_distribution<float> u_sc(-2.6f, -1.5f);
    std::uniform_real_distribution<float> u_q(-1.0f, 1.0f);
    std::uniform_real_distribution<float> u_op(-0.3f, 1.4f);
    std::uniform_real_distribution<float> u_dc(-1.2f, 1.2f);
    std::uniform_real_distribution<float> u_sh(-0.35f, 0.35f);

    for (uint32_t i = 0; i < P; ++i) {
        c.xyz[3 * i + 0] = u_pos(rng);
        c.xyz[3 * i + 1] = u_pos(rng);
        c.xyz[3 * i + 2] = u_pos(rng);
        c.scales[3 * i + 0] = u_sc(rng);
        c.scales[3 * i + 1] = u_sc(rng);
        c.scales[3 * i + 2] = u_sc(rng);
        float q0 = u_q(rng), q1 = u_q(rng), q2 = u_q(rng), q3 = u_q(rng);
        float n = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-8f;
        c.rots[4 * i + 0] = q0 / n;
        c.rots[4 * i + 1] = q1 / n;
        c.rots[4 * i + 2] = q2 / n;
        c.rots[4 * i + 3] = q3 / n;
        c.ops[i] = u_op(rng);
        c.dc[3 * i + 0] = u_dc(rng);
        c.dc[3 * i + 1] = u_dc(rng);
        c.dc[3 * i + 2] = u_dc(rng);
        for (uint32_t k = 0; k < IGS_SH_REST_VALUES; ++k) {
            c.rest[size_t(i) * IGS_SH_REST_VALUES + k] = u_sh(rng);
        }
    }
    return c;
}

double rotation_error_deg(const CameraParams& a, const CameraParams& b) {
    // R_rel = R_a * R_b^T
    double Ra[9] = {
        a.viewmatrix[0], a.viewmatrix[4], a.viewmatrix[8],
        a.viewmatrix[1], a.viewmatrix[5], a.viewmatrix[9],
        a.viewmatrix[2], a.viewmatrix[6], a.viewmatrix[10],
    };
    double Rb[9] = {
        b.viewmatrix[0], b.viewmatrix[4], b.viewmatrix[8],
        b.viewmatrix[1], b.viewmatrix[5], b.viewmatrix[9],
        b.viewmatrix[2], b.viewmatrix[6], b.viewmatrix[10],
    };
    double tr = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) tr += Ra[r * 3 + k] * Rb[r * 3 + k];
    }
    double cos_ang = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cos_ang) * (180.0 / M_PI);
}

double trans_error(const CameraParams& a, const CameraParams& b) {
    double dx = double(a.campos[0]) - double(b.campos[0]);
    double dy = double(a.campos[1]) - double(b.campos[1]);
    double dz = double(a.campos[2]) - double(b.campos[2]);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool test_pose_grad_finite_diff(MetalContext& ctx, bool use_2dgs_normal) {
    const uint32_t W = 96, H = 72;
    const std::array<float, 3> bg = {0.1f, 0.12f, 0.15f};
    // Place 24 anisotropic SH=3 Gaussians cleanly inside the frustum with distinct depths so
    // finite differences at +/-eps do not cross discrete depth-sort swap or frustum-edge discontinuities.
    SyntheticCloud cloud = make_cloud(24, use_2dgs_normal ? 1337u : 42u);
    for (uint32_t i = 0; i < cloud.count; ++i) {
        cloud.xyz[3 * i + 0] *= 0.55f;
        cloud.xyz[3 * i + 1] *= 0.45f;
        cloud.xyz[3 * i + 2] = -0.7f + 1.4f * (float(i) / float(cloud.count - 1u));
        cloud.ops[i] = std::min(cloud.ops[i], 0.4f);
    }
    if (use_2dgs_normal) {
        // Place 8 large overlapping 2DGS disks tilted gently toward the camera so all disks
        // face the camera cleanly (no s_flip sign flip) and cover the full frame (constant normal_count_valid).
        cloud.count = 8;
        cloud.xyz.resize(cloud.count * 3u);
        cloud.scales.resize(cloud.count * 3u);
        cloud.rots.resize(cloud.count * 4u);
        cloud.ops.resize(cloud.count);
        cloud.dc.resize(cloud.count * 3u);
        cloud.rest.resize(cloud.count * IGS_SH_REST_VALUES);
        for (uint32_t i = 0; i < cloud.count; ++i) {
            const float gx = (float(i % 4u) - 1.5f) * 0.45f;
            const float gy = (float(i / 4u) - 0.5f) * 0.55f;
            cloud.xyz[3 * i + 0] = gx;
            cloud.xyz[3 * i + 1] = gy;
            cloud.xyz[3 * i + 2] = -0.35f + 0.1f * float(i);
            cloud.scales[3 * i + 0] = 0.55f;
            cloud.scales[3 * i + 1] = 0.55f;
            cloud.scales[3 * i + 2] = -10.0f;
            // Small tilt (~20 deg) around X/Y so disk normal faces camera cleanly.
            float q0 = 0.92f, q1 = 0.22f * ((i & 1u) ? 1.0f : -1.0f), q2 = -0.28f * ((i & 2u) ? 1.0f : -1.0f), q3 = 0.10f;
            float n = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            cloud.rots[4 * i + 0] = q0 / n;
            cloud.rots[4 * i + 1] = q1 / n;
            cloud.rots[4 * i + 2] = q2 / n;
            cloud.rots[4 * i + 3] = q3 / n;
            cloud.ops[i] = 2.8f;
        }
    }

    MetalRasterizer rast(ctx);
    rast.set_filter_2d_var(0.1f);
    rast.set_2dgs(use_2dgs_normal);

    GaussianScene gs{};
    gs.count = cloud.count;
    gs.sh_degree = 3;
    gs.compact_box_mult = 0.25f;
    gs.means3D = cloud.xyz.data();
    gs.scales_raw = cloud.scales.data();
    gs.rotations = cloud.rots.data();
    gs.opacities = cloud.ops.data();
    gs.sh_dc = cloud.dc.data();
    gs.sh_rest_f = cloud.rest.data();
    rast.upload_gaussians(gs);

    MetalTrainer trainer(ctx, rast);
    const CameraParams cam0 = make_lookat_camera({0.4, 0.25, -3.2}, {0.0, 0.0, 0.0});
    CameraParams cam_tgt{};
    apply_se3_tangent_to_camera(cam0, {0.04, -0.03, 0.02, 0.06, -0.05, 0.04}, cam_tgt);

    // Render target image from cam_tgt and convert to uint8 CHW
    MetalBuffer pred_tgt, target_u8;
    rast.forward_training(cam_tgt, W, H, bg, 1.0f, pred_tgt, false);
    const size_t n_chw = size_t(W) * H * 3u;
    std::vector<uint8_t> tgt_bytes(n_chw);
    const float* pf = pred_tgt.data_as<float>();
    for (size_t i = 0; i < n_chw; ++i) {
        tgt_bytes[i] = static_cast<uint8_t>(std::clamp(pf[i] * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    target_u8.upload(ctx.mtl_device(), tgt_bytes.data(), n_chw);

    // Use pure L2 loss (smooth everywhere, no kinks at 0) for crisp central finite-difference verification.
    LossConfig lcfg{};
    lcfg.lambda_l1 = 0.0f;
    lcfg.lambda_dssim = 0.0f;
    lcfg.lambda_l2 = 1.0f;
    const float lambda_n = use_2dgs_normal ? 0.2f : 0.0f;

    auto eval_loss = [&](const CameraParams& c) -> double {
        MetalBuffer pred, depth, normal, dL_pix, dL_n, dL_d;
        RenderTimings ft{};
        rast.forward_training_prepare(c, W, H, 1.0f, pred, &ft, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        if (use_2dgs_normal) {
            rast.encode_compute_projected_normals(enc, c, W, H, 1.0f);
            rast.encode_forward_training_render_depth_normal(enc, W, H, bg, pred, depth, normal, &ft);
        } else {
            rast.encode_forward_training_render(enc, W, H, bg, pred, &ft);
        }
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        double total = trainer.compute_loss(pred, target_u8, W, H, lcfg, dL_pix);
        if (use_2dgs_normal) {
            total += trainer.compute_normal_consistency_loss(normal, depth, rast.final_T_buf(), c, W, H,
                                                             lambda_n, dL_n, dL_d);
        }
        return total;
    };

    // Analytical gradient at cam0 via train_batch_step_ex with lr=0 (no parameter modification)
    AdamConfig ac_zero{};
    ac_zero.lr_xyz = 0.0f; ac_zero.lr_scales = 0.0f; ac_zero.lr_rotations = 0.0f;
    ac_zero.lr_opacities = 0.0f; ac_zero.lr_sh_dc = 0.0f; ac_zero.lr_sh_rest = 0.0f;
    std::vector<std::array<float, 6>> pose_grads;
    BatchOptions bo{};
    bo.lambda_normal = lambda_n;
    bo.compute_pose_grads = true;
    bo.out_pose_grads = &pose_grads;
    bo.fuse_single_view = true;
    bo.async_pipeline = false;

    trainer.train_batch_step_ex({cam0}, {&target_u8}, {W}, {H}, bg, lcfg, ac_zero, bo);
    const auto g_ana = pose_grads[0];

    std::array<double, 6> g_fd{};
    const double eps = use_2dgs_normal ? 1.0e-3 : 1.0e-4;
    for (int k = 0; k < 6; ++k) {
        std::array<double, 6> dp{}, dm{};
        dp[k] = eps;
        dm[k] = -eps;
        CameraParams cp{}, cm{};
        apply_se3_tangent_to_camera(cam0, dp, cp);
        apply_se3_tangent_to_camera(cam0, dm, cm);
        const double lp = eval_loss(cp);
        const double lm = eval_loss(cm);
        g_fd[k] = (lp - lm) / (2.0 * eps);
    }

    double dot_val = 0.0, na = 0.0, nf = 0.0, diff2 = 0.0, max_rel = 0.0;
    for (int k = 0; k < 6; ++k) {
        const double a = double(g_ana[k]);
        const double f = g_fd[k];
        dot_val += a * f;
        na += a * a;
        nf += f * f;
        diff2 += (a - f) * (a - f);
        const double rel = std::abs(a - f) / std::max(5.0e-3, std::max(std::abs(a), std::abs(f)));
        max_rel = std::max(max_rel, rel);
    }
    const double cos_sim = dot_val / (std::sqrt(na * nf) + 1e-18);
    const double l2_rel = std::sqrt(diff2) / (std::sqrt(nf) + 1e-18);
    std::printf("[Wave12] Pose FD (%s): cos=%.6f  l2_rel=%.4f  max_rel=%.4f\n",
                use_2dgs_normal ? "2DGS+Normal" : "3DGS+SH3+Mip", cos_sim, l2_rel, max_rel);
    for (int k = 0; k < 6; ++k) {
        std::printf("   dof[%d]: ana=%+.6f  fd=%+.6f\n", k, g_ana[k], g_fd[k]);
    }
    return (cos_sim > 0.999 && l2_rel < 0.03 && max_rel < 0.05);
}

bool test_pose_recovery_convergence(MetalContext& ctx) {
    const uint32_t W = 128, H = 96;
    const uint32_t N_VIEWS = 6;
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    const auto cloud = make_cloud(96, 777u);

    MetalRasterizer rast(ctx);
    rast.set_filter_2d_var(0.1f);
    GaussianScene gs{};
    gs.count = cloud.count;
    gs.sh_degree = 2;
    gs.compact_box_mult = 0.25f;
    gs.means3D = cloud.xyz.data();
    gs.scales_raw = cloud.scales.data();
    gs.rotations = cloud.rots.data();
    gs.opacities = cloud.ops.data();
    gs.sh_dc = cloud.dc.data();
    gs.sh_rest_f = cloud.rest.data();
    rast.upload_gaussians(gs);

    std::vector<CameraParams> gt_cams(N_VIEWS);
    std::vector<ColmapView> noisy_views(N_VIEWS);
    std::vector<CameraParams> cur_cams(N_VIEWS);

    std::mt19937 rng(99);
    std::uniform_real_distribution<double> u_rot(-0.06, 0.06);    // ~ +/- 3.4 deg
    std::uniform_real_distribution<double> u_tr(-0.10, 0.10);

    for (uint32_t i = 0; i < N_VIEWS; ++i) {
        const double ang = (2.0 * M_PI * i) / N_VIEWS;
        gt_cams[i] = make_lookat_camera({3.0 * std::cos(ang), 0.3 * std::sin(2.0 * ang), 3.0 * std::sin(ang)},
                                        {0.0, 0.0, 0.0});
        MetalBuffer pred;
        rast.forward_training(gt_cams[i], W, H, bg, 1.0f, pred, false);
        const size_t n_chw = size_t(W) * H * 3u;
        std::vector<uint8_t> bytes(n_chw);
        const float* pf = pred.data_as<float>();
        for (size_t k = 0; k < n_chw; ++k) {
            bytes[k] = static_cast<uint8_t>(std::clamp(pf[k] * 255.0f + 0.5f, 0.0f, 255.0f));
        }
        noisy_views[i].width = W;
        noisy_views[i].height = H;
        noisy_views[i].image_chw.upload(ctx.mtl_device(), bytes.data(), n_chw);

        std::array<double, 6> noise = {u_rot(rng), u_rot(rng), u_rot(rng), u_tr(rng), u_tr(rng), u_tr(rng)};
        apply_se3_tangent_to_camera(gt_cams[i], noise, noisy_views[i].camera,
                                    &noisy_views[i].position, &noisy_views[i].rotation);
        cur_cams[i] = noisy_views[i].camera;
    }

    auto measure_pose_err = [&](double& mean_rot, double& mean_tr) {
        mean_rot = 0.0; mean_tr = 0.0;
        for (uint32_t i = 0; i < N_VIEWS; ++i) {
            mean_rot += rotation_error_deg(cur_cams[i], gt_cams[i]);
            mean_tr += trans_error(cur_cams[i], gt_cams[i]);
        }
        mean_rot /= N_VIEWS;
        mean_tr /= N_VIEWS;
    };

    MetalTrainer trainer(ctx, rast);
    CameraPoseOptimizer pose_opt;
    pose_opt.init(noisy_views);

    LossConfig lcfg{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac_zero{};
    ac_zero.lr_xyz = 0.0f; ac_zero.lr_scales = 0.0f; ac_zero.lr_rotations = 0.0f;
    ac_zero.lr_opacities = 0.0f; ac_zero.lr_sh_dc = 0.0f; ac_zero.lr_sh_rest = 0.0f;

    double init_rot = 0.0, init_tr = 0.0;
    measure_pose_err(init_rot, init_tr);

    float init_psnr = 0.0f, final_psnr = 0.0f;
    const uint32_t STEPS = 180;
    for (uint32_t step = 0; step < STEPS; ++step) {
        float psnr_sum = 0.0f;
        const float lr = 5.0e-3f * std::pow(0.05f, float(step) / float(STEPS));
        for (uint32_t i = 0; i < N_VIEWS; ++i) {
            std::vector<std::array<float, 6>> pg;
            BatchOptions bo{};
            bo.compute_pose_grads = true;
            bo.out_pose_grads = &pg;
            bo.fuse_single_view = true;
            bo.async_pipeline = false;
            const auto res = trainer.train_batch_step_ex(
                {cur_cams[i]}, {&noisy_views[i].image_chw}, {W}, {H}, bg, lcfg, ac_zero, bo);
            psnr_sum += res.psnr;
            pose_opt.step_view(i, pg[0], lr, lr * 1.5f, 0.0f, noisy_views[i], cur_cams[i]);
        }
        if (step == 0) init_psnr = psnr_sum / N_VIEWS;
        if (step + 1 == STEPS) final_psnr = psnr_sum / N_VIEWS;
    }

    double final_rot = 0.0, final_tr = 0.0;
    measure_pose_err(final_rot, final_tr);
    std::printf("[Wave12] Pose Recovery: rot %.2f deg -> %.2f deg, trans %.4f -> %.4f, PSNR %.2f -> %.2f dB\n",
                init_rot, final_rot, init_tr, final_tr, init_psnr, final_psnr);
    return (final_rot < init_rot * 0.25 && final_tr < init_tr * 0.25 && final_psnr > init_psnr + 8.0f);
}

}  // namespace

int main() {
    MetalContext ctx;
    std::printf("[Wave12] Device: %s\n", ctx.device_name().c_str());

    if (!test_pose_grad_finite_diff(ctx, false)) {
        std::fprintf(stderr, "FAIL: 3DGS+SH3+Mip pose gradient finite-diff check failed\n");
        return 1;
    }
    if (!test_pose_grad_finite_diff(ctx, true)) {
        std::fprintf(stderr, "FAIL: 2DGS+Normal pose gradient finite-diff check failed\n");
        return 1;
    }
    if (!test_pose_recovery_convergence(ctx)) {
        std::fprintf(stderr, "FAIL: Pose recovery convergence check failed\n");
        return 1;
    }

    std::printf("ALL WAVE 12 TESTS PASSED\n");
    return 0;
}
