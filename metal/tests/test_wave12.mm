#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/live_train_session.h"
#include "metal/training/metal_trainer.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <compression.h>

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

namespace fs = std::filesystem;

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

void write_rgb_png(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(
            const_cast<uint8_t*>(rgba), w, h, 8, w * 4u, cs,
            static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) | static_cast<uint32_t>(kCGBitmapByteOrderDefault));
        CGImageRef img = CGBitmapContextCreateImage(gc);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGContextRelease(gc);
        CGColorSpaceRelease(cs);
    }
}

void write_u16_png(const std::string& path, const uint16_t* gray16, uint32_t w, uint32_t h) {
    @autoreleasepool {
        // ImageIO 16-bit gray expects big-endian uint16 with kCGBitmapByteOrder16Big
        std::vector<uint16_t> be(size_t(w) * h);
        for (size_t i = 0; i < be.size(); ++i) {
            be[i] = static_cast<uint16_t>((gray16[i] >> 8) | (gray16[i] << 8));
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, be.data(), be.size() * 2u, nullptr);
        CGImageRef img = CGImageCreate(
            w, h, 16, 16, w * 2u, cs,
            static_cast<uint32_t>(kCGImageAlphaNone) | static_cast<uint32_t>(kCGBitmapByteOrder16Big),
            prov, nullptr, false, kCGRenderingIntentDefault);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGDataProviderRelease(prov);
        CGColorSpaceRelease(cs);
    }
}

// Forward-distorts an analytic smooth RGB gradient image with the given model and verifies
// colmap_loader.mm undistortion recovers the exact undistorted gradient + constant depth.
bool test_extended_distortion_models(MetalContext& ctx) {
    const uint32_t W = 96, H = 72;
    const double fx = 72.0, fy = 72.0;
    const double cx = 0.5 * double(W - 1u), cy = 0.5 * double(H - 1u);

    struct ModelSpec {
        const char* name;
        int id;
        std::string cam_params;
        std::array<double, 8> dp;
    };
    const ModelSpec specs[] = {
        {"FULL_OPENCV", 6, "72 72 47.5 35.5 -0.18 0.04 0.002 -0.001 -0.01 0.05 -0.01 0.005",
         {-0.18, 0.04, 0.002, -0.001, -0.01, 0.05, -0.01, 0.005}},
        {"SIMPLE_RADIAL_FISHEYE", 8, "72 47.5 35.5 0.12",
         {0.12, 0, 0, 0, 0, 0, 0, 0}},
        {"RADIAL_FISHEYE", 9, "72 47.5 35.5 0.10 -0.04",
         {0.10, -0.04, 0, 0, 0, 0, 0, 0}},
    };

    auto ref_rgb = [&](double x, double y, uint8_t out[3]) {
        double r = std::clamp(0.5 + 0.45 * x, 0.0, 1.0);
        double g = std::clamp(0.5 + 0.45 * y, 0.0, 1.0);
        double b = std::clamp(0.5 + 0.30 * (x - y), 0.0, 1.0);
        out[0] = static_cast<uint8_t>(std::lround(r * 255.0));
        out[1] = static_cast<uint8_t>(std::lround(g * 255.0));
        out[2] = static_cast<uint8_t>(std::lround(b * 255.0));
    };

    auto forward_distort = [&](int id, const std::array<double, 8>& d, double x, double y, double& xd, double& yd) {
        if (id == 6) {
            double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
            double rad = (1.0 + d[0] * r2 + d[1] * r4 + d[4] * r6) / (1.0 + d[5] * r2 + d[6] * r4 + d[7] * r6);
            xd = x * rad + 2.0 * d[2] * x * y + d[3] * (r2 + 2.0 * x * x);
            yd = y * rad + d[2] * (r2 + 2.0 * y * y) + 2.0 * d[3] * x * y;
        } else {
            double r = std::sqrt(x * x + y * y);
            if (r < 1e-8) { xd = x; yd = y; return; }
            double th = std::atan(r), th2 = th * th, th4 = th2 * th2;
            double poly = 1.0 + d[0] * th2 + (id == 9 ? d[1] * th4 : 0.0);
            double s = (th * poly) / r;
            xd = x * s; yd = y * s;
        }
    };

    const fs::path base = fs::temp_directory_path() / "instantgs_wave12_dist";
    fs::remove_all(base);

    for (const auto& sp : specs) {
        const fs::path root = base / sp.name;
        fs::create_directories(root / "images");
        fs::create_directories(root / "depths");
        fs::create_directories(root / "sparse" / "0");

        // Synthesize distorted image by Newton-inverting forward_distort at each distorted pixel (u_d, v_d).
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255);
        std::vector<uint16_t> dep16(size_t(W) * H, 2500u);  // 2.500 m
        for (uint32_t v = 0; v < H; ++v) {
            for (uint32_t u = 0; u < W; ++u) {
                const double xd_t = (double(u) - cx) / fx;
                const double yd_t = (double(v) - cy) / fy;
                double x = xd_t, y = yd_t;
                for (int it = 0; it < 12; ++it) {
                    double fx0, fy0, fxx, fyx, fxy, fyy;
                    const double h = 1e-5;
                    forward_distort(sp.id, sp.dp, x, y, fx0, fy0);
                    forward_distort(sp.id, sp.dp, x + h, y, fxx, fyx);
                    forward_distort(sp.id, sp.dp, x, y + h, fxy, fyy);
                    double j00 = (fxx - fx0) / h, j01 = (fxy - fx0) / h;
                    double j10 = (fyx - fy0) / h, j11 = (fyy - fy0) / h;
                    double det = j00 * j11 - j01 * j10;
                    if (std::fabs(det) < 1e-10) break;
                    double ex = fx0 - xd_t, ey = fy0 - yd_t;
                    x -= (j11 * ex - j01 * ey) / det;
                    y -= (-j10 * ex + j00 * ey) / det;
                }
                uint8_t c[3];
                ref_rgb(x, y, c);
                const size_t idx = (size_t(v) * W + u) * 4u;
                rgba[idx + 0] = c[0]; rgba[idx + 1] = c[1]; rgba[idx + 2] = c[2]; rgba[idx + 3] = 255;
            }
        }
        write_rgb_png((root / "images" / "v0.png").string(), rgba.data(), W, H);
        write_u16_png((root / "depths" / "v0.png").string(), dep16.data(), W, H);

        {
            std::ofstream f(root / "sparse" / "0" / "cameras.txt");
            f << "1 " << sp.name << " " << W << " " << H << " " << sp.cam_params << "\n";
        }
        {
            std::ofstream f(root / "sparse" / "0" / "images.txt");
            f << "1 1 0 0 0 0 0 3 1 v0.png\n\n";
        }
        {
            std::ofstream f(root / "sparse" / "0" / "points3D.txt");
            f << "1 0 0 0 128 128 128 0\n";
        }

        SceneLoadOptions lo{};
        lo.undistort = true;
        lo.resolution = 1;
        auto sc = load_scene(ctx, root.string(), lo);
        if (sc.undistorted_view_count != 1u || sc.depth_view_count != 1u) {
            std::fprintf(stderr, "FAIL: %s undistort/depth counts wrong (%zu, %zu)\n",
                         sp.name, sc.undistorted_view_count, sc.depth_view_count);
            fs::remove_all(base);
            return false;
        }
        const auto& v0 = sc.train_views[0];
        const uint8_t* chw = v0.image_chw.data_as<uint8_t>();
        const float* dep = v0.depth_f32.data_as<float>();
        const size_t plane = size_t(W) * H;
        double max_rgb_err = 0.0, max_dep_err = 0.0;
        for (uint32_t y = 14; y < H - 14; ++y) {
            for (uint32_t x = 14; x < W - 14; ++x) {
                uint8_t exp_c[3];
                ref_rgb((double(x) - cx) / fx, (double(y) - cy) / fy, exp_c);
                const size_t p = size_t(y) * W + x;
                for (int ch = 0; ch < 3; ++ch) {
                    max_rgb_err = std::max(max_rgb_err, std::abs(double(chw[ch * plane + p]) - double(exp_c[ch])));
                }
                max_dep_err = std::max(max_dep_err, std::abs(double(dep[p]) - 2.5));
            }
        }
        std::printf("[Wave12] Distortion %s: max_rgb_err=%.2f/255  max_depth_err=%.5f m\n",
                    sp.name, max_rgb_err, max_dep_err);
        if (max_rgb_err > 2.5 || max_dep_err > 0.005) {
            fs::remove_all(base);
            return false;
        }
    }
    fs::remove_all(base);
    return true;
}

bool test_raw_polycam_and_record3d_loaders(MetalContext& ctx) {
    const uint32_t W = 64, H = 48;
    const fs::path base = fs::temp_directory_path() / "instantgs_wave12_raw";
    fs::remove_all(base);

    // 1) Synthetic raw Polycam keyframes/ (with corrected_images + corrected_cameras + depth/)
    const fs::path poly = base / "polycam_raw";
    fs::create_directories(poly / "keyframes" / "corrected_images");
    fs::create_directories(poly / "keyframes" / "corrected_cameras");
    fs::create_directories(poly / "keyframes" / "depth");
    std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255);
    std::vector<uint16_t> dep16(size_t(W) * H, 2000u);  // 2.0 m in mm
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t p = (size_t(y) * W + x) * 4u;
            rgba[p + 0] = static_cast<uint8_t>((x * 255u) / W);
            rgba[p + 1] = static_cast<uint8_t>((y * 255u) / H);
            rgba[p + 2] = 160u;
        }
    }
    for (int i = 0; i < 3; ++i) {
        const std::string stem = "000" + std::to_string(i);
        write_rgb_png((poly / "keyframes" / "corrected_images" / (stem + ".png")).string(), rgba.data(), W, H);
        write_u16_png((poly / "keyframes" / "depth" / (stem + ".png")).string(), dep16.data(), W, H);
        std::ofstream cf(poly / "keyframes" / "corrected_cameras" / (stem + ".json"));
        cf << "{\n"
           << "  \"width\": " << W << ", \"height\": " << H << ",\n"
           << "  \"fx\": 55.0, \"fy\": 55.0, \"cx\": 31.5, \"cy\": 23.5,\n"
           << "  \"t_00\": 1, \"t_01\": 0, \"t_02\": 0, \"t_03\": " << (i - 1) * 0.4 << ",\n"
           << "  \"t_10\": 0, \"t_11\": 1, \"t_12\": 0, \"t_13\": 0.0,\n"
           << "  \"t_20\": 0, \"t_21\": 0, \"t_22\": 1, \"t_23\": 2.0\n"
           << "}\n";
    }
    {
        SceneLoadOptions lo{};
        lo.resolution = 1;
        auto sc = load_scene(ctx, poly.string(), lo);
        if (sc.dataset_type != "Polycam" || sc.train_views.size() != 3u ||
            sc.depth_view_count != 3u || sc.points_xyz.size() < 300u) {
            std::fprintf(stderr, "FAIL: Polycam load mismatch (type=%s views=%zu depths=%zu pts=%zu)\n",
                         sc.dataset_type.c_str(), sc.train_views.size(), sc.depth_view_count, sc.points_xyz.size() / 3u);
            fs::remove_all(base);
            return false;
        }
        const float d0 = sc.train_views[0].depth_f32.data_as<float>()[size_t(H / 2) * W + W / 2];
        if (std::fabs(d0 - 2.0f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: Polycam depth value %.4f != 2.0\n", d0);
            fs::remove_all(base);
            return false;
        }
        TrainConfig tc{};
        tc.iterations = 6;
        tc.opt_poses = true;
        tc.pose_from_iter = 1;
        tc.lambda_depth = 0.1f;
        tc.depth_mode = 1u;  // metric
        MetalRasterizer rast(ctx);
        LiveTrainSession live(ctx, rast, std::move(sc), tc, false, true, false, false, 0);
        live.step(6);
        std::printf("[Wave12] Raw Polycam keyframes: 3 views, LiDAR depth=%.3f m, %u pts, 6 live steps OK (loss=%.4f)\n",
                    d0, live.gaussian_count(), live.last_loss());
    }
    // Verify dataset-relative depths_dir override resolves against capture root (not CWD) for Polycam
    {
        fs::create_directories(poly / "custom_depths");
        std::vector<uint16_t> dep_custom(size_t(W) * H, 3500u);  // 3.5 m
        for (int i = 0; i < 3; ++i) {
            write_u16_png((poly / "custom_depths" / ("000" + std::to_string(i) + ".png")).string(), dep_custom.data(), W, H);
        }
        SceneLoadOptions lo{};
        lo.resolution = 1;
        lo.depths_dir = "custom_depths";
        auto sc = load_scene(ctx, poly.string(), lo);
        const float d_ov = sc.train_views[0].depth_f32.data_as<float>()[size_t(H / 2) * W + W / 2];
        if (sc.depth_view_count != 3u || std::fabs(d_ov - 3.5f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: Polycam relative depths_dir override failed (count=%zu, d=%.4f)\n",
                         sc.depth_view_count, d_ov);
            fs::remove_all(base);
            return false;
        }
    }

    // 2) Synthetic raw Record3D (metadata + rgbd/ with native LZFSE .depth)
    const fs::path r3d = base / "record3d_raw";
    fs::create_directories(r3d / "rgbd");
    const uint32_t dw = 32, dh = 24;
    std::vector<float> dep_f32(size_t(dw) * dh, 2.25f);
    std::vector<uint8_t> comp_buf(dep_f32.size() * sizeof(float) + 1024u);
    const size_t comp_sz = compression_encode_buffer(
        comp_buf.data(), comp_buf.size(),
        reinterpret_cast<const uint8_t*>(dep_f32.data()), dep_f32.size() * sizeof(float),
        nullptr, COMPRESSION_LZFSE);
    if (comp_sz == 0) {
        std::fprintf(stderr, "FAIL: compression_encode_buffer LZFSE returned 0\n");
        fs::remove_all(base);
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        write_rgb_png((r3d / "rgbd" / (std::to_string(i) + ".png")).string(), rgba.data(), W, H);
        std::ofstream df(r3d / "rgbd" / (std::to_string(i) + ".depth"), std::ios::binary);
        df.write(reinterpret_cast<const char*>(comp_buf.data()), static_cast<std::streamsize>(comp_sz));
    }
    {
        std::ofstream mf(r3d / "metadata");
        mf << "{\n"
           << "  \"w\": " << W << ", \"h\": " << H << ", \"dw\": " << dw << ", \"dh\": " << dh << ",\n"
           << "  \"K\": [55.0, 0, 0, 0, 55.0, 0, 31.5, 23.5, 1],\n"
           << "  \"poses\": [\n"
           << "    [0, 0, 0, 1, -0.4, 0.0, 2.25],\n"
           << "    [0, 0, 0, 1,  0.0, 0.0, 2.25],\n"
           << "    [0, 0, 0, 1,  0.4, 0.0, 2.25]\n"
           << "  ]\n"
           << "}\n";
    }
    {
        SceneLoadOptions lo{};
        lo.resolution = 1;
        lo.image_cache_mb = 32;  // also verify low-VRAM streaming re-decode of LZFSE .depth!
        auto sc = load_scene(ctx, r3d.string(), lo);
        if (sc.dataset_type != "Record3D" || sc.train_views.size() != 3u ||
            sc.depth_view_count != 3u || sc.points_xyz.size() < 300u) {
            std::fprintf(stderr, "FAIL: Record3D load mismatch (type=%s views=%zu depths=%zu pts=%zu)\n",
                         sc.dataset_type.c_str(), sc.train_views.size(), sc.depth_view_count, sc.points_xyz.size() / 3u);
            fs::remove_all(base);
            return false;
        }
        MetalBuffer img_re, mask_re, dep_re;
        uint32_t vp_re = 0;
        bool hm = false, hd = false;
        decode_view_full_res(ctx, sc.train_views[0], img_re, mask_re, vp_re, &hm, &dep_re, &hd);
        const float d0 = dep_re.data_as<float>()[size_t(H / 2) * W + W / 2];
        if (!hd || std::fabs(d0 - 2.25f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: Record3D LZFSE re-decode depth %.4f != 2.25 (hd=%d)\n", d0, hd ? 1 : 0);
            fs::remove_all(base);
            return false;
        }
        TrainConfig tc{};
        tc.iterations = 6;
        tc.lambda_depth = 0.1f;
        tc.depth_mode = 1u;
        MetalRasterizer rast(ctx);
        LiveTrainSession live(ctx, rast, std::move(sc), tc, false, true, false, false, 32);
        live.step(6);
        std::printf("[Wave12] Raw Record3D LZFSE: 3 views, depth=%.3f m (low-VRAM stream OK), %u pts, 6 live steps OK (loss=%.4f)\n",
                    d0, live.gaussian_count(), live.last_loss());
    }
    // Verify dataset-relative depths_dir override resolves against capture root for Record3D
    {
        fs::create_directories(r3d / "custom_depths");
        std::vector<uint16_t> dep_custom(size_t(W) * H, 4200u);  // 4.2 m
        for (int i = 0; i < 3; ++i) {
            write_u16_png((r3d / "custom_depths" / (std::to_string(i) + ".png")).string(), dep_custom.data(), W, H);
        }
        SceneLoadOptions lo{};
        lo.resolution = 1;
        lo.depths_dir = "custom_depths";
        auto sc = load_scene(ctx, r3d.string(), lo);
        const float d_ov = sc.train_views[0].depth_f32.data_as<float>()[size_t(H / 2) * W + W / 2];
        if (sc.depth_view_count != 3u || std::fabs(d_ov - 4.2f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: Record3D relative depths_dir override failed (count=%zu, d=%.4f)\n",
                         sc.depth_view_count, d_ov);
            fs::remove_all(base);
            return false;
        }
    }
    // Also verify explicit depths_dir pointing to native LZFSE .depth files preserves metadata dimensions
    {
        SceneLoadOptions lo{};
        lo.resolution = 1;
        lo.depths_dir = "rgbd";
        auto sc = load_scene(ctx, r3d.string(), lo);
        const float d_ov = sc.train_views[0].depth_f32.data_as<float>()[size_t(H / 2) * W + W / 2];
        if (sc.depth_view_count != 3u || std::fabs(d_ov - 2.25f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: Record3D explicit LZFSE depths_dir override failed (count=%zu, d=%.4f)\n",
                         sc.depth_view_count, d_ov);
            fs::remove_all(base);
            return false;
        }
    }

    fs::remove_all(base);
    return true;
}

void write_gray_u8_png(const std::string& path, const uint8_t* gray, uint32_t w, uint32_t h) {
    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGContextRef gc = CGBitmapContextCreate(
            const_cast<uint8_t*>(gray), w, h, 8, w, cs,
            static_cast<uint32_t>(kCGImageAlphaNone));
        CGImageRef img = CGBitmapContextCreateImage(gc);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        CGContextRelease(gc);
        CGColorSpaceRelease(cs);
    }
}

bool test_birefnet_manifest_mask_loading(MetalContext& ctx) {
    const uint32_t W = 32, H = 24;
    const fs::path base = fs::temp_directory_path() / "instantgs_wave12_birefnet";
    fs::remove_all(base);
    const fs::path ds = base / "scene";
    const fs::path mask_dir = base / "_birefnet_masks";
    fs::create_directories(ds / "camA");
    fs::create_directories(ds / "camB");
    fs::create_directories(ds / "old_masks");
    fs::create_directories(mask_dir / "camA");
    fs::create_directories(mask_dir / "camB");

    std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255);
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        rgba[4u * i + 0] = 180u;
        rgba[4u * i + 1] = 120u;
        rgba[4u * i + 2] = 90u;
    }
    const fs::path imgA = ds / "camA" / "000.png";
    const fs::path imgB = ds / "camB" / "000.png";
    write_rgb_png(imgA.string(), rgba.data(), W, H);
    write_rgb_png(imgB.string(), rgba.data(), W, H);

    // Dummy mask referenced in transforms.json (must be overridden by explicit opts.masks_dir)
    std::vector<uint8_t> dummy_zero(size_t(W) * H, 0u);
    write_gray_u8_png((ds / "old_masks" / "000.png").string(), dummy_zero.data(), W, H);

    // Distinct BiRefNet masks for colliding stem "000.png":
    // camA: left half valid (16*24 = 384 px); camB: top half valid (32*12 = 384 px)
    std::vector<uint8_t> mA(size_t(W) * H, 0u), mB(size_t(W) * H, 0u);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            if (x < W / 2) mA[size_t(y) * W + x] = 255u;
            if (y < H / 2) mB[size_t(y) * W + x] = 255u;
        }
    }
    write_gray_u8_png((mask_dir / "camA" / "000.png").string(), mA.data(), W, H);
    write_gray_u8_png((mask_dir / "camB" / "000.png").string(), mB.data(), W, H);

    const std::string canonA = fs::weakly_canonical(imgA).string();
    const std::string canonB = fs::weakly_canonical(imgB).string();
    {
        std::ofstream mf(mask_dir / ".birefnet_cache_manifest.json");
        mf << "{\n"
           << "  \"version\": 1,\n"
           << "  \"mask_map\": {\n"
           << "    \"" << canonA << "\": \"camA/000.png\",\n"
           << "    \"" << canonB << "\": \"camB/000.png\"\n"
           << "  }\n"
           << "}\n";
    }
    {
        std::ofstream tf(ds / "transforms.json");
        tf << "{\n"
           << "  \"w\": " << W << ", \"h\": " << H << ", \"fl_x\": 30.0, \"fl_y\": 30.0,\n"
           << "  \"frames\": [\n"
           << "    {\"file_path\": \"camA/000.png\", \"mask_path\": \"old_masks/000.png\", \"transform_matrix\": [[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]},\n"
           << "    {\"file_path\": \"camB/000.png\", \"transform_matrix\": [[1,0,0,0.2],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}\n"
           << "  ]\n"
           << "}\n";
    }

    SceneLoadOptions lo{};
    lo.resolution = 1;
    lo.eval_split = false;
    lo.masks_dir = mask_dir.string();
    auto sc = load_scene(ctx, ds.string(), lo);
    if (sc.masked_view_count != 2u || sc.train_views.size() != 2u) {
        std::fprintf(stderr, "FAIL: BiRefNet manifest masked count wrong (%zu / %zu)\n",
                     sc.masked_view_count, sc.train_views.size());
        fs::remove_all(base);
        return false;
    }

    bool sawA = false, sawB = false;
    for (const auto& v : sc.train_views) {
        if (!v.has_mask || v.valid_pixels != (size_t(W) * H) / 2u) {
            std::fprintf(stderr, "FAIL: BiRefNet view %s bad valid_pixels=%u\n",
                         v.image_path.c_str(), v.valid_pixels);
            fs::remove_all(base);
            return false;
        }
        const uint8_t* mp = v.mask_chw.data_as<uint8_t>();
        if (v.image_path.find("camA") != std::string::npos) {
            // Left pixel (0, 20) valid; right pixel (31, 0) masked
            if (mp[20u * W + 0u] != 255u || mp[0u * W + 31u] != 0u) {
                std::fprintf(stderr, "FAIL: camA mask pattern mismatch (collision or override failure)\n");
                fs::remove_all(base);
                return false;
            }
            sawA = true;
        } else if (v.image_path.find("camB") != std::string::npos) {
            // Top-right pixel (31, 0) valid; bottom-left pixel (0, 20) masked
            if (mp[0u * W + 31u] != 255u || mp[20u * W + 0u] != 0u) {
                std::fprintf(stderr, "FAIL: camB mask pattern mismatch (collision failure)\n");
                fs::remove_all(base);
                return false;
            }
            sawB = true;
        }
    }
    if (!sawA || !sawB) {
        std::fprintf(stderr, "FAIL: missing camA or camB view\n");
        fs::remove_all(base);
        return false;
    }

    // Run live masked training steps to confirm zero-leakage GPU ingestion.
    TrainConfig tc{};
    tc.iterations = 4;
    MetalRasterizer rast(ctx);
    LiveTrainSession live(ctx, rast, std::move(sc), tc, false, true, false, false, 0);
    live.step(4);
    const float loss = live.last_loss();
    if (!std::isfinite(loss)) {
        std::fprintf(stderr, "FAIL: non-finite loss under BiRefNet masked training\n");
        fs::remove_all(base);
        return false;
    }
    std::printf("[Wave12] BiRefNet manifest masks: 2 colliding stems resolved, override OK, 4 masked steps OK (loss=%.4f)\n", loss);
    fs::remove_all(base);
    return true;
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
    if (!test_extended_distortion_models(ctx)) {
        std::fprintf(stderr, "FAIL: Extended lens distortion undistortion check failed\n");
        return 1;
    }
    if (!test_raw_polycam_and_record3d_loaders(ctx)) {
        std::fprintf(stderr, "FAIL: Raw Polycam / Record3D native loader check failed\n");
        return 1;
    }
    if (!test_birefnet_manifest_mask_loading(ctx)) {
        std::fprintf(stderr, "FAIL: BiRefNet manifest mask loading check failed\n");
        return 1;
    }

    std::printf("ALL WAVE 12 TESTS PASSED\n");
    return 0;
}
