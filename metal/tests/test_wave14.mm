#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/common/exporters.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/live_train_session.h"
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

void write_offcenter_colmap_fixture(const fs::path& root, uint32_t W, uint32_t H, double cx, double cy, int n_views) {
    fs::create_directories(root / "sparse" / "0");
    fs::create_directories(root / "images");
    {
        std::ofstream f(root / "sparse" / "0" / "cameras.txt");
        f << "1 PINHOLE " << W << " " << H << " " << (double(W) * 0.9) << " " << (double(H) * 0.9)
          << " " << cx << " " << cy << "\n";
    }
    {
        std::ofstream f(root / "sparse" / "0" / "images.txt");
        for (int i = 0; i < n_views; ++i) {
            const double ang = 2.0 * M_PI * double(i) / double(n_views);
            const double radius = 2.4;
            const double cam_x = radius * std::sin(ang);
            const double cam_z = -radius * std::cos(ang);
            const double ha = -ang * 0.5;
            const double qw = std::cos(ha), qy = std::sin(ha);
            const double c = std::cos(-ang), s = std::sin(-ang);
            const double tx = -(c * cam_x + s * cam_z);
            const double tz = -(-s * cam_x + c * cam_z);
            char name[32];
            std::snprintf(name, sizeof(name), "view_%03d.png", i);
            f << (i + 1) << " " << qw << " 0 " << qy << " 0 " << tx << " 0 " << tz << " 1 " << name << "\n\n";

            std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const float dx = (float(x) - float(cx)) / float(W);
                    const float dy = (float(y) - float(cy)) / float(H);
                    const bool inside = (dx * dx + dy * dy < 0.05f);
                    const size_t p = (size_t(y) * W + x) * 4u;
                    rgba[p + 0] = inside ? uint8_t(235) : uint8_t(18 + (i * 9) % 30);
                    rgba[p + 1] = inside ? uint8_t(80) : uint8_t(22);
                    rgba[p + 2] = inside ? uint8_t(45) : uint8_t(34);
                    rgba[p + 3] = 255u;
                }
            }
            write_png_rgb(root / "images" / name, W, H, rgba);
        }
    }
    {
        std::ofstream f(root / "sparse" / "0" / "points3D.txt");
        std::mt19937 rng(19);
        std::uniform_real_distribution<float> u(-0.35f, 0.35f);
        for (int i = 0; i < 48; ++i) {
            f << (i + 1) << " " << u(rng) << " " << u(rng) << " " << u(rng) << " 235 80 45 0.4\n";
        }
    }
}

void test_native_principal_point(MetalContext& ctx) {
    std::printf("[1/4] Testing native off-center principal point (cx, cy) loader + projection...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave14_pp_test";
    fs::remove_all(tmp);
    const uint32_t W = 64, H = 48;
    const double target_cx = 44.5, target_cy = 15.5;
    write_offcenter_colmap_fixture(tmp, W, H, target_cx, target_cy, 4);

    // Default behavior must still recenter/remap pinhole cameras for backward compatibility.
    SceneLoadOptions lo_def{};
    lo_def.resolution = 1;
    auto sc_def = load_scene(ctx, tmp.string(), lo_def);
    check(sc_def.undistorted_view_count == 4, "Default loader should remap off-center pinhole");
    check(std::fabs(sc_def.train_views[0].camera.cx_offset_frac) < 1e-6f, "Default cx_offset_frac must be 0");

    // Native PP skips image remapping and sets exact principal-point offsets.
    SceneLoadOptions lo_nat{};
    lo_nat.resolution = 1;
    lo_nat.native_principal_point = true;
    auto sc_nat = load_scene(ctx, tmp.string(), lo_nat);
    check(sc_nat.undistorted_view_count == 0, "native_principal_point must skip image remap");
    const auto& cam = sc_nat.train_views[0].camera;
    const float got_cx = camera_cx_px(cam, W);
    const float got_cy = camera_cy_px(cam, H);
    check(std::fabs(got_cx - float(target_cx)) < 0.01f && std::fabs(got_cy - float(target_cy)) < 0.01f,
          "camera_cx_px/cy_px mismatch: got (" + std::to_string(got_cx) + ", " + std::to_string(got_cy) + ")");

    // Render a single bright Gaussian at the world origin (0,0,0) and verify peak lands at (target_cx, target_cy).
    MetalRasterizer rast(ctx);
    float mean[3] = {0.0f, 0.0f, 0.0f};
    float scale[3] = {-3.5f, -3.5f, -3.5f};
    float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float op = 4.0f;
    float dc[3] = {1.7f, 1.7f, 1.7f};
    GaussianScene gs{};
    gs.count = 1; gs.sh_degree = 0; gs.compact_box_mult = 1.0f;
    gs.means3D = mean; gs.scales_raw = scale; gs.rotations = rot; gs.opacities = &op; gs.sh_dc = dc;
    rast.upload_gaussians(gs);

    MetalBuffer out_img = ctx.make_buffer(size_t(W) * H * 3u * sizeof(float));
    rast.forward_training(cam, W, H, {0.0f, 0.0f, 0.0f}, 1.0f, out_img);
    const float* px = out_img.data_as<float>();
    double sum_w = 0.0, sx = 0.0, sy = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const float v = px[size_t(y) * W + x];
            if (v > 0.05f) {
                sum_w += double(v);
                sx += double(v) * double(x);
                sy += double(v) * double(y);
            }
        }
    }
    check(sum_w > 1.0, "Single Gaussian should be visible");
    const double peak_x = sx / sum_w;
    const double peak_y = sy / sum_w;
    check(std::fabs(peak_x - target_cx) < 0.5 && std::fabs(peak_y - target_cy) < 0.5,
          "Projected centroid (" + std::to_string(peak_x) + ", " + std::to_string(peak_y) +
          ") != expected (" + std::to_string(target_cx) + ", " + std::to_string(target_cy) + ")");
    std::printf("  OK  centroid=(%.2f, %.2f) vs expected (%.2f, %.2f)\n", peak_x, peak_y, target_cx, target_cy);
    fs::remove_all(tmp);
}

void test_optimizer_checkpoint_roundtrip(MetalContext& ctx) {
    std::printf("[2/4] Testing optimizer state save/load round-trip (FP16 + bilagrid)...\n");
    const fs::path tmp_opt = fs::temp_directory_path() / "igs_wave14_opt.bin";
    fs::remove(tmp_opt);

    const uint32_t P = 32;
    std::vector<float> xyz(P * 3u, 0.0f), sc(P * 3u, -2.0f), rot(P * 4u, 0.0f),
                       op(P, 0.5f), dc(P * 3u, 0.2f), rest(P * 45u, 0.01f);
    for (uint32_t i = 0; i < P; ++i) rot[4u * i] = 1.0f;
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 2; gs.compact_box_mult = 0.65f;
    gs.means3D = xyz.data(); gs.scales_raw = sc.data(); gs.rotations = rot.data();
    gs.opacities = op.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();

    MetalRasterizer rast(ctx);
    rast.upload_gaussians(gs);
    MetalTrainer tr1(ctx, rast);
    tr1.set_fp16_sh_moments(true);
    tr1.init_bilagrid(2u);
    auto* m_xyz = tr1.m_means3D_buf().data_as<float>();
    auto* v_op = tr1.v_opacities_buf().data_as<float>();
    auto* m_sh = tr1.m_sh_rest_buf().data_as<uint16_t>();
    for (uint32_t i = 0; i < P * 3u; ++i) m_xyz[i] = float(i) * 0.0025f - 0.1f;
    for (uint32_t i = 0; i < P; ++i) v_op[i] = 0.01f * float(i + 1u);
    for (uint32_t i = 0; i < P * 45u; ++i) m_sh[i] = static_cast<uint16_t>((i * 37u) & 0x3FFF);
    tr1.bilagrid_buf().data_as<float>()[7] = 1.42f;
    tr1.save_optimizer_state(tmp_opt.string());

    MetalTrainer tr2(ctx, rast);
    tr2.set_fp16_sh_moments(false);
    tr2.init_bilagrid(2u);
    float out_cbm = 0.0f;
    uint32_t out_sh = 0u;
    const bool ok = tr2.load_optimizer_state(tmp_opt.string(), &out_cbm, &out_sh);
    check(ok, "load_optimizer_state returned false");
    check(tr2.fp16_sh_moments(), "fp16_sh_moments flag not restored");
    check(std::fabs(out_cbm - 0.65f) < 1e-6f, "compact_box_mult not restored");
    check(out_sh == 2u, "sh_degree not restored");
    for (uint32_t i = 0; i < P * 3u; ++i) {
        check(tr2.m_means3D_buf().data_as<float>()[i] == m_xyz[i], "m_means3D mismatch");
    }
    for (uint32_t i = 0; i < P; ++i) {
        check(tr2.v_opacities_buf().data_as<float>()[i] == v_op[i], "v_opacities mismatch");
    }
    for (uint32_t i = 0; i < P * 45u; ++i) {
        check(tr2.m_sh_rest_buf().data_as<uint16_t>()[i] == m_sh[i], "m_sh_rest mismatch");
    }
    check(std::fabs(tr2.bilagrid_buf().data_as<float>()[7] - 1.42f) < 1e-6f, "bilagrid state not restored");
    std::printf("  OK  FP16 optimizer + bilagrid tail round-tripped cleanly\n");
    fs::remove(tmp_opt);
}

void test_live_session_resume_and_eval(MetalContext& ctx) {
    std::printf("[3/4] Testing LiveTrainSession --save_resume + --resume + eval_every curve...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave14_resume_test";
    const fs::path out_dir = tmp / "model";
    fs::remove_all(tmp);
    write_offcenter_colmap_fixture(tmp / "ds", 48, 36, 24.0, 18.0, 8);

    SceneLoadOptions lo{};
    lo.resolution = 1;
    lo.eval_split = true;

    TrainConfig cfg{};
    cfg.iterations = 40;
    cfg.quality_preset = QualityPreset::Fast;
    cfg.use_mip_splatting = true;
    cfg.opt_poses = true;
    cfg.pose_from_iter = 0;
    cfg.pose_lr_init = 1.0e-3f;
    cfg.pose_lr_final = 1.0e-3f;
    apply_training_schedule(cfg);

    std::vector<float> saved_scales, saved_ops;
    std::vector<std::array<float, 16>> saved_viewmats;
    float saved_filter3d_0 = 0.0f;
    {
        auto sc = load_scene(ctx, (tmp / "ds").string(), lo);
        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(sc), cfg, true, true, true, false, 0, "", true, 20);
        sess.step(40);
        check(sess.iteration() == 40u, "First phase should reach iter 40");
        check(sess.eval_history().size() == 2u, "Expected 2 periodic eval samples (20, 40)");
        const uint32_t P = rast.gaussian_count();
        saved_scales.assign(rast.scales_raw_buf().data_as<float>(), rast.scales_raw_buf().data_as<float>() + size_t(P) * 3u);
        saved_ops.assign(rast.opacities_buf().data_as<float>(), rast.opacities_buf().data_as<float>() + P);
        saved_filter3d_0 = rast.filter_3d_var_buf().data_as<float>()[0];
        for (const auto& v : sess.scene().train_views) {
            std::array<float, 16> vm{};
            std::memcpy(vm.data(), v.camera.viewmatrix, sizeof(vm));
            saved_viewmats.push_back(vm);
        }
        sess.save_checkpoint(out_dir.string());
    }

    std::string r_ply, r_opt;
    uint32_t r_iter = 0;
    check(resolve_resume_checkpoint(out_dir.string(), r_ply, r_opt, r_iter), "resolve_resume_checkpoint failed");
    check(r_iter == 40u && !r_opt.empty(), "Expected iter 40 and optimizer.bin");

    // Resume to 70 iterations with eval_every=15 (should fire at 45, 60, 70).
    TrainConfig cfg2 = cfg;
    cfg2.iterations = 70;
    {
        auto sc = load_scene(ctx, (tmp / "ds").string(), lo);
        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(sc), cfg2, true, true, true, false, 0, out_dir.string(), false, 15);
        check(sess.resumed() && sess.start_iteration() == 40u && sess.iteration() == 40u,
              "Resumed session metadata mismatch");
        // Verify unbaked raw scales/opacities restored bit-exact (zero double-bake from Mip-Splatting).
        const float* rs = rast.scales_raw_buf().data_as<float>();
        const float* ro = rast.opacities_buf().data_as<float>();
        float max_sc_err = 0.0f, max_op_err = 0.0f;
        for (size_t i = 0; i < saved_scales.size(); ++i) max_sc_err = std::max(max_sc_err, std::fabs(rs[i] - saved_scales[i]));
        for (size_t i = 0; i < saved_ops.size(); ++i) max_op_err = std::max(max_op_err, std::fabs(ro[i] - saved_ops[i]));
        check(max_sc_err == 0.0f && max_op_err == 0.0f,
              "Mip-Splatting resume params drifted (double-bake?): sc=" + std::to_string(max_sc_err) +
              " op=" + std::to_string(max_op_err));
        const float resumed_f3d = rast.filter_3d_var_buf().data_as<float>()[0];
        check(std::isfinite(resumed_f3d) && resumed_f3d > 0.0f,
              "filter_3d_var invalid after resume");
        // Verify refined camera poses (opt_poses) restored bit-exact before stepping.
        check(sess.scene().train_views.size() == saved_viewmats.size(), "Train view count mismatch on resume");
        float max_pose_err = 0.0f;
        for (size_t vi = 0; vi < saved_viewmats.size(); ++vi) {
            for (int k = 0; k < 16; ++k) {
                max_pose_err = std::max(max_pose_err, std::fabs(sess.scene().train_views[vi].camera.viewmatrix[k] - saved_viewmats[vi][k]));
            }
        }
        check(max_pose_err == 0.0f, "Refined opt_poses viewmatrix not restored on resume: err=" + std::to_string(max_pose_err));
        // Confirm recomputing 3D filter on resumed raw state + refined poses is idempotent (no double-bake drift).
        std::vector<CameraParams> rcams;
        std::vector<uint32_t> rws, rhs;
        for (const auto& v : sess.scene().train_views) {
            rcams.push_back(v.camera); rws.push_back(v.width); rhs.push_back(v.height);
        }
        rast.compute_3d_filter(rcams, rws, rhs, cfg2.mip_3d_filter_size);
        const float recomputed_f3d = rast.filter_3d_var_buf().data_as<float>()[0];
        check(std::fabs(recomputed_f3d - resumed_f3d) < 1e-6f,
              "filter_3d_var not idempotent after resume: " + std::to_string(resumed_f3d) +
              " vs " + std::to_string(recomputed_f3d));
        // Silence unused saved_filter3d_0 while reporting drift from refined poses.
        (void)saved_filter3d_0;
        sess.step(30);
        check(sess.iteration() == 70u && sess.is_finished(), "Resumed session should finish at iter 70");
        check(sess.eval_history().size() == 3u, "Expected 3 eval samples after resume (45, 60, 70)");
        for (const auto& es : sess.eval_history()) {
            check(std::isfinite(es.test_psnr) && std::isfinite(es.test_ssim), "Non-finite eval metric");
        }
        std::printf("  OK  resumed %u -> %u iters (raw Mip+opt_poses bit-exact), final test_PSNR=%.2f dB, test_SSIM=%.4f\n",
                    sess.start_iteration(), sess.iteration(),
                    sess.eval_history().back().test_psnr, sess.eval_history().back().test_ssim);
    }
    fs::remove_all(tmp);
}

void test_fp16_ssim_dm_accuracy(MetalContext& ctx) {
    std::printf("[4/4] Testing FP16 ssim_dm_ scratch buffer precision & stability...\n");
    const uint32_t W = 64, H = 48;
    const size_t N = size_t(W) * H * 3u;
    std::vector<float> pred(N), targ(N);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) {
        // Alternate sharp black/white edges to stress high local variance & gradients.
        pred[i] = ((i % 5u) == 0u) ? 1.0f : u(rng) * 0.8f;
        targ[i] = ((i % 3u) == 0u) ? 0.0f : 0.95f;
    }
    MetalRasterizer rast(ctx);
    MetalTrainer tr(ctx, rast);
    MetalBuffer pb = ctx.make_buffer(N * sizeof(float));
    MetalBuffer tb = ctx.make_buffer(N * sizeof(float));
    MetalBuffer gb = ctx.make_buffer(N * sizeof(float));
    pb.upload(ctx.mtl_device(), pred.data(), N * sizeof(float));
    tb.upload(ctx.mtl_device(), targ.data(), N * sizeof(float));

    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f, true};
    const float loss = tr.compute_loss(pb, tb, W, H, lc, gb);
    check(std::isfinite(loss) && loss > 0.0f, "FP16 ssim_dm_ loss non-finite");
    const float* g = gb.data_as<float>();
    float max_abs = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        check(std::isfinite(g[i]), "FP16 ssim_dm_ produced non-finite gradient");
        max_abs = std::max(max_abs, std::fabs(g[i]));
    }
    check(max_abs > 0.0f && max_abs < 10.0f, "Unexpected gradient scale: " + std::to_string(max_abs));
    std::printf("  OK  loss=%.5f  max|grad|=%.5f (finite & clean)\n", loss, max_abs);
}

void test_quantized_and_low_degree_ply_load() {
    std::printf("[5/7] Testing quantized SH PLY & SH1 channel-stride PLY loading (H4)...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave14_ply_h4";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. Quantized char f_rest_0..44 + f_rest_exponent (code=64, exp=-8 => 0.25).
    const fs::path qply = tmp / "quantized.ply";
    {
        std::ofstream f(qply, std::ios::binary);
        f << "ply\nformat binary_little_endian 1.0\n"
          << "element vertex 32\n"
          << "property float x\nproperty float y\nproperty float z\n"
          << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
        for (int i = 0; i < 45; ++i) f << "property char f_rest_" << i << "\n";
        f << "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
          << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
          << "element f_rest_exponent 1\n";
        for (int i = 0; i < 45; ++i) f << "property char f_rest_" << i << "\n";
        f << "end_header\n";
        for (int v = 0; v < 32; ++v) {
            float xyz[3] = {0, 0, 0}, dc[3] = {0, 0, 0};
            int8_t rest[45] = {};
            rest[0] = 64;   // R coeff 0
            rest[15] = -32; // G coeff 0
            float op = 0.0f, sc[3] = {-1, -1, -1}, rot[4] = {1, 0, 0, 0};
            f.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            f.write(reinterpret_cast<const char*>(dc), sizeof(dc));
            f.write(reinterpret_cast<const char*>(rest), sizeof(rest));
            f.write(reinterpret_cast<const char*>(&op), sizeof(op));
            f.write(reinterpret_cast<const char*>(sc), sizeof(sc));
            f.write(reinterpret_cast<const char*>(rot), sizeof(rot));
        }
        int8_t exps[45] = {};
        exps[0] = -8;  // 64 * 2^-8 = 0.25
        exps[15] = -7; // -32 * 2^-7 = -0.25
        f.write(reinterpret_cast<const char*>(exps), sizeof(exps));
    }
    OwnedGaussianData qdata;
    load_ply_gaussians(qply.string(), qdata);
    check(qdata.count == 32u && qdata.sh_degree == 3u, "Quantized PLY count/degree mismatch");
    check(std::fabs(qdata.sh_rest_f[0] - 0.25f) < 1e-6f, "Quantized R0 decode mismatch");
    check(std::fabs(qdata.sh_rest_f[15] - (-0.25f)) < 1e-6f, "Quantized G0 decode mismatch");

    // 2. Lower-degree SH1 float PLY (f_rest_0..8 => [3, 3] padded into [3, 15]).
    const fs::path sh1ply = tmp / "sh1.ply";
    {
        std::ofstream f(sh1ply, std::ios::binary);
        f << "ply\nformat binary_little_endian 1.0\n"
          << "element vertex 1\n"
          << "property float x\nproperty float y\nproperty float z\n"
          << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
        for (int i = 0; i < 9; ++i) f << "property float f_rest_" << i << "\n";
        f << "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
          << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
          << "end_header\n";
        float xyz[3] = {0, 0, 0}, dc[3] = {0, 0, 0};
        float rest[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        float op = 0.0f, sc[3] = {-1, -1, -1}, rot[4] = {1, 0, 0, 0};
        f.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
        f.write(reinterpret_cast<const char*>(dc), sizeof(dc));
        f.write(reinterpret_cast<const char*>(rest), sizeof(rest));
        f.write(reinterpret_cast<const char*>(&op), sizeof(op));
        f.write(reinterpret_cast<const char*>(sc), sizeof(sc));
        f.write(reinterpret_cast<const char*>(rot), sizeof(rot));
    }
    OwnedGaussianData s1data;
    load_ply_gaussians(sh1ply.string(), s1data);
    check(s1data.count == 1u && s1data.sh_degree == 1u, "SH1 PLY count/degree mismatch");
    check(s1data.sh_rest_f[0] == 1.0f && s1data.sh_rest_f[1] == 2.0f && s1data.sh_rest_f[2] == 3.0f && s1data.sh_rest_f[3] == 0.0f,
          "SH1 R channel stride/padding mismatch");
    check(s1data.sh_rest_f[15] == 4.0f && s1data.sh_rest_f[16] == 5.0f && s1data.sh_rest_f[17] == 6.0f,
          "SH1 G channel stride mismatch");
    check(s1data.sh_rest_f[30] == 7.0f && s1data.sh_rest_f[31] == 8.0f && s1data.sh_rest_f[32] == 9.0f,
          "SH1 B channel stride mismatch");
    std::printf("  OK  quantized SH exponent & SH1 channel-major padding verified\n");
    fs::remove_all(tmp);
}

void test_truncated_optimizer_rejected(MetalContext& ctx) {
    std::printf("[6/7] Testing truncated optimizer checkpoint rejection without mutation (H6)...\n");
    const fs::path tmp_opt = fs::temp_directory_path() / "igs_wave14_trunc_opt.bin";
    fs::remove(tmp_opt);

    const uint32_t P = 8;
    std::vector<float> xyz(P * 3u, 0.0f), sc(P * 3u, -1.5f), rot(P * 4u, 0.0f),
                       op(P, 0.5f), dc(P * 3u, 0.2f), rest(P * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) rot[4u * i] = 1.0f;
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0; gs.compact_box_mult = 0.5f;
    gs.means3D = xyz.data(); gs.scales_raw = sc.data(); gs.rotations = rot.data();
    gs.opacities = op.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();

    MetalRasterizer rast(ctx);
    rast.upload_gaussians(gs);
    MetalTrainer tr(ctx, rast);
    tr.save_optimizer_state(tmp_opt.string());
    const uint64_t full_sz = fs::file_size(tmp_opt);

    // Test truncation by 1 byte and at multiple tail offsets.
    for (uint64_t cut : {1ull, 4ull, 8ull, 16ull, 40ull}) {
        if (cut >= full_sz) continue;
        const fs::path bad = fs::temp_directory_path() / "igs_wave14_trunc_opt_bad.bin";
        fs::copy_file(tmp_opt, bad, fs::copy_options::overwrite_existing);
        fs::resize_file(bad, full_sz - cut);
        rast.scales_raw_buf().data_as<float>()[0] = 123.0f;
        tr.m_means3D_buf().data_as<float>()[0] = 77.0f;
        const bool ok = tr.load_optimizer_state(bad.string());
        check(!ok, "Truncated optimizer (-" + std::to_string(cut) + " bytes) must return false");
        check(rast.scales_raw_buf().data_as<float>()[0] == 123.0f, "Truncated load mutated scales_raw_buf");
        check(tr.m_means3D_buf().data_as<float>()[0] == 77.0f, "Truncated load mutated m_means3D_buf");
        fs::remove(bad);
    }
    std::printf("  OK  truncated checkpoints rejected with zero live-state mutation\n");
    fs::remove(tmp_opt);
}

void test_resume_rejects_earlier_target_and_wrong_scene(MetalContext& ctx) {
    std::printf("[7/7] Testing resume rejects earlier target & mismatched dataset (H7)...\n");
    const fs::path tmp = fs::temp_directory_path() / "igs_wave14_h7_test";
    fs::remove_all(tmp);
    write_offcenter_colmap_fixture(tmp / "ds_a", 48, 36, 24.0, 18.0, 4);
    write_offcenter_colmap_fixture(tmp / "ds_b", 64, 48, 32.0, 24.0, 6);
    const fs::path out_dir = tmp / "model";

    SceneLoadOptions lo{};
    lo.resolution = 1;
    TrainConfig cfg{};
    cfg.iterations = 20;
    cfg.quality_preset = QualityPreset::Fast;
    apply_training_schedule(cfg);

    {
        auto sc = load_scene(ctx, (tmp / "ds_a").string(), lo);
        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(sc), cfg, true, true, false, false, 0, "", true, 0);
        sess.step(20);
        sess.save_checkpoint(out_dir.string());
    }

    // Earlier target must throw.
    bool threw_target = false;
    try {
        TrainConfig cfg_early = cfg;
        cfg_early.iterations = 10;
        auto sc = load_scene(ctx, (tmp / "ds_a").string(), lo);
        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(sc), cfg_early, true, true, false, false, 0, out_dir.string(), false, 0);
    } catch (const std::exception&) {
        threw_target = true;
    }
    check(threw_target, "Expected exception when resuming iter 20 with target 10");

    // Mismatched dataset must throw.
    bool threw_scene = false;
    try {
        TrainConfig cfg_next = cfg;
        cfg_next.iterations = 30;
        auto sc = load_scene(ctx, (tmp / "ds_b").string(), lo);
        MetalRasterizer rast(ctx);
        LiveTrainSession sess(ctx, rast, std::move(sc), cfg_next, true, true, false, false, 0, out_dir.string(), false, 0);
    } catch (const std::exception&) {
        threw_scene = true;
    }
    check(threw_scene, "Expected exception when resuming checkpoint on mismatched dataset");

    std::printf("  OK  earlier-target and mismatched-dataset resumes rejected\n");
    fs::remove_all(tmp);
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("=== Wave 14 Tests (%s) ===\n", ctx.device_name().c_str());
        test_native_principal_point(ctx);
        test_optimizer_checkpoint_roundtrip(ctx);
        test_live_session_resume_and_eval(ctx);
        test_fp16_ssim_dm_accuracy(ctx);
        test_quantized_and_low_degree_ply_load();
        test_truncated_optimizer_rejected(ctx);
        test_resume_rejects_earlier_target_and_wrong_scene(ctx);
        std::printf("ALL WAVE 14 TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave 14 test error: %s\n", e.what());
        return 1;
    }
}
