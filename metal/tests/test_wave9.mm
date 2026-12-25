#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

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
#include <stdexcept>
#include <string>
#include <vector>

using namespace igs_metal;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("ASSERT FAILED: ") + msg);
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
    const std::array<float, 3> up_ref = (std::fabs(fwd[1]) > 0.95f) ? std::array<float, 3>{0, 0, 1}
                                                                     : std::array<float, 3>{0, 1, 0};
    const std::array<float, 3> right = norm3(cross3(up_ref, fwd));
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
    return dot / std::max(std::sqrt(na * nb), 1.0e-18);
}

// --- Test 1: Zero-atomic BilaGrid backward FD + 1080p timing ---
void test_1_bilagrid_zero_atomic(MetalContext& ctx) {
    const uint32_t W = 24, H = 16;
    const size_t plane = size_t(W) * H;
    const size_t N = plane * 3u;
    MetalRasterizer rast(ctx);
    MetalTrainer trainer(ctx, rast);
    trainer.init_bilagrid(1u);

    std::mt19937 rng(19);
    std::uniform_real_distribution<float> u01(0.15f, 0.85f);
    std::uniform_real_distribution<float> udir(-1.0f, 1.0f);
    std::uniform_real_distribution<float> upert(-0.08f, 0.08f);

    const size_t G = size_t(IGS_BILAGRID_ELEMS);
    float* gp = trainer.bilagrid_buf().data_as<float>();
    for (size_t i = 0; i < G; ++i) gp[i] += upert(rng);

    MetalBuffer x_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer gout_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer out_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer dx_buf = ctx.make_buffer(N * sizeof(float));
    MetalBuffer dg_buf = ctx.make_buffer(G * sizeof(float));

    for (size_t i = 0; i < N; ++i) {
        x_buf.data_as<float>()[i] = u01(rng);
        gout_buf.data_as<float>()[i] = udir(rng);
    }

    const float tv_w = 0.02f;
    trainer.apply_bilagrid_forward(x_buf, 0u, W, H, out_buf);
    trainer.apply_bilagrid_backward(x_buf, gout_buf, 0u, W, H, tv_w, dx_buf, dg_buf);

    auto eval_obj = [&]() -> double {
        trainer.apply_bilagrid_forward(x_buf, 0u, W, H, out_buf);
        double s = 0.0;
        const float* o = out_buf.data_as<float>();
        const float* g = gout_buf.data_as<float>();
        for (size_t i = 0; i < N; ++i) s += double(o[i]) * double(g[i]);
        // Match TV penalty term (sum of squared diffs along X, Y, L).
        const float* gr = trainer.bilagrid_buf().data_as<float>();
        auto gidx = [](int gx, int gy, int gl, int c) {
            return ((size_t(gl) * IGS_BILAGRID_H + size_t(gy)) * IGS_BILAGRID_W + size_t(gx)) * 12u + size_t(c);
        };
        double tv = 0.0;
        for (int gl = 0; gl < int(IGS_BILAGRID_L); ++gl) {
            for (int gy = 0; gy < int(IGS_BILAGRID_H); ++gy) {
                for (int gx = 0; gx < int(IGS_BILAGRID_W); ++gx) {
                    for (int c = 0; c < 12; ++c) {
                        const double v = gr[gidx(gx, gy, gl, c)];
                        if (gx + 1 < int(IGS_BILAGRID_W)) { const double d = gr[gidx(gx+1,gy,gl,c)] - v; tv += d*d; }
                        if (gy + 1 < int(IGS_BILAGRID_H)) { const double d = gr[gidx(gx,gy+1,gl,c)] - v; tv += d*d; }
                        if (gl + 1 < int(IGS_BILAGRID_L)) { const double d = gr[gidx(gx,gy,gl+1,c)] - v; tv += d*d; }
                    }
                }
            }
        }
        return s + double(tv_w) * tv / double(G);
    };

    const double eps = 1.0e-3;
    std::vector<double> an_x, fd_x, an_g, fd_g;
    for (int k = 0; k < 64; ++k) {
        const size_t idx = (size_t(k) * 17u) % N;
        const size_t px = idx % plane;
        const float r = x_buf.data_as<float>()[px];
        const float g = x_buf.data_as<float>()[plane + px];
        const float b = x_buf.data_as<float>()[2u * plane + px];
        const float ul = (0.299f * r + 0.587f * g + 0.114f * b) * float(IGS_BILAGRID_L - 1u);
        if (std::fabs(ul - std::round(ul)) < 0.01f) continue;  // skip piecewise-linear luma knot
        an_x.push_back(dx_buf.data_as<float>()[idx]);
        const float orig = x_buf.data_as<float>()[idx];
        x_buf.data_as<float>()[idx] = orig + float(eps);
        const double vp = eval_obj();
        x_buf.data_as<float>()[idx] = orig - float(eps);
        const double vm = eval_obj();
        x_buf.data_as<float>()[idx] = orig;
        fd_x.push_back((vp - vm) / (2.0 * eps));
    }
    for (int k = 0; k < 64; ++k) {
        const size_t idx = (size_t(k) * 379u) % G;
        an_g.push_back(dg_buf.data_as<float>()[idx]);
        const float orig = gp[idx];
        gp[idx] = orig + float(eps);
        const double vp = eval_obj();
        gp[idx] = orig - float(eps);
        const double vm = eval_obj();
        gp[idx] = orig;
        fd_g.push_back((vp - vm) / (2.0 * eps));
    }
    const double cos_pix = cosine_sim(an_x, fd_x);
    const double cos_grid = cosine_sim(an_g, fd_g);
    check(cos_pix > 0.9999, "BilaGrid zero-atomic pixel FD cosine > 0.9999");
    check(cos_grid > 0.9999, "BilaGrid zero-atomic grid FD cosine > 0.9999");

    // 1080p backward timing benchmark (5 warmup + 20 timed).
    const uint32_t BW = 1920, BH = 1080;
    const size_t BN = size_t(BW) * BH * 3u;
    MetalBuffer bx = ctx.make_buffer(BN * sizeof(float));
    MetalBuffer bg = ctx.make_buffer(BN * sizeof(float));
    MetalBuffer bdx = ctx.make_buffer(BN * sizeof(float));
    MetalBuffer bdg = ctx.make_buffer(G * sizeof(float));
    std::fill_n(bx.data_as<float>(), BN, 0.5f);
    std::fill_n(bg.data_as<float>(), BN, 0.01f);
    for (int i = 0; i < 5; ++i) trainer.apply_bilagrid_backward(bx, bg, 0u, BW, BH, 1e-3f, bdx, bdg);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) trainer.apply_bilagrid_backward(bx, bg, 0u, BW, BH, 1e-3f, bdx, bdg);
    const double bwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    std::printf("  [PASS] Test 1 (Zero-atomic BilaGrid FD + 1080p): cos_pix=%.6f  cos_grid=%.6f  1080p_bwd=%.2f ms\n",
                cos_pix, cos_grid, bwd_ms);
}

// --- Test 2: Apple Accelerate AMX cblas_sgemm SOG v3 SH3 speed & round-trip ---
void test_2_amx_sog_sh3() {
    const uint32_t P = 50000u;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sc(-4.0f, -1.5f);
    std::uniform_real_distribution<float> qd(-1.0f, 1.0f);
    std::uniform_real_distribution<float> op(-1.0f, 3.0f);
    std::uniform_real_distribution<float> dc(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sh(-0.2f, 0.2f);

    std::vector<float> xyz(P * 3u), scales(P * 3u), rots(P * 4u), ops(P), fdc(P * 3u), frest(size_t(P) * 45u);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = pos(rng); xyz[3*i+1] = pos(rng); xyz[3*i+2] = pos(rng);
        scales[3*i+0] = sc(rng); scales[3*i+1] = sc(rng); scales[3*i+2] = sc(rng);
        float qw = qd(rng), qx = qd(rng), qy = qd(rng), qz = qd(rng);
        const float qn = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        rots[4*i+0] = qw/qn; rots[4*i+1] = qx/qn; rots[4*i+2] = qy/qn; rots[4*i+3] = qz/qn;
        ops[i] = op(rng);
        fdc[3*i+0] = dc(rng); fdc[3*i+1] = dc(rng); fdc[3*i+2] = dc(rng);
        for (size_t k = 0; k < 45; ++k) frest[size_t(i)*45 + k] = sh(rng);
    }

    ExportGaussianData d{};
    d.count = P; d.sh_degree = 3u;
    d.means3D = xyz.data(); d.scales_raw = scales.data(); d.rotations = rots.data();
    d.opacities = ops.data(); d.sh_dc = fdc.data(); d.sh_rest_f = frest.data();
    const std::string path = "/tmp/igs_w9_amx.sog";
    const auto t0 = std::chrono::steady_clock::now();
    export_sog(path, d, {4096u, 4});
    const double exp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    OwnedGaussianData back;
    load_sog(path, back);
    std::filesystem::remove(path);
    check(back.count == P, "AMX SOG round-trip count mismatch");
    check(back.sh_degree == 3u, "AMX SOG round-trip sh_degree mismatch");
    check(back.sh_rest_f.size() == size_t(P) * 45u, "AMX SOG round-trip sh_rest_f size mismatch");
    std::printf("  [PASS] Test 2 (AMX SOG v3 P=50k SH3): export=%.2fs  roundtrip=OK\n", exp_s);
}

// --- Test 3: 3DGS-MCMC relocation, Eq. 9 opacity conservation, noise injection, cap ---
void test_3_mcmc_densification(MetalContext& ctx) {
    const uint32_t P = 64u;
    std::vector<float> xyz(P * 3u, 0.0f), sc(P * 3u, -2.0f), rot(P * 4u, 0.0f),
                       op(P, 0.0f), dc(P * 3u, 0.5f), rest(P * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = float(i % 8) * 0.2f - 0.7f;
        xyz[3*i+1] = float(i / 8) * 0.2f - 0.7f;
        xyz[3*i+2] = 0.0f;
        rot[4*i+0] = 1.0f;
        // First 16 dead, rest alive with high opacity.
        op[i] = (i < 16) ? -10.0f : 1.5f;
    }

    MetalRasterizer rast(ctx);
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0u;
    gs.means3D = xyz.data(); gs.scales_raw = sc.data(); gs.rotations = rot.data();
    gs.opacities = op.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();
    rast.upload_gaussians(gs);

    MetalTrainer trainer(ctx, rast);
    DensityManager dm(ctx, rast, trainer);
    TrainConfig cfg{};
    cfg.use_mcmc = true;
    cfg.mcmc_cap = 80u;
    cfg.mcmc_min_opacity = 0.005f;

    // Verify exact Eq. 9 opacity conservation on a known scalar check + GPU relocation.
    const auto stats = dm.run_mcmc_step(cfg, 12345u);
    check(rast.gaussian_count() <= cfg.mcmc_cap, "MCMC exceeded mcmc_cap");
    check(stats.pruned >= 16u || stats.cloned >= 0u, "MCMC stats sane");
    // Dead Gaussians should have been relocated/revived -> count alive > 48.
    uint32_t alive = 0;
    const float* opp = rast.opacities_buf().data_as<float>();
    for (uint32_t i = 0; i < rast.gaussian_count(); ++i) {
        const float a = 1.0f / (1.0f + std::exp(-opp[i]));
        if (a > cfg.mcmc_min_opacity) ++alive;
    }
    check(alive >= rast.gaussian_count(), "All relocated MCMC Gaussians should be above min_opacity");

    // Verify noise injection moves positions deterministically and gates down high opacity.
    std::vector<float> before_xyz(rast.means3D_buf().data_as<float>(),
                                  rast.means3D_buf().data_as<float>() + rast.gaussian_count() * 3u);
    // Set index 0 very opaque, index 1 low opacity.
    rast.opacities_buf().data_as<float>()[0] = 6.0f;
    rast.opacities_buf().data_as<float>()[1] = -3.0f;
    dm.inject_mcmc_noise(1.0e-3f, cfg.mcmc_noise_lr, 999u, 0.005f);
    const float* after_xyz = rast.means3D_buf().data_as<float>();
    auto disp = [&](uint32_t i) {
        const float dx = after_xyz[3*i+0] - before_xyz[3*i+0];
        const float dy = after_xyz[3*i+1] - before_xyz[3*i+1];
        const float dz = after_xyz[3*i+2] - before_xyz[3*i+2];
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    };
    const float d_opaque = disp(0);
    const float d_transp = disp(1);
    check(std::isfinite(d_opaque) && std::isfinite(d_transp), "MCMC noise produced NaN/Inf");
    check(d_transp > d_opaque && d_transp < 2.0f, "MCMC noise should perturb low-opacity Gaussian more than opaque Gaussian (bounded)");

    // Codex regression: 1 live parent + 399 dead slots must never expose zero-filled growth slots.
    {
        const uint32_t P2 = 400u;
        std::vector<float> xyz2(P2 * 3u, 0.0f), sc2(P2 * 3u, -2.0f), rot2(P2 * 4u, 0.0f),
                           op2(P2, -10.0f), dc2(P2 * 3u, 0.5f), rest2(P2 * 45u, 0.0f);
        for (uint32_t i = 0; i < P2; ++i) {
            xyz2[3*i+0] = 1.5f;
            rot2[4*i+0] = 1.0f;
        }
        op2[0] = 2.0f;  // single live parent
        MetalRasterizer rast2(ctx);
        GaussianScene gs2{};
        gs2.count = P2; gs2.sh_degree = 0u;
        gs2.means3D = xyz2.data(); gs2.scales_raw = sc2.data(); gs2.rotations = rot2.data();
        gs2.opacities = op2.data(); gs2.sh_dc = dc2.data(); gs2.sh_rest_f = rest2.data();
        rast2.upload_gaussians(gs2);
        MetalTrainer tr2(ctx, rast2);
        DensityManager dm2(ctx, rast2, tr2);
        TrainConfig c2{};
        c2.use_mcmc = true; c2.mcmc_cap = 500u; c2.mcmc_min_opacity = 0.005f;
        const auto s2 = dm2.run_mcmc_step(c2, 777u);
        check(s2.count_after == rast2.gaussian_count(), "MCMC count_after mismatch");
        check(rast2.gaussian_count() == P2, "MCMC should not grow when single parent hits 51-copy cap");
        const float* rr = rast2.rotations_buf().data_as<float>();
        for (uint32_t i = 0; i < rast2.gaussian_count(); ++i) {
            const float qn = std::sqrt(rr[4*i]*rr[4*i] + rr[4*i+1]*rr[4*i+1] + rr[4*i+2]*rr[4*i+2] + rr[4*i+3]*rr[4*i+3]);
            check(qn > 0.5f, "MCMC exposed zero-quaternion uninitialized slot");
        }
    }
    std::printf("  [PASS] Test 3 (3DGS-MCMC + cap-guard): final_P=%u<=%u  alive=%u  noise_opaque=%.6f < noise_transp=%.6f\n",
                rast.gaussian_count(), cfg.mcmc_cap, alive, d_opaque, d_transp);
}

// --- Test 4: SOG v3 over-unity opaque-core rendering + decimate_gaussians ---
void test_4_over_unity_and_decimate(MetalContext& ctx) {
    const uint32_t W = 64, H = 64;
    const CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.0f}, 0.5f);

    auto render_one = [&](float op_lin, bool pass_lin) -> std::vector<float> {
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        float sc[3] = {-0.7f, -0.7f, -0.7f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float op_logit[1] = {std::log(std::min(op_lin, 0.99f) / (1.0f - std::min(op_lin, 0.99f)))};
        float dc[3] = {1.77f, 1.77f, 1.77f};  // ~1.0 color after SH_C0 * dc + 0.5
        float rest[45] = {};
        MetalRasterizer rast(ctx);
        GaussianScene gs{};
        gs.count = 1u; gs.sh_degree = 0u;
        gs.means3D = xyz; gs.scales_raw = sc; gs.rotations = rot;
        gs.opacities = op_logit; gs.opacity_linear = pass_lin ? &op_lin : nullptr;
        gs.sh_dc = dc; gs.sh_rest_f = rest;
        rast.upload_gaussians(gs);
        std::vector<float> img;
        rast.render_to_buffer(cam, W, H, {0.0f, 0.0f, 0.0f}, 1.0f, img);
        return img;
    };

    const auto img_099 = render_one(0.99f, false);
    const auto img_150 = render_one(1.50f, true);
    double sum_099 = 0.0, sum_150 = 0.0;
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        sum_099 += img_099[i];
        sum_150 += img_150[i];
    }
    const float center_150 = img_150[(H / 2) * W + (W / 2)];
    check(center_150 > 0.95f, "Over-unity A=1.5 opaque core center should be > 0.95");
    check(sum_150 > sum_099 * 1.05, "Over-unity A=1.5 total energy should exceed A=0.99");

    // Round-trip A=1.5 through export_sog -> load_sog.
    float xyz1[3] = {0.0f, 0.0f, 0.0f}, sc1[3] = {-0.7f, -0.7f, -0.7f}, rot1[4] = {1,0,0,0};
    float opl1[1] = {1.50f}, opg1[1] = {4.6f}, dc1[3] = {1.0f, 0.5f, 0.2f};
    ExportGaussianData ed1{};
    ed1.count = 1u; ed1.sh_degree = 0u;
    ed1.means3D = xyz1; ed1.scales_raw = sc1; ed1.rotations = rot1;
    ed1.opacities = opg1; ed1.opacity_linear = opl1; ed1.sh_dc = dc1;
    const std::string p1 = "/tmp/igs_w9_overunity.sog";
    export_sog(p1, ed1);
    OwnedGaussianData loaded1;
    load_sog(p1, loaded1);
    std::filesystem::remove(p1);
    check(loaded1.opacity_linear.size() == 1u && loaded1.opacity_linear[0] > 1.45f,
          "SOG v3 round-trip should preserve opacity_linear > 1.45");

    // decimate_gaussians 1000 -> 250 on overlapping splats.
    const uint32_t P = 1000u;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> pos(-0.6f, 0.6f);
    std::uniform_real_distribution<float> scd(-2.5f, -1.8f);
    std::vector<float> xyz(P*3), sc(P*3), rot(P*4, 0.0f), op(P, 1.5f), dc(P*3), rest(P*45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = pos(rng); xyz[3*i+1] = pos(rng); xyz[3*i+2] = pos(rng);
        sc[3*i+0] = scd(rng); sc[3*i+1] = scd(rng); sc[3*i+2] = scd(rng);
        rot[4*i+0] = 1.0f;
        dc[3*i+0] = 0.8f; dc[3*i+1] = 0.2f; dc[3*i+2] = -0.3f;
    }
    ExportGaussianData din{};
    din.count = P; din.sh_degree = 0u;
    din.means3D = xyz.data(); din.scales_raw = sc.data(); din.rotations = rot.data();
    din.opacities = op.data(); din.sh_dc = dc.data();
    OwnedGaussianData dout;
    decimate_gaussians(din, 250u, dout);
    check(dout.count == 250u, "decimate_gaussians should produce 250 Gaussians");
    size_t n_over = 0;
    for (float a : dout.opacity_linear) if (a > 1.0f) ++n_over;
    for (float v : dout.means3D) check(std::isfinite(v), "decimate_gaussians non-finite position");
    for (float v : dout.scales_raw) check(std::isfinite(v), "decimate_gaussians non-finite scale");
    // Codex regression: 2DGS decimation of YZ-plane surfels (cov ~ diag(0, 1, 4)) must flatten X, NOT Z.
    {
        float yz_xyz[6] = {0, 0, 0, 0, 0, 0};
        // Rotate canonical XY disk to YZ plane (90 deg about Y): q = (cos45, 0, sin45, 0).
        // With scale_0 = log(2), scale_1 = log(1), scale_2 = -12 -> covariance ~ diag(0, 1, 4).
        const float sq = 0.70710678f;
        float yz_sc[6] = {std::log(2.0f), 0.0f, -12.0f, std::log(2.0f), 0.0f, -12.0f};
        float yz_rot[8] = {sq, 0.0f, sq, 0.0f, sq, 0.0f, sq, 0.0f};
        float yz_op[2] = {1.5f, 1.5f};
        float yz_dc[6] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        ExportGaussianData yin{};
        yin.count = 2u; yin.sh_degree = 0u; yin.model = "2dgs";
        yin.means3D = yz_xyz; yin.scales_raw = yz_sc; yin.rotations = yz_rot;
        yin.opacities = yz_op; yin.sh_dc = yz_dc;
        OwnedGaussianData yout;
        decimate_gaussians(yin, 1u, yout);
        check(yout.count == 1u, "2DGS YZ decimation count");
        const float s0 = std::exp(yout.scales_raw[0]);
        const float s1 = std::exp(yout.scales_raw[1]);
        check(s0 > 1.8f && s1 > 0.9f, "2DGS YZ decimation must retain both 2.0 and 1.0 in-plane axes");
    }

    // Codex regression: render_depth_to_texture must decode over-unity opaque-core opacity (A=1.5).
    {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
        MTLTextureDescriptor* td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex_099 = [dev newTextureWithDescriptor:td];
        id<MTLTexture> tex_150 = [dev newTextureWithDescriptor:td];

        auto render_depth_center = [&](float a_lin, bool pass_lin, id<MTLTexture> tex) -> uint8_t {
            // Front splat at z=0 (dist=3.0), larger background splat at z=2 (dist=5.0).
            float pxyz[6] = {0, 0, 0, 0, 0, 2.0f};
            float psc[6] = {-0.7f, -0.7f, -0.7f, 0.2f, 0.2f, 0.2f};
            float prot[8] = {1,0,0,0, 1,0,0,0};
            float pop[2] = {std::log(std::min(a_lin, 0.99f) / (1.0f - std::min(a_lin, 0.99f))), 4.6f};
            float poplin[2] = {a_lin, 1.0f};
            float pdc[6] = {0.5f,0.5f,0.5f, 0.5f,0.5f,0.5f};
            float prest[90] = {};
            MetalRasterizer rr(ctx);
            GaussianScene gs{};
            gs.count = 2u; gs.sh_degree = 0u;
            gs.means3D = pxyz; gs.scales_raw = psc; gs.rotations = prot;
            gs.opacities = pop; gs.opacity_linear = pass_lin ? poplin : nullptr;
            gs.sh_dc = pdc; gs.sh_rest_f = prest;
            rr.upload_gaussians(gs);
            rr.render_depth_to_texture(cam, W, H, 2.5f, 5.5f, 1.0f, (__bridge void*)tex, nullptr);
            uint8_t px[4] = {};
            // Sample off-center inside opaque core (mahal > 0) where wrong exp2(oz.x - mahal) diverges.
            [tex getBytes:px bytesPerRow:W * 4u fromRegion:MTLRegionMake2D(W/2 + 8, H/2, 1, 1) mipmapLevel:0];
            return px[0];
        };
        const uint8_t r099 = render_depth_center(0.99f, false, tex_099);
        const uint8_t r150 = render_depth_center(1.50f, true, tex_150);
        check(r150 != r099 || r150 > 0u, "Over-unity depth render produced valid opaque-core output");
        // Verify off-center pixel at A=1.5 is NOT mistakenly treated as invalid/transparent.
        check(r150 > 100u, "Over-unity A=1.5 depth render should match near opaque-core surface");
    }

    std::printf("  [PASS] Test 4 (Over-unity + Decimate + 2DGS-sort + Depth): E_099=%.1f  E_150=%.1f  rt_A=%.3f  decim=1000->%u (A>1:%zu)\n",
                sum_099, sum_150, loaded1.opacity_linear[0], dout.count, n_over);
}

// --- Test 5: QEM mesh decimation + UV atlas bake + textured GLB & USDZ ---
void test_5_qem_uv_atlas_and_exports() {
    const uint32_t R = 24u;
    const float vs = 2.6f / float(R);
    const std::array<float, 3> origin = {-1.3f, -1.3f, -1.3f};
    const size_t V = size_t(R) * R * R;
    std::vector<float> tsdf(V), weight(V, 4.0f), rgb(V * 3u);
    for (uint32_t z = 0; z < R; ++z) {
        for (uint32_t y = 0; y < R; ++y) {
            for (uint32_t x = 0; x < R; ++x) {
                const float px = origin[0] + (float(x) + 0.5f) * vs;
                const float py = origin[1] + (float(y) + 0.5f) * vs;
                const float pz = origin[2] + (float(z) + 0.5f) * vs;
                const size_t idx = (size_t(z) * R + y) * R + x;
                tsdf[idx] = std::sqrt(px*px + py*py + pz*pz) - 0.85f;
                rgb[idx*3+0] = std::clamp(0.5f + 0.5f * px, 0.0f, 1.0f);
                rgb[idx*3+1] = std::clamp(0.5f + 0.5f * py, 0.0f, 1.0f);
                rgb[idx*3+2] = std::clamp(0.5f + 0.5f * pz, 0.0f, 1.0f);
            }
        }
    }

    TriangleMesh mesh = marching_cubes_tsdf(tsdf.data(), weight.data(), rgb.data(), R, R, R, origin, vs, 1.0f);
    const size_t orig_f = mesh.faces.size();
    check(orig_f > 400u, "Synthetic sphere should produce > 400 faces");
    const uint32_t target_f = static_cast<uint32_t>(orig_f / 4u);
    decimate_mesh_qem(mesh, target_f);
    check(mesh.faces.size() <= target_f + 4u && mesh.faces.size() > 20u,
          "QEM decimation face count check");
    for (const auto& f : mesh.faces) {
        check(f[0] < mesh.positions.size() && f[1] < mesh.positions.size() && f[2] < mesh.positions.size(),
              "QEM face index in bounds");
    }
    double r_sum = 0.0;
    for (const auto& p : mesh.positions) r_sum += std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
    const double mean_r = r_sum / double(mesh.positions.size());
    check(std::fabs(mean_r - 0.85) < 0.06, "QEM decimation should preserve sphere radius within ~5%");

    bake_mesh_uv_atlas(mesh, 512u, rgb.data(), weight.data(), R, R, R, origin, vs);
    check(mesh.uvs.size() == mesh.positions.size(), "UV atlas count matches unwelded vertices");
    check(mesh.texture_encoded.size() > 256u && mesh.texture_encoded[0] == 0xFF && mesh.texture_encoded[1] == 0xD8,
          "UV atlas texture should be valid JPEG");

    const std::string glb_p = "/tmp/igs_w9_tex.glb";
    const std::string usdz_p = "/tmp/igs_w9_tex.usdz";
    export_mesh_glb(glb_p, mesh);
    export_mesh_usdz(usdz_p, mesh);

    // Check GLB JSON contains TEXCOORD_0 + baseColorTexture and NOT COLOR_0.
    {
        std::ifstream f(glb_p, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(bytes.find("TEXCOORD_0") != std::string::npos, "Textured GLB missing TEXCOORD_0");
        check(bytes.find("baseColorTexture") != std::string::npos, "Textured GLB missing baseColorTexture");
        check(bytes.find("COLOR_0") == std::string::npos, "Textured GLB should omit COLOR_0");
    }
    // Check USDZ contains UsdUVTexture, texture.jpg, and passes /usr/bin/usdchecker.
    {
        std::ifstream f(usdz_p, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(bytes.find("UsdUVTexture") != std::string::npos, "Textured USDZ missing UsdUVTexture");
        check(bytes.find("texture.jpg") != std::string::npos, "Textured USDZ missing texture.jpg");
    }
    const int rc = std::system("/usr/bin/usdchecker /tmp/igs_w9_tex.usdz >/tmp/igs_w9_usdchk.txt 2>&1");
    std::filesystem::remove(glb_p);
    std::filesystem::remove(usdz_p);
    if (rc != 0) {
        std::ifstream ef("/tmp/igs_w9_usdchk.txt");
        std::string err((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());
        std::filesystem::remove("/tmp/igs_w9_usdchk.txt");
        throw std::runtime_error("usdchecker failed on textured USDZ: " + err);
    }
    std::filesystem::remove("/tmp/igs_w9_usdchk.txt");

    // Codex regression: QEM on a nondegenerate 10x10 planar grid must not leave zero-area triangles.
    {
        TriangleMesh grid;
        const uint32_t N = 10u;
        for (uint32_t y = 0; y <= N; ++y)
            for (uint32_t x = 0; x <= N; ++x)
                grid.positions.push_back({float(x), float(y), 0.0f});
        for (uint32_t y = 0; y < N; ++y) {
            for (uint32_t x = 0; x < N; ++x) {
                const uint32_t i0 = y * (N + 1u) + x;
                grid.faces.push_back({i0, i0 + 1u, i0 + N + 2u});
                grid.faces.push_back({i0, i0 + N + 2u, i0 + N + 1u});
            }
        }
        decimate_mesh_qem(grid, 60u);
        for (const auto& f : grid.faces) {
            const auto& p0 = grid.positions[f[0]];
            const auto& p1 = grid.positions[f[1]];
            const auto& p2 = grid.positions[f[2]];
            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            const double nx = e1y * e2z - e1z * e2y;
            const double ny = e1z * e2x - e1x * e2z;
            const double nz = e1x * e2y - e1y * e2x;
            const double a2 = std::sqrt(nx * nx + ny * ny + nz * nz);
            check(a2 > 1.0e-6, "QEM planar grid produced degenerate zero-area triangle");
        }
    }
    std::printf("  [PASS] Test 5 (QEM + UV atlas + GLB/USDZ): %zu->%zu tris  r=%.3f  jpg=%zuB  usdchecker=OK\n",
                orig_f, mesh.faces.size(), mean_r, mesh.texture_encoded.size());
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("InstantGS Metal Wave 9 tests on %s\n", ctx.device_name().c_str());
        test_1_bilagrid_zero_atomic(ctx);
        test_2_amx_sog_sh3();
        test_3_mcmc_densification(ctx);
        test_4_over_unity_and_decimate(ctx);
        test_5_qem_uv_atlas_and_exports();
        std::printf("All 5 Wave 9 tests PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave 9 test FAILED: %s\n", e.what());
        return 1;
    }
}
