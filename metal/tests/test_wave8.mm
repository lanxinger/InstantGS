#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_densification.h"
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

void cam_w2c_c2w(const CameraParams& cam, float w2c[16], float c2w[16]) {
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            w2c[r * 4 + c] = cam.viewmatrix[c * 4 + r];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) c2w[r * 4 + c] = w2c[c * 4 + r];
        c2w[r * 4 + 3] = cam.campos[r];
    }
    c2w[12] = 0.0f; c2w[13] = 0.0f; c2w[14] = 0.0f; c2w[15] = 1.0f;
}

float half_to_float(uint16_t h) {
    __fp16 f;
    std::memcpy(&f, &h, sizeof(f));
    return float(f);
}

// --- Test 1: Bilateral Grid FD (incl. luma guidance derivative) + TV + vignetting convergence ---
void test_1_bilagrid_fd_and_vignetting(MetalContext& ctx) {
    const uint32_t W = 24, H = 16;
    const size_t plane = size_t(W) * H;
    const size_t N = plane * 3u;
    MetalRasterizer rast(ctx);
    MetalTrainer tr(ctx, rast);
    tr.init_bilagrid(2u);

    std::mt19937 rng(801);
    std::uniform_real_distribution<float> ud(0.15f, 0.85f), gd(-0.2f, 0.2f);
    // Perturb grid away from identity so luminance-guidance derivative is strongly non-zero.
    float* gptr = tr.bilagrid_buf().data_as<float>();
    for (uint32_t i = 0; i < IGS_BILAGRID_ELEMS; ++i) gptr[i] += gd(rng);

    std::vector<float> raw(N), dL_dout(N);
    for (size_t i = 0; i < N; ++i) {
        raw[i] = ud(rng);
        dL_dout[i] = gd(rng) * 3.0f;
    }
    MetalBuffer raw_b = ctx.make_buffer(N * sizeof(float));
    MetalBuffer dout_b = ctx.make_buffer(N * sizeof(float));
    raw_b.upload(ctx.mtl_device(), raw.data(), N * sizeof(float));
    dout_b.upload(ctx.mtl_device(), dL_dout.data(), N * sizeof(float));

    MetalBuffer pred_out, dL_draw, ggrad;
    tr.apply_bilagrid_backward(raw_b, dout_b, 0u, W, H, 0.0f, dL_draw, ggrad);

    auto eval_dot = [&]() -> double {
        tr.apply_bilagrid_forward(raw_b, 0u, W, H, pred_out);
        const float* op = pred_out.data_as<float>();
        double s = 0.0;
        for (size_t i = 0; i < N; ++i) s += double(op[i]) * double(dL_dout[i]);
        return s;
    };

    const float eps = 1e-3f;
    // Check pixel gradients (including exact luma-guidance chain rule).
    const float* gp_pix = dL_draw.data_as<float>();
    double dot_p = 0, na_p = 0, nr_p = 0;
    for (int k = 0; k < 24; ++k) {
        const size_t px = (k * 17u) % plane;
        for (int c = 0; c < 3; ++c) {
            const size_t idx = size_t(c) * plane + px;
            const float orig = raw[idx];
            raw_b.data_as<float>()[idx] = orig + eps;
            const double lp = eval_dot();
            raw_b.data_as<float>()[idx] = orig - eps;
            const double lm = eval_dot();
            raw_b.data_as<float>()[idx] = orig;
            const double fd = (lp - lm) / (2.0 * eps);
            const double an = double(gp_pix[idx]);
            dot_p += an * fd; na_p += an * an; nr_p += fd * fd;
        }
    }
    const double cos_pix = dot_p / std::sqrt(std::max(na_p * nr_p, 1e-30));

    // Check grid vertex gradients.
    const float* gp_grid = ggrad.data_as<float>();
    double dot_g = 0, na_g = 0, nr_g = 0;
    for (uint32_t i = 0; i < IGS_BILAGRID_ELEMS; ++i) {
        if (std::fabs(gp_grid[i]) < 1e-4f) continue;
        const float orig = gptr[i];
        gptr[i] = orig + eps;
        const double lp = eval_dot();
        gptr[i] = orig - eps;
        const double lm = eval_dot();
        gptr[i] = orig;
        const double fd = (lp - lm) / (2.0 * eps);
        const double an = double(gp_grid[i]);
        dot_g += an * fd; na_g += an * an; nr_g += fd * fd;
        if (nr_g > 0.0 && i > 4000u) break;
    }
    const double cos_grid = dot_g / std::sqrt(std::max(na_g * nr_g, 1e-30));
    check(cos_pix > 0.9999, "bilagrid pixel FD (incl. luma guidance) failed");
    check(cos_grid > 0.9999, "bilagrid vertex FD failed");

    // TV smoothness check: non-zero TV weight should add gradient pulling toward neighbors.
    MetalBuffer dL_draw_tv, ggrad_tv;
    tr.apply_bilagrid_backward(raw_b, dout_b, 0u, W, H, 1.0f, dL_draw_tv, ggrad_tv);
    double tv_diff = 0.0;
    for (uint32_t i = 0; i < IGS_BILAGRID_ELEMS; ++i) {
        tv_diff += std::fabs(double(ggrad_tv.data_as<float>()[i]) - double(gp_grid[i]));
    }
    check(tv_diff > 1e-3, "bilagrid TV grad had no effect");

    // Vignetting convergence: fit a spatially-varying darkened target from flat gray input.
    std::vector<float> flat_in(N, 0.7f), vig_targ(N, 0.0f);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const float dx = (float(x) / float(W - 1)) - 0.5f;
            const float dy = (float(y) / float(H - 1)) - 0.5f;
            const float vign = 1.0f - 1.2f * (dx * dx + dy * dy);
            const size_t p = size_t(y) * W + x;
            vig_targ[p] = 0.7f * vign;
            vig_targ[plane + p] = 0.7f * vign * 0.9f;
            vig_targ[2 * plane + p] = 0.7f * vign * 0.8f;
        }
    }
    MetalRasterizer rast2(ctx);
    float p_xyz[3] = {0, 0, 0}, p_sc[3] = {-0.5f, -0.5f, -0.5f}, p_rot[4] = {1, 0, 0, 0},
          p_op[1] = {4.0f}, p_dc[3] = {0.7f, 0.7f, 0.7f}, p_rest[45] = {};
    GaussianScene gs{1, 0, 0.25f, p_xyz, p_sc, p_rot, p_op, p_dc, nullptr, 0, p_rest};
    rast2.upload_gaussians(gs);
    MetalTrainer tr2(ctx, rast2);
    tr2.init_bilagrid(1u);
    MetalBuffer tb = ctx.make_buffer(N * sizeof(float));
    tb.upload(ctx.mtl_device(), vig_targ.data(), N * sizeof(float));
    CameraParams cam = make_lookat_cam({0, 0, -2.0f}, 0.55f);
    std::vector<CameraParams> cs{cam};
    std::vector<const MetalBuffer*> ts{&tb};
    std::vector<uint32_t> ws{W}, hs{H}, vids{0u};
    LossConfig lc{1.0f, 0.0f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{}; ac.lr_xyz = 0; ac.lr_scales = 0; ac.lr_rotations = 0; ac.lr_opacities = 0; ac.lr_sh_dc = 0; ac.lr_sh_rest = 0;
    ac.bilagrid_lr = 0.05f; ac.bilagrid_tv = 1e-4f;
    BatchOptions bo{}; bo.view_ids = &vids; bo.async_pipeline = false;
    const float l0 = tr2.train_batch_step_ex(cs, ts, ws, hs, {0.7f, 0.7f, 0.7f}, lc, ac, bo).loss;
    float lf = l0;
    for (int s = 0; s < 60; ++s) lf = tr2.train_batch_step_ex(cs, ts, ws, hs, {0.7f, 0.7f, 0.7f}, lc, ac, bo).loss;
    check(lf < l0 * 0.2f, "bilagrid vignetting fit did not converge");
    std::printf("  [PASS] Test 1 (BilaGrid FD + TV + vignetting)   cos_pix=%.6f  cos_grid=%.6f  loss=%.4f->%.4f\n",
                cos_pix, cos_grid, l0, lf);
}

// --- Test 2: 2DGS (scales.z grad == 0) + rotated normal convention + Depth-Normal Consistency FD ---
void test_2_2dgs_and_normal_consistency_fd(MetalContext& ctx) {
    // 2a. Explicit 45-degree Y-rotation check: covariance normal is row 2 of R = (R0.z, R1.z, R2.z).
    {
        const float half_ang = 0.25f * 3.14159265f * 0.5f;  // 22.5 deg -> 45 deg Y rotation
        float xyz1[3] = {0.0f, 0.0f, 0.0f};
        float sc1[3] = {std::log(0.4f), std::log(0.4f), std::log(0.4f)};
        float rot1[4] = {std::cos(half_ang), 0.0f, std::sin(half_ang), 0.0f};
        float op1[1] = {4.0f}, dc1[3] = {0.5f, 0.5f, 0.5f}, rest1[45] = {};
        CameraParams cam1 = make_lookat_cam({0.0f, 0.0f, -2.5f}, 0.55f);
        MetalRasterizer rast1(ctx);
        rast1.set_2dgs(true);
        GaussianScene gs1{1, 0, 0.25f, xyz1, sc1, rot1, op1, dc1, nullptr, 0, rest1};
        rast1.upload_gaussians(gs1);
        MetalBuffer col1;
        rast1.forward_training_prepare(cam1, 32, 24, 1.0f, col1, nullptr, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast1.encode_compute_projected_normals(enc, cam1, 32, 24, 1.0f);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        const float* np = rast1.projected_normals_buf().data_as<float>();
        const float s45 = std::sqrt(0.5f);
        // W2C_rot is identity, p_cam = (0, 0, +2.5), row 2 of R is (+s45, 0, +s45), flipped to (-s45, 0, -s45).
        const float dot_exp = np[0] * (-s45) + np[1] * 0.0f + np[2] * (-s45);
        check(dot_exp > 0.9999f, "rotated 2DGS projected normal does not match covariance row-2 axis");
    }

    const uint32_t P = 6, W = 32, H = 24;
    std::mt19937 rng(802);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
    std::uniform_real_distribution<float> qd(-0.6f, 0.6f);
    std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P, 1.5f), dc(P * 3, 0.2f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = ud(rng); xyz[3*i+1] = ud(rng); xyz[3*i+2] = 0.2f * ud(rng);
        sc[3*i+0] = std::log(0.28f); sc[3*i+1] = std::log(0.24f); sc[3*i+2] = std::log(0.15f);
        rot[4*i+0] = 0.8f; rot[4*i+1] = qd(rng); rot[4*i+2] = qd(rng); rot[4*i+3] = qd(rng);
    }
    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -2.5f}, 0.55f);
    MetalRasterizer rast(ctx);
    rast.set_2dgs(true);
    GaussianScene gs{P, 0, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    MetalTrainer tr(ctx, rast);
    tr.resize_grad_buffers(P);

    MetalBuffer color_b, depth_b, norm_b, dL_dpix, dL_dnorm, dL_ddepth, g_dproj, g_nproj;
    const size_t pixels = size_t(W) * H;
    dL_dpix = ctx.make_buffer(pixels * 3u * sizeof(float));
    std::memset(dL_dpix.data(), 0, dL_dpix.size_bytes());

    auto run_nc = [&]() -> float {
        rast.forward_training_prepare(cam, W, H, 1.0f, color_b, nullptr, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_compute_projected_normals(enc, cam, W, H, 1.0f);
        rast.encode_forward_training_render_depth_normal(enc, W, H, {0, 0, 0}, color_b, depth_b, norm_b);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        return tr.compute_normal_consistency_loss(norm_b, depth_b, rast.final_T_buf(), cam, W, H, 1.0f, dL_dnorm, dL_ddepth);
    };

    const float base_l = run_nc();
    check(std::isfinite(base_l) && base_l > 0.0f, "expected positive finite normal consistency loss");

    // Analytical backward.
    {
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render_depth_normal(enc, W, H, {0, 0, 0}, dL_dpix, dL_ddepth,
                                                 depth_b, dL_dnorm, tr.projected_grads_buf(),
                                                 g_dproj, g_nproj);
        rast.encode_backward_preprocess(enc, cam, W, H, 1.0f, tr.projected_grads_buf(),
                                        tr.grad_means3D_buf(), tr.grad_scales_buf(),
                                        tr.grad_rotations_buf(), tr.grad_opacities_buf(),
                                        tr.grad_sh_dc_buf(), tr.grad_sh_rest_buf(), &g_dproj);
        rast.encode_backward_add_normal_grad(enc, cam, W, H, 1.0f, g_nproj, tr.grad_rotations_buf(), false);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    }

    // In 2DGS mode, grad_scales_raw.z MUST be identically zero.
    const float* gsc = tr.grad_scales_buf().data_as<float>();
    for (uint32_t i = 0; i < P; ++i) {
        check(gsc[3*i + 2] == 0.0f, "2DGS scales.z gradient must be zero");
    }

    // FD check on rotations (combines covariance Jacobian + analytical normal rotation grad).
    std::vector<float> an_rot(tr.grad_rotations_buf().data_as<float>(),
                              tr.grad_rotations_buf().data_as<float>() + P * 4);
    const float eps = 1e-3f;
    double dot = 0, na = 0, nr = 0;
    for (uint32_t i = 0; i < P * 4; ++i) {
        float* rp = rast.rotations_buf().data_as<float>();
        const float orig = rp[i];
        rp[i] = orig + eps;
        const float lp = run_nc();
        rp[i] = orig - eps;
        const float lm = run_nc();
        rp[i] = orig;
        const double fd = (double(lp) - double(lm)) / (2.0 * eps);
        const double an = double(an_rot[i]);
        dot += an * fd; na += an * an; nr += fd * fd;
    }
    const double cos_rot = dot / std::sqrt(std::max(na * nr, 1e-30));
    check(cos_rot > 0.995, "2DGS + normal consistency rotation FD mismatch");
    std::printf("  [PASS] Test 2 (2DGS + normal consistency FD)    base=%.4f  cos_rot=%.5f  sz_grad=0\n",
                base_l, cos_rot);
}

// --- Test 3: GPU TSDF + Marching Tetrahedra + OBJ/GLB/USDZ + /usr/bin/usdchecker ---
void test_3_tsdf_mesh_and_usdz(MetalContext& ctx) {
    // Analytic sphere TSDF volume -> Marching Tetrahedra -> radius & usdchecker check.
    const uint32_t R = 32;
    const float origin_v = -1.2f;
    const float vox = 2.4f / float(R);
    const float radius = 0.75f;
    const size_t total = size_t(R) * R * R;
    std::vector<float> tsdf(total), weight(total, 1.0f), rgb(total * 3);
    for (uint32_t z = 0; z < R; ++z) {
        for (uint32_t y = 0; y < R; ++y) {
            for (uint32_t x = 0; x < R; ++x) {
                const float px = origin_v + (float(x) + 0.5f) * vox;
                const float py = origin_v + (float(y) + 0.5f) * vox;
                const float pz = origin_v + (float(z) + 0.5f) * vox;
                const float d = std::sqrt(px*px + py*py + pz*pz) - radius;
                const size_t idx = (size_t(z) * R + y) * R + x;
                tsdf[idx] = std::clamp(d / (4.0f * vox), -1.0f, 1.0f);
                rgb[idx*3 + 0] = 0.5f + 0.4f * (px / radius);
                rgb[idx*3 + 1] = 0.5f + 0.4f * (py / radius);
                rgb[idx*3 + 2] = 0.5f + 0.4f * (pz / radius);
            }
        }
    }
    const TriangleMesh sph = marching_cubes_tsdf(tsdf.data(), weight.data(), rgb.data(),
                                                 R, R, R, {origin_v, origin_v, origin_v}, vox, 0.5f);
    check(sph.positions.size() > 100 && sph.faces.size() > 200, "sphere mesh unexpectedly small");
    double max_r_err = 0.0;
    for (const auto& p : sph.positions) {
        const double r = std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
        max_r_err = std::max(max_r_err, std::fabs(r - radius));
    }
    check(max_r_err < vox * 0.5, "sphere mesh vertices drifted off analytic radius");

    // Also test GPU TSDF integration on a synthetic multi-view Gaussian cluster.
    const uint32_t P = 48, W = 64, H = 64;
    std::vector<float> xyz(P*3), sc(P*3, std::log(0.22f)), rot(P*4, 0.0f), op(P, 3.0f), dc(P*3, 0.6f), rest(P*45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        const float th = float(i) * 2.39996f;
        const float yy = 1.0f - 2.0f * (float(i) + 0.5f) / float(P);
        const float rr = std::sqrt(std::max(0.0f, 1.0f - yy * yy));
        xyz[3*i+0] = 0.6f * rr * std::cos(th);
        xyz[3*i+1] = 0.6f * yy;
        xyz[3*i+2] = 0.6f * rr * std::sin(th);
        rot[4*i+0] = 1.0f;
    }
    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 0, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);
    std::vector<CameraParams> cams;
    std::vector<uint32_t> ws, hs;
    for (int k = 0; k < 8; ++k) {
        const float a = float(k) * 0.785398f;
        cams.push_back(make_lookat_cam({2.4f * std::sin(a), 0.3f, -2.4f * std::cos(a)}, 0.55f));
        ws.push_back(W); hs.push_back(H);
    }
    TSDFExtractConfig tcfg{}; tcfg.resolution = 28; tcfg.max_views = 8;
    const TriangleMesh gmesh = extract_tsdf_mesh(ctx, rast, cams, ws, hs, tcfg);
    check(gmesh.positions.size() > 20 && gmesh.faces.size() > 20, "GPU TSDF extracted empty mesh");

    const std::string obj_p = "/tmp/igs_w8_test.obj";
    const std::string glb_p = "/tmp/igs_w8_test.glb";
    const std::string usdz_p = "/tmp/igs_w8_test.usdz";
    export_mesh_obj(obj_p, gmesh);
    export_mesh_glb(glb_p, gmesh);
    export_mesh_usdz(usdz_p, gmesh);

    // Check GLB magic header ("glTF", version 2).
    {
        std::ifstream f(glb_p, std::ios::binary);
        uint32_t magic = 0, ver = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&ver), 4);
        check(magic == 0x46546C67u && ver == 2u, "GLB header invalid");
    }
    // Validate USDZ with Apple's /usr/bin/usdchecker.
    const int rc = std::system(("/usr/bin/usdchecker " + usdz_p + " >/dev/null 2>&1").c_str());
    check(rc == 0, "/usr/bin/usdchecker rejected exported USDZ");

    std::filesystem::remove(obj_p);
    std::filesystem::remove(glb_p);
    std::filesystem::remove(usdz_p);

    // 3b. Distant-camera small-object check (0.10 m diameter object viewed from 1.5 m away, >> 2.5 * diag).
    {
        const uint32_t Ps = 32;
        std::vector<float> sxyz(Ps*3), ssc(Ps*3, std::log(0.02f)), srot(Ps*4, 0.0f),
                           sop(Ps, 3.0f), sdc(Ps*3, 0.6f), srest(Ps*45, 0.0f);
        for (uint32_t i = 0; i < Ps; ++i) {
            const float th = float(i) * 2.39996f;
            const float yy = 1.0f - 2.0f * (float(i) + 0.5f) / float(Ps);
            const float rr = std::sqrt(std::max(0.0f, 1.0f - yy * yy));
            sxyz[3*i+0] = 0.05f * rr * std::cos(th);
            sxyz[3*i+1] = 0.05f * yy;
            sxyz[3*i+2] = 0.05f * rr * std::sin(th);
            srot[4*i+0] = 1.0f;
        }
        MetalRasterizer rast_s(ctx);
        GaussianScene gs_s{Ps, 0, 0.25f, sxyz.data(), ssc.data(), srot.data(), sop.data(), sdc.data(), nullptr, 0, srest.data()};
        rast_s.upload_gaussians(gs_s);
        std::vector<CameraParams> scms;
        std::vector<uint32_t> sws, shs;
        for (int k = 0; k < 8; ++k) {
            const float a = float(k) * 0.785398f;
            scms.push_back(make_lookat_cam({1.5f * std::sin(a), 0.1f, -1.5f * std::cos(a)}, 0.15f));
            sws.push_back(W); shs.push_back(H);
        }
        TSDFExtractConfig scfg{}; scfg.resolution = 24; scfg.max_views = 8;
        const TriangleMesh smesh = extract_tsdf_mesh(ctx, rast_s, scms, sws, shs, scfg);
        check(smesh.positions.size() > 20 && smesh.faces.size() > 20,
              "distant-camera small-object TSDF extracted empty mesh");
    }

    // 3c. Saddle-cell per-tetrahedron outward winding check: f(x,y,z) = (2x-1)*(2y-1).
    {
        float sad_t[8], sad_w[8], sad_c[24] = {};
        for (int z = 0; z < 2; ++z) {
            for (int y = 0; y < 2; ++y) {
                for (int x = 0; x < 2; ++x) {
                    const int i = (z * 2 + y) * 2 + x;
                    sad_t[i] = float((2 * x - 1) * (2 * y - 1));
                    sad_w[i] = 1.0f;
                }
            }
        }
        const TriangleMesh sm = marching_cubes_tsdf(sad_t, sad_w, sad_c, 2, 2, 2, {0, 0, 0}, 1.0f, 0.5f);
        check(!sm.faces.empty(), "saddle-cell produced no triangles");
        for (const auto& fc : sm.faces) {
            const auto& p0 = sm.positions[fc[0]];
            const auto& p1 = sm.positions[fc[1]];
            const auto& p2 = sm.positions[fc[2]];
            const float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            const float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            const float nx = e1y * e2z - e1z * e2y;
            const float ny = e1z * e2x - e1x * e2z;
            const float nz = e1x * e2y - e1y * e2x;
            const float cx = (p0[0] + p1[0] + p2[0]) / 3.0f - 0.5f;
            const float cy = (p0[1] + p1[1] + p2[1]) / 3.0f - 0.5f;
            const float gx = 2.0f * (2.0f * cy - 1.0f);
            const float gy = 2.0f * (2.0f * cx - 1.0f);
            check(nx * gx + ny * gy + nz * 0.0f > 0.0f,
                  "saddle-cell triangle wound inward");
        }
    }

    // 3d. GLB vertex colors must be converted from sRGB to linear RGB.
    {
        TriangleMesh m{};
        m.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
        m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
        m.colors = {{0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}};
        m.faces = {{0, 1, 2}};
        const std::string col_glb = "/tmp/igs_w8_col.glb";
        export_mesh_glb(col_glb, m);
        std::ifstream f(col_glb, std::ios::binary);
        uint32_t hdr[3] = {}, c0[2] = {}, c1[2] = {};
        f.read(reinterpret_cast<char*>(hdr), 12);
        f.read(reinterpret_cast<char*>(c0), 8);
        f.seekg(c0[0], std::ios::cur);
        f.read(reinterpret_cast<char*>(c1), 8);
        f.seekg(3 * 12 * 2, std::ios::cur);  // skip POSITION + NORMAL (3 verts * 12 bytes each)
        float lin[3] = {};
        f.read(reinterpret_cast<char*>(lin), 12);
        std::filesystem::remove(col_glb);
        const float exp_lin = std::pow((0.5f + 0.055f) / 1.055f, 2.4f);
        check(std::fabs(lin[0] - exp_lin) < 1e-4f &&
              std::fabs(lin[1] - exp_lin) < 1e-4f &&
              std::fabs(lin[2] - exp_lin) < 1e-4f,
              "GLB COLOR_0 was not converted from sRGB to linear");
    }

    std::printf("  [PASS] Test 3 (TSDF + OBJ/GLB/USDZ + usdchecker) sph_err=%.4f  gpu_mesh=%zuV/%zuF  usdchecker=OK  distant=OK\n",
                max_r_err, gmesh.positions.size(), gmesh.faces.size());
}

// --- Test 4: Temporal G-buffer & analytic motion vector accuracy ---
void test_4_temporal_gbuffer_motion(MetalContext& ctx) {
    const uint32_t W = 128, H = 96;
    const float z_plane = 3.0f;
    // Place one large fronto-parallel Gaussian filling the center of the view.
    float xyz[3] = {0.0f, 0.0f, z_plane}, sc[3] = {std::log(2.0f), std::log(2.0f), std::log(0.01f)},
          rot[4] = {1, 0, 0, 0}, op[1] = {5.0f}, dc[3] = {0.5f, 0.5f, 0.5f}, rest[45] = {};
    MetalRasterizer rast(ctx);
    GaussianScene gs{1, 0, 0.25f, xyz, sc, rot, op, dc, nullptr, 0, rest};
    rast.upload_gaussians(gs);

    CameraParams cam_prev = make_lookat_cam({0.0f, 0.0f, 0.0f}, 0.55f);
    // Point forward along +Z directly at (0, 0, 3).
    auto make_z_cam = [&](float cx_pos) -> CameraParams {
        CameraParams c{};
        // W2C translates world by (-cx_pos, 0, 0) -> row-major W2C^T puts -cx_pos at [12].
        c.viewmatrix[0] = 1.0f; c.viewmatrix[5] = 1.0f; c.viewmatrix[10] = 1.0f; c.viewmatrix[15] = 1.0f;
        c.viewmatrix[12] = -cx_pos;
        c.campos[0] = cx_pos; c.campos[1] = 0.0f; c.campos[2] = 0.0f;
        c.tan_fovx = 0.55f; c.tan_fovy = 0.55f;
        return c;
    };
    const float shift_x = 0.15f;  // Move camera +X by 0.15 m -> surface shifts left in cur, so prev_x - cur_x > 0!
    cam_prev = make_z_cam(0.0f);
    CameraParams cam_cur = make_z_cam(shift_x);
    float prev_w2c[16], prev_c2w[16], cur_w2c[16], cur_c2w[16];
    cam_w2c_c2w(cam_prev, prev_w2c, prev_c2w);
    cam_w2c_c2w(cam_cur, cur_w2c, cur_c2w);

    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
    MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
    cd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; cd.storageMode = MTLStorageModeShared;
    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:W height:H mipmapped:NO];
    dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; dd.storageMode = MTLStorageModeShared;
    MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:W height:H mipmapped:NO];
    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; md.storageMode = MTLStorageModeShared;
    id<MTLTexture> ctex = [dev newTextureWithDescriptor:cd];
    id<MTLTexture> dtex = [dev newTextureWithDescriptor:dd];
    id<MTLTexture> mtex = [dev newTextureWithDescriptor:md];

    rast.render_temporal_to_textures(cam_cur, cur_c2w, prev_w2c, cam_prev, W, H,
                                     0.2f, 20.0f, 0.0f, 0.0f, {0, 0, 0}, 1.0f,
                                     (__bridge void*)ctex, (__bridge void*)dtex, (__bridge void*)mtex, nullptr);

    std::vector<uint16_t> mot(size_t(W) * H * 2u);
    [mtex getBytes:mot.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    std::vector<float> dep(size_t(W) * H);
    [dtex getBytes:dep.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];

    const uint32_t cx = W / 2, cy = H / 2;
    const size_t p = size_t(cy) * W + cx;
    const float mx = half_to_float(mot[p * 2u + 0u]);
    const float my = half_to_float(mot[p * 2u + 1u]);
    const float fx = float(W) / (2.0f * cam_cur.tan_fovx);
    const float expect_mx = fx * (shift_x / z_plane);
    const float err_x = std::fabs(mx - expect_mx);
    const float err_y = std::fabs(my);
    check(dep[p] > 0.0f && dep[p] < 1.0f, "temporal depth NDC out of range");
    check(err_x < 0.5f && err_y < 0.5f, "temporal motion vector error exceeded 0.5 px");

    // 4b. High-resolution fallback (4096x4096 -> num_tiles=65536 > 65535) jitter propagation check.
    const uint32_t HW = 4096, HH = 4096;
    float jxyz[3] = {0.0f, 0.0f, 3.0f};
    float jsc[3] = {std::log(0.002f), std::log(0.002f), std::log(0.002f)};
    float jrot[4] = {1, 0, 0, 0}, jop[1] = {5.0f}, jdc[3] = {1.5f, 1.5f, 1.5f}, jrest[45] = {};
    MetalRasterizer rast_hi(ctx);
    GaussianScene gs_hi{1, 0, 0.25f, jxyz, jsc, jrot, jop, jdc, nullptr, 0, jrest};
    rast_hi.upload_gaussians(gs_hi);
    CameraParams cam_hi = make_z_cam(0.0f);
    float hi_w2c[16], hi_c2w[16];
    cam_w2c_c2w(cam_hi, hi_w2c, hi_c2w);

    MTLTextureDescriptor* hcd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:HW height:HH mipmapped:NO];
    hcd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; hcd.storageMode = MTLStorageModeShared;
    MTLTextureDescriptor* hdd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:HW height:HH mipmapped:NO];
    hdd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; hdd.storageMode = MTLStorageModeShared;
    MTLTextureDescriptor* hmd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:HW height:HH mipmapped:NO];
    hmd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; hmd.storageMode = MTLStorageModeShared;
    id<MTLTexture> hctex = [dev newTextureWithDescriptor:hcd];
    id<MTLTexture> hdtex = [dev newTextureWithDescriptor:hdd];
    id<MTLTexture> hmtex = [dev newTextureWithDescriptor:hmd];

    auto measure_centroid = [&](float jx, float jy) -> std::array<double, 2> {
        rast_hi.render_temporal_to_textures(cam_hi, hi_c2w, hi_w2c, cam_hi, HW, HH,
                                            0.2f, 20.0f, jx, jy, {0, 0, 0}, 1.0f,
                                            (__bridge void*)hctex, (__bridge void*)hdtex, (__bridge void*)hmtex, nullptr);
        const uint32_t CW = 32, CH = 32;
        const uint32_t ox = HW / 2 - CW / 2, oy = HH / 2 - CH / 2;
        std::vector<uint8_t> crop(size_t(CW) * CH * 4u);
        [hctex getBytes:crop.data() bytesPerRow:CW * 4 fromRegion:MTLRegionMake2D(ox, oy, CW, CH) mipmapLevel:0];
        double sum_w = 0.0, sx_w = 0.0, sy_w = 0.0;
        for (uint32_t y = 0; y < CH; ++y) {
            for (uint32_t x = 0; x < CW; ++x) {
                const double w = double(crop[(size_t(y) * CW + x) * 4u]);
                sum_w += w;
                sx_w += w * double(ox + x);
                sy_w += w * double(oy + y);
            }
        }
        check(sum_w > 0.0, "high-res jitter test crop was empty");
        return {sx_w / sum_w, sy_w / sum_w};
    };

    const auto c0 = measure_centroid(0.0f, 0.0f);
    const auto c1 = measure_centroid(3.0f, -2.0f);
    const double djx = c1[0] - c0[0];
    const double djy = c1[1] - c0[1];
    check(std::fabs(djx - 3.0) < 0.25 && std::fabs(djy + 2.0) < 0.25,
          "high-res (>65535 tiles) temporal fallback dropped jitter");

    std::printf("  [PASS] Test 4 (Temporal G-buffer + 4K jitter)   mx=%.2f (exp %.2f)  my=%.2f  z_ndc=%.4f  hires_j=(%.2f,%.2f)\n",
                mx, expect_mx, my, dep[p], djx, djy);
}

// --- Test 5: 2DGS export parity (.ply/.splat/.spz planar scale & 2-axis 3D filter baking) ---
void test_5_2dgs_export_parity(MetalContext& ctx) {
    const uint32_t P = 8, W = 64, H = 48;
    std::mt19937 rng(805);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
    std::uniform_real_distribution<float> qd(-0.6f, 0.6f);
    std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P, 2.0f), dc(P * 3, 0.4f), rest(P * 45, 0.0f);
    std::vector<float> f3d(P);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = ud(rng); xyz[3*i+1] = ud(rng); xyz[3*i+2] = 0.2f * ud(rng);
        sc[3*i+0] = std::log(0.22f); sc[3*i+1] = std::log(0.18f); sc[3*i+2] = std::log(0.16f);
        rot[4*i+0] = 0.85f; rot[4*i+1] = qd(rng); rot[4*i+2] = qd(rng); rot[4*i+3] = qd(rng);
        dc[3*i+0] = 0.5f + 0.5f * ud(rng); dc[3*i+1] = 0.4f + 0.5f * ud(rng); dc[3*i+2] = 0.3f + 0.5f * ud(rng);
        f3d[i] = 0.002f;
    }

    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -2.5f}, 0.55f);
    MetalRasterizer rast_2d(ctx);
    rast_2d.set_2dgs(true);
    GaussianScene gs{P, 0, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast_2d.upload_gaussians(gs);
    rast_2d.set_filter_3d_values(f3d.data(), P);
    rast_2d.set_filter_3d_enabled(true);

    std::vector<float> ref_img;
    rast_2d.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, ref_img);

    MetalTrainer tr(ctx, rast_2d);
    const std::string ply_p = "/tmp/igs_w8_2dgs.ply";
    const std::string splat_p = "/tmp/igs_w8_2dgs.splat";
    const std::string spz_p = "/tmp/igs_w8_2dgs.spz";
    tr.export_ply(ply_p);
    tr.export_splat(splat_p);
    tr.export_spz(spz_p);

    // Parse binary little-endian PLY written by MetalTrainer::export_ply (59 floats/vertex).
    std::vector<float> p_xyz(P * 3), p_sc(P * 3), p_rot(P * 4), p_op(P), p_dc(P * 3), p_rest(P * 45);
    {
        std::ifstream f(ply_p, std::ios::binary);
        check(bool(f), "failed to open exported 2DGS PLY");
        std::string line;
        while (std::getline(f, line)) {
            if (line == "end_header") break;
        }
        for (uint32_t i = 0; i < P; ++i) {
            f.read(reinterpret_cast<char*>(p_xyz.data() + 3u * i), 3u * sizeof(float));
            f.read(reinterpret_cast<char*>(p_dc.data() + 3u * i), 3u * sizeof(float));
            f.read(reinterpret_cast<char*>(p_rest.data() + 45u * i), 45u * sizeof(float));
            f.read(reinterpret_cast<char*>(p_op.data() + i), sizeof(float));
            f.read(reinterpret_cast<char*>(p_sc.data() + 3u * i), 3u * sizeof(float));
            f.read(reinterpret_cast<char*>(p_rot.data() + 4u * i), 4u * sizeof(float));
            check(p_sc[3u * i + 2u] <= -12.0f, "exported 2DGS PLY scale_2 not planar (<= -12)");
        }
    }

    // Check .splat and .spz planar third scale as well.
    {
        OwnedGaussianData sd, zd;
        load_splat(splat_p, sd);
        load_spz(spz_p, zd);
        check(sd.count == P && zd.count == P, "exported 2DGS splat/spz count mismatch");
        for (uint32_t i = 0; i < P; ++i) {
            check(sd.scales_raw[3u * i + 2u] <= -11.9f, "exported 2DGS .splat scale_2 not planar");
            check(zd.scales_raw[3u * i + 2u] <= -9.9f, "exported 2DGS .spz scale_2 not planar");
        }
    }

    // Reload PLY into default 3DGS rasterizer (is_2dgs = false, has_filter_3d = false) and compare renders.
    MetalRasterizer rast_3d(ctx);
    GaussianScene gs3{P, 0, 0.25f, p_xyz.data(), p_sc.data(), p_rot.data(), p_op.data(), p_dc.data(), nullptr, 0, p_rest.data()};
    rast_3d.upload_gaussians(gs3);
    std::vector<float> test_img;
    rast_3d.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, test_img);

    double mse = 0.0;
    for (size_t i = 0; i < ref_img.size(); ++i) {
        const double d = double(ref_img[i]) - double(test_img[i]);
        mse += d * d;
    }
    mse /= double(ref_img.size());
    const double psnr = (mse > 0.0) ? (-10.0 * std::log10(mse)) : 99.0;

    std::filesystem::remove(ply_p);
    std::filesystem::remove(splat_p);
    std::filesystem::remove(spz_p);
    check(psnr > 45.0, "reloaded 2DGS PLY rendered in 3DGS mode diverged from 2DGS render");
    std::printf("  [PASS] Test 5 (2DGS export parity PLY/SPLAT/SPZ)  psnr=%.2f dB  scale2<= -12.0\n", psnr);
}

// --- Test 6: 2DGS planar-aware densification (long-axis split, structure split, max-scale prune) ---
void test_6_2dgs_planar_densification(MetalContext& ctx) {
    // 6a. Long-axis split with s2 > s0, s1 MUST split strictly in-plane (axis 0), keeping z == 0 and s2 unchanged.
    {
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        float sc[3] = {-4.0f, -4.0f, -3.0f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float op[1] = {2.0f}, dc[3] = {0.5f, 0.5f, 0.5f}, rest[45] = {};
        MetalRasterizer rast(ctx);
        rast.set_2dgs(true);
        GaussianScene gs{1, 0, 0.25f, xyz, sc, rot, op, dc, nullptr, 0, rest};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.resize_grad_buffers(1);
        DensityManager dm(ctx, rast, tr);
        dm.reset_stats();
        DensificationStats st{};
        st.grad_accum = 1.0f;
        st.grad_abs_accum = 1.0f;
        st.denom = 1u;
        st.max_screen_extent = 0.0f;
        *const_cast<MetalBuffer&>(dm.densification_stats_buf()).data_as<DensificationStats>() = st;

        TrainConfig cfg{};
        cfg.max_gaussians = 16u;
        const auto ev = dm.run_long_axis_split(cfg, 1.0f, false, false);
        check(ev.count_after == 2u, "2DGS long-axis split did not produce 2 Gaussians");
        const float* p = rast.means3D_buf().data_as<float>();
        const float* s = rast.scales_raw_buf().data_as<float>();
        check(std::fabs(p[2]) < 1.0e-6f && std::fabs(p[5]) < 1.0e-6f,
              "2DGS long-axis split displaced children out of disk plane (Z != 0)");
        check(std::fabs(p[0] - p[3]) > 1.0e-4f,
              "2DGS long-axis split did not displace children along in-plane axis 0");
        check(s[0] < -4.0f && s[3] < -4.0f && std::fabs(s[2] - (-3.0f)) < 1.0e-6f,
              "2DGS long-axis split shrunk wrong axis (expected axis 0, not axis 2)");
    }

    // 6b. Structure split with s2 > s0, s1 MUST keep kz == 1 and displace children strictly in-plane.
    {
        const uint32_t W = 32, H = 32;
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        float sc[3] = {-1.0f, -1.2f, -0.5f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float op[1] = {3.0f}, dc[3] = {0.5f, 0.5f, 0.5f}, rest[45] = {};
        MetalRasterizer rast(ctx);
        rast.set_2dgs(true);
        GaussianScene gs{1, 0, 0.25f, xyz, sc, rot, op, dc, nullptr, 0, rest};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.resize_grad_buffers(1);
        DensityManager dm(ctx, rast, tr);
        dm.reset_stats();
        dm.reset_freq_stats();

        CameraParams cam = make_lookat_cam({0.0f, 0.0f, -2.0f}, 0.55f);
        MetalBuffer col;
        rast.forward_training_prepare(cam, W, H, 1.0f, col, nullptr, false);
        float* pg = tr.projected_grads_buf().data_as<float>();
        std::memset(pg, 0, tr.projected_grads_buf().size_bytes());
        pg[IGS_GRAD_MEAN_X] = 0.5f;
        pg[IGS_GRAD_MEAN_Y] = 0.5f;

        MetalBuffer st_map = ctx.make_buffer(size_t(W) * H * sizeof(float));
        std::fill_n(st_map.data_as<float>(), size_t(W) * H, 1.0f);

        TrainConfig cfg{};
        cfg.max_gaussians = 64u;
        cfg.freq_opacity_threshold = 0.0f;
        cfg.freq_grad_threshold = 0.0f;
        cfg.importance_score_threshold = 0.0f;
        cfg.structure_grad_threshold = 0.0f;
        cfg.structure_grad_abs_threshold = 0.0f;
        cfg.percent_dense = 0.01f;
        cfg.prune_min_opacity = 0.0f;
        cfg.prune_max_scale = 0.0f;
        cfg.prune_ratio_threshold = 2.0f;
        dm.accumulate_freq_stats(cam, W, H, st_map, cfg, 123u, 1.0f, nullptr);

        DensificationStats ds{};
        ds.grad_accum = 1.0f;
        ds.grad_abs_accum = 1.0f;
        ds.denom = 1u;
        ds.max_screen_extent = 0.0f;
        *const_cast<MetalBuffer&>(dm.densification_stats_buf()).data_as<DensificationStats>() = ds;

        const auto ev = dm.run_structure_densify(cfg, 1.0f);
        check(ev.count_after >= 2u, "2DGS structure split did not produce >= 2 children");
        const float* p = rast.means3D_buf().data_as<float>();
        const float* s = rast.scales_raw_buf().data_as<float>();
        bool any_xy_shrunk = false;
        for (uint32_t i = 0; i < ev.count_after; ++i) {
            check(std::fabs(p[3u * i + 2u]) < 1.0e-6f,
                  "2DGS structure split displaced child out of disk plane (Z != 0)");
            check(std::fabs(s[3u * i + 2u] - (-0.5f)) < 1.0e-6f,
                  "2DGS structure split modified ignored Z scale");
            if (s[3u * i + 0u] < -1.0f || s[3u * i + 1u] < -1.2f) any_xy_shrunk = true;
        }
        check(any_xy_shrunk, "2DGS structure split did not shrink in-plane scales");
    }

    // 6c. 2DGS max-scale prune must ignore scale_2 (exp(2.0) > 0.5 while exp(-3.0) < 0.5).
    {
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        float sc[3] = {-3.0f, -3.0f, 2.0f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float op[1] = {2.0f}, dc[3] = {0.5f, 0.5f, 0.5f}, rest[45] = {};
        MetalRasterizer rast(ctx);
        rast.set_2dgs(true);
        GaussianScene gs{1, 0, 0.25f, xyz, sc, rot, op, dc, nullptr, 0, rest};
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        tr.resize_grad_buffers(1);
        DensityManager dm(ctx, rast, tr);
        const auto ev = dm.run_prune(0.0f, 0.5f);
        check(ev.count_after == 1u, "2DGS max-scale prune erroneously pruned based on ignored scale_2");
    }

    std::printf("  [PASS] Test 6 (2DGS planar densification)       long_axis=in-plane  struct=kz1  prune=ok\n");
}

// Helper for Test 7c: write an unpremultiplied RGBA8 PNG via ImageIO.
void write_test_png_rgba(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
    CFDataRef raw = CFDataCreate(kCFAllocatorDefault, rgba, CFIndex(size_t(w) * h * 4u));
    CGDataProviderRef prov = CGDataProviderCreateWithCFData(raw);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGImageRef img = CGImageCreate(w, h, 8, 32, size_t(w) * 4u, cs,
                                   static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaLast),
                                   prov, nullptr, false, kCGRenderingIntentDefault);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    check(img && dst, "ImageIO test PNG setup failed");
    CGImageDestinationAddImage(dst, img, nullptr);
    check(CGImageDestinationFinalize(dst), "ImageIO test PNG finalize failed");
    CFRelease(dst);
    CGImageRelease(img);
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(prov);
    CFRelease(raw);
}

// --- Test 7: PlayCanvas SOG v3 round-trip (bundled & unbundled), over-unity/4-band, v2 read, P=0/1 ---
void test_7_sog_v3_roundtrip_and_v2_read(MetalContext& ctx) {
    // 7a. Bundled .sog v3 round-trip (P = 2048, SH deg 3, model = "antialiased").
    double psnr_a = 0.0;
    {
        const uint32_t P = 2048, W = 96, H = 72;
        std::mt19937 rng(807);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::uniform_real_distribution<float> shd(-0.08f, 0.08f);
        std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P), dc(P * 3), rest(P * 45);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3*i+0] = 0.8f * ud(rng); xyz[3*i+1] = 0.8f * ud(rng); xyz[3*i+2] = 0.4f * ud(rng);
            sc[3*i+0] = std::log(0.06f + 0.04f * std::fabs(ud(rng)));
            sc[3*i+1] = std::log(0.06f + 0.04f * std::fabs(ud(rng)));
            sc[3*i+2] = std::log(0.05f + 0.03f * std::fabs(ud(rng)));
            float q0 = 0.7f + 0.3f * ud(rng), q1 = 0.5f * ud(rng), q2 = 0.5f * ud(rng), q3 = 0.5f * ud(rng);
            float n = std::sqrt(q0*q0 + q1*q1 + q2*q2 + q3*q3);
            rot[4*i+0] = q0/n; rot[4*i+1] = q1/n; rot[4*i+2] = q2/n; rot[4*i+3] = q3/n;
            op[i] = 0.5f + 2.0f * std::fabs(ud(rng));
            dc[3*i+0] = 1.2f * ud(rng); dc[3*i+1] = 1.2f * ud(rng); dc[3*i+2] = 1.2f * ud(rng);
            for (int k = 0; k < 45; ++k) rest[45*i+k] = shd(rng);
        }
        CameraParams cam = make_lookat_cam({0.0f, 0.0f, -2.5f}, 0.55f);
        MetalRasterizer r_ref(ctx);
        r_ref.set_filter_2d_var(0.1f);
        GaussianScene gs_ref{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        r_ref.upload_gaussians(gs_ref);
        std::vector<float> ref_img;
        r_ref.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, ref_img);

        MetalTrainer tr(ctx, r_ref);
        const std::string sog_p = "/tmp/igs_w8_7a.sog";
        tr.export_sog(sog_p);

        const int uz_rc = std::system(("unzip -t " + sog_p + " >/dev/null 2>&1").c_str());
        check(uz_rc == 0, "unzip -t failed on exported .sog v3 archive");
        // Check meta.json reports version 3 and model "antialiased".
        const int meta_rc = std::system(
            ("unzip -p " + sog_p + " meta.json | grep -q '\"version\":3' && "
             "unzip -p " + sog_p + " meta.json | grep -q '\"antialiased\"'").c_str());
        check(meta_rc == 0, "exported .sog meta.json missing version 3 or model=antialiased");

        OwnedGaussianData loaded;
        load_sog(sog_p, loaded);
        check(loaded.count == P && loaded.sh_degree == 3u && loaded.model == "antialiased",
              "loaded bundled .sog v3 metadata mismatch");

        MetalRasterizer r_tst(ctx);
        r_tst.set_filter_2d_var(0.1f);
        GaussianScene gs_tst{loaded.count, loaded.sh_degree, 0.25f,
                             loaded.means3D.data(), loaded.scales_raw.data(), loaded.rotations.data(),
                             loaded.opacities.data(), loaded.sh_dc.data(), nullptr, 0, loaded.sh_rest_f.data()};
        r_tst.upload_gaussians(gs_tst);
        std::vector<float> tst_img;
        r_tst.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, tst_img);
        double mse = 0.0;
        for (size_t i = 0; i < ref_img.size(); ++i) {
            const double d = double(ref_img[i]) - double(tst_img[i]);
            mse += d * d;
        }
        mse /= double(ref_img.size());
        psnr_a = (mse > 0.0) ? (-10.0 * std::log10(mse)) : 99.0;
        std::filesystem::remove(sog_p);
        check(psnr_a > 38.0, "bundled SOG v3 round-trip PSNR below 38 dB");
    }

    // 7b. Unbundled SOG v3 directory (P = 64, 2DGS model = "2dgs").
    double psnr_b = 0.0;
    {
        const uint32_t P = 64, W = 64, H = 48;
        std::mt19937 rng(808);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P, 2.0f), dc(P * 3), rest(P * 45, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3*i+0] = ud(rng); xyz[3*i+1] = ud(rng); xyz[3*i+2] = 0.3f * ud(rng);
            sc[3*i+0] = std::log(0.14f); sc[3*i+1] = std::log(0.11f); sc[3*i+2] = std::log(0.09f);
            float q0 = 0.8f, q1 = 0.3f * ud(rng), q2 = 0.3f * ud(rng), q3 = 0.3f * ud(rng);
            float n = std::sqrt(q0*q0 + q1*q1 + q2*q2 + q3*q3);
            rot[4*i+0] = q0/n; rot[4*i+1] = q1/n; rot[4*i+2] = q2/n; rot[4*i+3] = q3/n;
            dc[3*i+0] = 0.5f + ud(rng); dc[3*i+1] = 0.3f + ud(rng); dc[3*i+2] = 0.2f + ud(rng);
            for (int k = 0; k < 45; ++k) rest[45*i+k] = 0.04f * ud(rng);
        }
        CameraParams cam = make_lookat_cam({0.0f, 0.0f, -2.2f}, 0.55f);
        MetalRasterizer r_2d(ctx);
        r_2d.set_2dgs(true);
        GaussianScene gs{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        r_2d.upload_gaussians(gs);
        std::vector<float> ref_img;
        r_2d.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, ref_img);

        const std::string dir = "/tmp/igs_w8_sog_dir";
        std::filesystem::remove_all(dir);
        MetalTrainer tr(ctx, r_2d);
        tr.export_sog(dir + "/meta.json");
#if IGS_HAVE_LIBWEBP
        const std::string iext = ".webp";
#else
        const std::string iext = ".png";
#endif
        for (const char* stem : {"means_l", "means_u", "scales", "quats", "sh0", "shN_centroids", "shN_labels"}) {
            check(std::filesystem::is_regular_file(dir + "/" + stem + iext),
                  "unbundled SOG v3 missing texture file");
        }

        OwnedGaussianData ld_dir, ld_meta;
        load_sog(dir, ld_dir);
        load_sog(dir + "/meta.json", ld_meta);
        check(ld_dir.count == P && ld_meta.count == P &&
              ld_dir.model == "2dgs" && ld_meta.model == "2dgs",
              "unbundled SOG v3 dir/meta load mismatch");
        for (uint32_t i = 0; i < P; ++i) {
            check(ld_dir.scales_raw[3u * i + 2u] <= -12.0f, "SOG v3 2DGS scale_2 not planar");
        }

        MetalRasterizer r_3d(ctx);
        GaussianScene gs3{ld_dir.count, ld_dir.sh_degree, 0.25f,
                          ld_dir.means3D.data(), ld_dir.scales_raw.data(), ld_dir.rotations.data(),
                          ld_dir.opacities.data(), ld_dir.sh_dc.data(), nullptr, 0, ld_dir.sh_rest_f.data()};
        r_3d.upload_gaussians(gs3);
        std::vector<float> tst_img;
        r_3d.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, tst_img);
        double mse = 0.0;
        for (size_t i = 0; i < ref_img.size(); ++i) {
            const double d = double(ref_img[i]) - double(tst_img[i]);
            mse += d * d;
        }
        mse /= double(ref_img.size());
        psnr_b = (mse > 0.0) ? (-10.0 * std::log10(mse)) : 99.0;
        std::filesystem::remove_all(dir);
        check(psnr_b > 42.0, "unbundled SOG v3 2DGS round-trip PSNR below 42 dB");
    }

    // 7c. SOG v3 over-unity opacity + 4-band SH + SOG v2 smallest-three backward compatibility.
    {
        const std::string d3 = "/tmp/igs_w8_sog_v3ext";
        std::filesystem::remove_all(d3);
        std::filesystem::create_directories(d3);
        std::vector<uint8_t> ml(4 * 4 * 4, 0u), mu(4 * 4 * 4, 0u), sc(4 * 4 * 4, 0u),
                             qt(4 * 4 * 4, 128u), s0(4 * 4 * 4, 0u), lbl(4 * 4 * 4, 0u);
        qt[3] = 255u;
        s0[3] = 255u;  // over-unity opacity A = (255/204)^2 = 1.5625 -> clamped to 1.0 on load
        write_test_png_rgba(d3 + "/ml.png", 4, 4, ml.data());
        write_test_png_rgba(d3 + "/mu.png", 4, 4, mu.data());
        write_test_png_rgba(d3 + "/sc.png", 4, 4, sc.data());
        write_test_png_rgba(d3 + "/qt.png", 4, 4, qt.data());
        write_test_png_rgba(d3 + "/s0.png", 4, 4, s0.data());
        write_test_png_rgba(d3 + "/lb.png", 4, 4, lbl.data());
        // 4-band centroids: width = 64 * 24 = 1536, height = 1
        std::vector<uint8_t> cent(1536 * 1 * 4, 0u);
        for (int c = 0; c < 24; ++c) {
            cent[c * 4 + 0] = 10u; cent[c * 4 + 1] = 11u; cent[c * 4 + 2] = 12u; cent[c * 4 + 3] = 255u;
        }
        write_test_png_rgba(d3 + "/cn.png", 1536, 1, cent.data());
        auto make_cb = []() {
            std::string s = "[";
            for (int i = 0; i < 256; ++i) {
                if (i) s += ",";
                s += std::to_string(float(i) * 0.01f);
            }
            return s + "]";
        };
        {
            std::ofstream mf(d3 + "/meta.json");
            mf << "{\"version\":3,\"count\":1,\"opacity\":{\"max\":1.5625},"
               << "\"means\":{\"mins\":[0,0,0],\"maxs\":[1,1,1],\"files\":[\"ml.png\",\"mu.png\"]},"
               << "\"scales\":{\"codebook\":" << make_cb() << ",\"files\":[\"sc.png\"]},"
               << "\"quats\":{\"files\":[\"qt.png\"]},"
               << "\"sh0\":{\"codebook\":" << make_cb() << ",\"files\":[\"s0.png\"]},"
               << "\"shN\":{\"count\":1,\"bands\":4,\"codebook\":" << make_cb()
               << ",\"files\":[\"cn.png\",\"lb.png\"]}}";
        }
        OwnedGaussianData o3;
        load_sog(d3, o3);
        const float sig3 = 1.0f / (1.0f + std::exp(-o3.opacities[0]));
        check(o3.count == 1u && o3.sh_degree == 3u && sig3 > 0.9999f,
              "SOG v3 over-unity / 4-band decode failed");
        check(std::fabs(o3.sh_rest_f[0] - 0.10f) < 1e-4f &&
              std::fabs(o3.sh_rest_f[15] - 0.11f) < 1e-4f &&
              std::fabs(o3.sh_rest_f[30] - 0.12f) < 1e-4f,
              "SOG v3 4-band SH coefficient mapping failed");
        std::filesystem::remove_all(d3);

        // SOG v2 smallest-three quaternion (identity: max_comp=0 -> tag=252, rgb=128) + linear opacity.
        const std::string d2 = "/tmp/igs_w8_sog_v2";
        std::filesystem::remove_all(d2);
        std::filesystem::create_directories(d2);
        std::vector<uint8_t> qt2(4 * 4 * 4, 128u), s02(4 * 4 * 4, 0u);
        qt2[3] = 252u;
        s02[3] = 128u;  // linear ~0.502
        write_test_png_rgba(d2 + "/ml.png", 4, 4, ml.data());
        write_test_png_rgba(d2 + "/mu.png", 4, 4, mu.data());
        write_test_png_rgba(d2 + "/sc.png", 4, 4, sc.data());
        write_test_png_rgba(d2 + "/qt.png", 4, 4, qt2.data());
        write_test_png_rgba(d2 + "/s0.png", 4, 4, s02.data());
        {
            std::ofstream mf(d2 + "/meta.json");
            mf << "{\"version\":2,\"count\":1,"
               << "\"means\":{\"mins\":[0,0,0],\"maxs\":[1,1,1],\"files\":[\"ml.png\",\"mu.png\"]},"
               << "\"scales\":{\"codebook\":" << make_cb() << ",\"files\":[\"sc.png\"]},"
               << "\"quats\":{\"files\":[\"qt.png\"]},"
               << "\"sh0\":{\"codebook\":" << make_cb() << ",\"files\":[\"s0.png\"]}}";
        }
        OwnedGaussianData o2;
        load_sog(d2, o2);
        const float sig2 = 1.0f / (1.0f + std::exp(-o2.opacities[0]));
        check(o2.count == 1u && std::fabs(o2.rotations[0] - 1.0f) < 0.02f &&
              std::fabs(sig2 - 128.0f / 255.0f) < 0.01f,
              "SOG v2 backward-compatible decode failed");
        std::filesystem::remove_all(d2);
    }

    // 7d. Degenerate P = 1 (zero-span AABB) and P = 0 round-trip.
    {
        const std::string p1 = "/tmp/igs_w8_sog_p1.sog";
        const std::string p0 = "/tmp/igs_w8_sog_p0.sog";
        float xyz[3] = {1.5f, -2.0f, 0.25f}, sc[3] = {-1.0f, -1.0f, -1.0f},
              rot[4] = {1, 0, 0, 0}, op[1] = {1.0f}, dc[3] = {0.2f, 0.3f, 0.4f};
        ExportGaussianData d1{1, 0, xyz, sc, rot, op, dc, nullptr, ""};
        ExportGaussianData d0{};
        export_sog(p1, d1);
        export_sog(p0, d0);
        OwnedGaussianData o1, o0;
        load_sog(p1, o1);
        load_sog(p0, o0);
        check(o1.count == 1u && std::isfinite(o1.means3D[0]) && std::fabs(o1.means3D[0] - 1.5f) < 1e-4f,
              "SOG P=1 zero-span round-trip failed");
        check(o0.count == 0u, "SOG P=0 round-trip failed");
        std::filesystem::remove(p1);
        std::filesystem::remove(p0);
    }

    // 7e. Malformed SOG shN.count = 4294967295 must be rejected without 32-bit wraparound.
    {
        const std::string dm = "/tmp/igs_w8_sog_bad";
        std::filesystem::remove_all(dm);
        std::filesystem::create_directories(dm);
        std::vector<uint8_t> img4(4 * 4 * 4, 0u);
        img4[3] = 255u;
        std::vector<uint8_t> lbl(4 * 4 * 4, 0u);
        lbl[0] = 64u; lbl[3] = 255u;  // label 64 on a 1-row palette
        std::vector<uint8_t> cent(192 * 1 * 4, 0u);
        write_test_png_rgba(dm + "/ml.png", 4, 4, img4.data());
        write_test_png_rgba(dm + "/mu.png", 4, 4, img4.data());
        write_test_png_rgba(dm + "/sc.png", 4, 4, img4.data());
        write_test_png_rgba(dm + "/qt.png", 4, 4, img4.data());
        write_test_png_rgba(dm + "/s0.png", 4, 4, img4.data());
        write_test_png_rgba(dm + "/lb.png", 4, 4, lbl.data());
        write_test_png_rgba(dm + "/cn.png", 192, 1, cent.data());
        std::string cb = "[";
        for (int i = 0; i < 256; ++i) { if (i) cb += ","; cb += "0"; }
        cb += "]";
        {
            std::ofstream mf(dm + "/meta.json");
            mf << "{\"version\":3,\"count\":1,"
               << "\"means\":{\"mins\":[0,0,0],\"maxs\":[1,1,1],\"files\":[\"ml.png\",\"mu.png\"]},"
               << "\"scales\":{\"codebook\":" << cb << ",\"files\":[\"sc.png\"]},"
               << "\"quats\":{\"files\":[\"qt.png\"]},"
               << "\"sh0\":{\"codebook\":" << cb << ",\"files\":[\"s0.png\"]},"
               << "\"shN\":{\"count\":4294967295,\"bands\":1,\"codebook\":" << cb
               << ",\"files\":[\"cn.png\",\"lb.png\"]}}";
        }
        OwnedGaussianData bad;
        bool threw = false;
        try { load_sog(dm, bad); } catch (const std::runtime_error&) { threw = true; }
        std::filesystem::remove_all(dm);
        check(threw, "malformed SOG shN.count=4294967295 was not rejected");
    }

    std::printf("  [PASS] Test 7 (SOG v3 bundled/dir + v2 + P=0/1) psnr_3d=%.2f dB  psnr_2d=%.2f dB  v2/4band=OK\n",
                psnr_a, psnr_b);
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("InstantGS Metal 4.1 Wave 8 Test Suite on %s\n\n", ctx.device_name().c_str());
        test_1_bilagrid_fd_and_vignetting(ctx);
        test_2_2dgs_and_normal_consistency_fd(ctx);
        test_3_tsdf_mesh_and_usdz(ctx);
        test_4_temporal_gbuffer_motion(ctx);
        test_5_2dgs_export_parity(ctx);
        test_6_2dgs_planar_densification(ctx);
        test_7_sog_v3_roundtrip_and_v2_read(ctx);
        std::printf("\nALL WAVE 8 TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
