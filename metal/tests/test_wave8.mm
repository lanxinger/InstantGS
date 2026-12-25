#import <Metal/Metal.h>

#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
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

// --- Test 2: 2DGS (scales.z grad == 0) + Depth-Normal Consistency FD ---
void test_2_2dgs_and_normal_consistency_fd(MetalContext& ctx) {
    const uint32_t P = 6, W = 32, H = 24;
    std::mt19937 rng(802);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
    std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P, 1.5f), dc(P * 3, 0.2f), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3*i+0] = ud(rng); xyz[3*i+1] = ud(rng); xyz[3*i+2] = 0.2f * ud(rng);
        sc[3*i+0] = std::log(0.28f); sc[3*i+1] = std::log(0.24f); sc[3*i+2] = std::log(0.15f);
        rot[4*i+0] = 0.9f; rot[4*i+1] = 0.15f * ud(rng); rot[4*i+2] = 0.15f * ud(rng); rot[4*i+3] = 0.15f * ud(rng);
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
    std::printf("  [PASS] Test 3 (TSDF + OBJ/GLB/USDZ + usdchecker) sph_err=%.4f  gpu_mesh=%zuV/%zuF  usdchecker=OK\n",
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
    std::printf("  [PASS] Test 4 (Temporal G-buffer motion)        mx=%.2f (exp %.2f)  my=%.2f  z_ndc=%.4f\n",
                mx, expect_mx, my, dep[p]);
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
        std::printf("\nALL WAVE 8 TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
