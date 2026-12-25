#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "metal/cli/colmap_loader.h"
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

CameraParams make_lookat_cam(std::array<float, 3> pos, std::array<float, 3> target = {0, 0, 0}, float tan_fov = 0.55f) {
    auto norm3 = [](std::array<float, 3> v) {
        const float n = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        return std::array<float, 3>{v[0]/n, v[1]/n, v[2]/n};
    };
    auto cross3 = [](std::array<float, 3> a, std::array<float, 3> b) {
        return std::array<float, 3>{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
    };
    const std::array<float, 3> fwd = norm3({target[0]-pos[0], target[1]-pos[1], target[2]-pos[2]});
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

std::vector<uint8_t> decode_jpeg_rgb(const std::vector<uint8_t>& jpeg_bytes, uint32_t& out_w, uint32_t& out_h) {
    @autoreleasepool {
        NSData* data = [NSData dataWithBytes:jpeg_bytes.data() length:jpeg_bytes.size()];
        CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
        check(src != nullptr, "Failed creating CGImageSource from UV atlas JPEG");
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        check(img != nullptr, "Failed decoding UV atlas JPEG");
        out_w = static_cast<uint32_t>(CGImageGetWidth(img));
        out_h = static_cast<uint32_t>(CGImageGetHeight(img));
        std::vector<uint8_t> rgba(size_t(out_w) * out_h * 4u, 0u);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(
            rgba.data(), out_w, out_h, 8, size_t(out_w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast));
        CGContextDrawImage(cg, CGRectMake(0, 0, out_w, out_h), img);
        CGContextRelease(cg);
        CGColorSpaceRelease(cs);
        CGImageRelease(img);
        std::vector<uint8_t> rgb(size_t(out_w) * out_h * 3u);
        for (size_t i = 0; i < size_t(out_w) * out_h; ++i) {
            rgb[3u * i + 0u] = rgba[4u * i + 0u];
            rgb[3u * i + 1u] = rgba[4u * i + 1u];
            rgb[3u * i + 2u] = rgba[4u * i + 2u];
        }
        return rgb;
    }
}

// --- Test 1: Multi-view photo-projected UV texture baking & occlusion visibility ---
void test_1_photo_projected_uv_baking(MetalContext& ctx) {
    TriangleMesh mesh;
    // Front quad at z=0 (faces 0, 1), facing +Z.
    mesh.positions = {
        {-1.0f, -1.0f,  0.0f}, { 1.0f, -1.0f,  0.0f}, { 1.0f,  1.0f,  0.0f}, {-1.0f,  1.0f,  0.0f},
        // Occluded back quad at z=-0.6 (faces 2, 3), also facing +Z (occluded from front cam)
        {-0.8f, -0.8f, -0.6f}, { 0.8f, -0.8f, -0.6f}, { 0.8f,  0.8f, -0.6f}, {-0.8f,  0.8f, -0.6f},
    };
    mesh.normals.assign(8, {0.0f, 0.0f, 1.0f});
    mesh.colors.assign(8, {0.5f, 0.5f, 0.5f});  // neutral grey vertex fallback
    mesh.faces = {{0, 1, 2}, {0, 2, 3}, {4, 5, 6}, {4, 6, 7}};

    const uint32_t W = 256, H = 256;
    const CameraParams cam_front = make_lookat_cam({0.0f, 0.0f, 2.5f}, {0.0f, 0.0f, 0.0f}, 0.55f);
    // Sharp checkerboard image on front view (white/red high-contrast squares).
    std::vector<uint8_t> img_front(size_t(W) * H * 3u, 0u);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const bool white = (((x / 16u) + (y / 16u)) & 1u) == 0u;
            const size_t p = size_t(y) * W + x;
            img_front[p] = 255u;
            img_front[W * H + p] = white ? 255u : 20u;
            img_front[2u * W * H + p] = white ? 255u : 20u;
        }
    }

    // Back-side angled view that sees only the back quad? Actually place back quad facing -Z?
    // Wait: back quad faces +Z, so place a camera between front and back? No, give it a grazing side-front view
    // that misses z=0? Easier: make back quad face -Z (facing a back camera) AND front quad face +Z (occluding it from front)!
    // Wait: we want to prove front camera does NOT project checkerboard onto occluded back quad!
    // So keep back quad facing +Z (so its normal points toward cam_front, meaning ONLY hardware depth test rejects it!).
    // Give the back quad NO unoccluded photo view — it must fall back to neutral grey (0.5, 0.5, 0.5),
    // NOT receive the front checkerboard's bright red/white pixels!
    PhotoBakeView pv{};
    pv.cam = cam_front;
    pv.width = W;
    pv.height = H;
    pv.rgb_chw_u8 = img_front.data();

    bake_mesh_uv_atlas_multiview(ctx, mesh, {pv}, 256u);
    check(!mesh.texture_encoded.empty(), "Photo-baked atlas JPEG must be non-empty");

    uint32_t aw = 0, ah = 0;
    const auto atlas_rgb = decode_jpeg_rgb(mesh.texture_encoded, aw, ah);
    check(aw == 256u && ah == 256u, "Atlas resolution mismatch");

    auto sample_tri_stats = [&](size_t fi, double& out_luma_var, double& out_mean_rg_diff) {
        // Compute centroid/grid samples inside face fi's UV island.
        const auto& u0 = mesh.uvs[fi * 3u + 0u];
        const auto& u1 = mesh.uvs[fi * 3u + 1u];
        const auto& u2 = mesh.uvs[fi * 3u + 2u];
        double sum_l = 0.0, sum_l2 = 0.0, sum_rg = 0.0;
        int cnt = 0;
        for (int i = 1; i <= 12; ++i) {
            for (int j = 1; j <= 12 - i; ++j) {
                const float b0 = float(i) / 14.0f;
                const float b1 = float(j) / 14.0f;
                const float b2 = 1.0f - b0 - b1;
                if (b2 <= 0.05f) continue;
                const float u = b0 * u0[0] + b1 * u1[0] + b2 * u2[0];
                const float v_top = 1.0f - (b0 * u0[1] + b1 * u1[1] + b2 * u2[1]);
                const uint32_t px = std::min(aw - 1u, static_cast<uint32_t>(std::floor(u * float(aw))));
                const uint32_t py = std::min(ah - 1u, static_cast<uint32_t>(std::floor(v_top * float(ah))));
                const size_t idx = (size_t(py) * aw + px) * 3u;
                const double r = double(atlas_rgb[idx + 0]) / 255.0;
                const double g = double(atlas_rgb[idx + 1]) / 255.0;
                const double b = double(atlas_rgb[idx + 2]) / 255.0;
                const double l = 0.299 * r + 0.587 * g + 0.114 * b;
                sum_l += l; sum_l2 += l * l; sum_rg += std::fabs(r - g);
                ++cnt;
            }
        }
        check(cnt > 10, "Too few atlas samples inside triangle island");
        const double mean_l = sum_l / double(cnt);
        out_luma_var = std::max(0.0, sum_l2 / double(cnt) - mean_l * mean_l);
        out_mean_rg_diff = sum_rg / double(cnt);
    };

    double front_var = 0.0, front_rg = 0.0, back_var = 0.0, back_rg = 0.0;
    sample_tri_stats(0u, front_var, front_rg);
    sample_tri_stats(2u, back_var, back_rg);
    std::printf("[Test 1] Photo UV bake: front(var=%.4f, rg=%.3f)  occluded_back(var=%.4f, rg=%.3f)\n",
                front_var, front_rg, back_var, back_rg);
    check(front_var > 0.05 && front_rg > 0.20, "Front plane must preserve sharp red/white checkerboard");
    check(back_var < 0.005 && back_rg < 0.05, "Occluded back plane must NOT receive front checkerboard");

    const std::string dir = "/tmp/igs_w11_mesh_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string usdz_p = dir + "/planes.usdz";
    const std::string glb_p = dir + "/planes.glb";
    export_mesh_usdz(usdz_p, mesh);
    export_mesh_glb(glb_p, mesh);
    if (std::filesystem::exists("/usr/bin/usdchecker")) {
        const std::string cmd = "/usr/bin/usdchecker \"" + usdz_p + "\" > /dev/null 2>&1";
        check(std::system(cmd.c_str()) == 0, "usdchecker failed on photo-baked USDZ");
    }
    std::filesystem::remove_all(dir);
}

// --- Test 2: 2DGS Depth-Distortion Loss FD + Mask Zero-Leakage + 2-Layer Collapse ---
void test_2_depth_distortion_loss(MetalContext& ctx) {
    const uint32_t W = 32, H = 32;
    const uint32_t P = 6u;
    const CameraParams cam = make_lookat_cam({0.0f, 0.0f, 4.0f}, {0.0f, 0.0f, 0.0f}, 0.55f);
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};

    std::vector<float> means = {
        -0.12f,  0.05f,  0.6f,
         0.10f, -0.06f,  0.1f,
         0.02f,  0.08f, -0.5f,
        -0.08f, -0.10f, -0.9f,
         0.20f,  0.12f,  0.3f,
        -0.18f, -0.02f, -0.2f,
    };
    std::vector<float> scales(P * 3u, std::log(0.45f));
    for (uint32_t i = 0; i < P; ++i) scales[3u * i + 2u] = -12.0f;
    std::vector<float> rots = {
        0.98f, 0.1f, 0.1f, 0.1f,
        0.96f, -0.15f, 0.2f, 0.05f,
        0.97f, 0.12f, -0.15f, 0.1f,
        0.95f, -0.1f, -0.2f, 0.15f,
        0.99f, 0.05f, 0.1f, -0.05f,
        0.97f, 0.15f, 0.05f, 0.15f,
    };
    std::vector<float> ops = {0.3f, 0.5f, 0.2f, 0.6f, 0.1f, 0.4f};
    std::vector<float> dc(P * 3u, 0.0f);

    MetalRasterizer rast(ctx);
    rast.set_2dgs(true);
    auto upload = [&](const std::vector<float>& m, const std::vector<float>& s,
                      const std::vector<float>& r, const std::vector<float>& o) {
        GaussianScene gs{};
        gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
        gs.means3D = m.data(); gs.scales_raw = s.data();
        gs.rotations = r.data(); gs.opacities = o.data(); gs.sh_dc = dc.data();
        rast.upload_gaussians(gs);
    };

    const float distort_w = 1.0f / float(W * H);
    MetalBuffer pred_chw, pred_d, pred_n, dL_dpix, dL_dd, dL_dn, proj_g, gd_p, gn_p;
    MetalBuffer gm, gs_b, gr, go, gdc, grst;
    const size_t px = size_t(W) * H;
    dL_dpix = ctx.make_buffer(px * 3u * sizeof(float));
    dL_dd   = ctx.make_buffer(px * sizeof(float));
    dL_dn   = ctx.make_buffer(px * 3u * sizeof(float));
    std::memset(dL_dpix.data(), 0, px * 3u * sizeof(float));
    std::memset(dL_dd.data(), 0, px * sizeof(float));
    std::memset(dL_dn.data(), 0, px * 3u * sizeof(float));

    auto eval_dist_loss = [&](const std::vector<float>& m, const std::vector<float>& s,
                              const std::vector<float>& r, const std::vector<float>& o,
                              const MetalBuffer* mask_buf) -> double {
        upload(m, s, r, o);
        rast.forward_training_prepare(cam, W, H, 1.0f, pred_chw, nullptr, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_compute_projected_normals(enc, cam, W, H, 1.0f);
        rast.encode_forward_training_render_depth_normal(enc, W, H, bg, pred_chw, pred_d, pred_n);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        const float* dm = rast.dist_meta_buf().data_as<float>();
        const float* ft = rast.final_T_buf().data_as<float>();
        const uint8_t* mp = mask_buf ? mask_buf->data_as<uint8_t>() : nullptr;
        double sum = 0.0;
        for (size_t i = 0; i < px; ++i) {
            if (mp && mp[i] <= 127u) continue;
            const double w_acc = 1.0 - double(ft[i]);
            sum += 2.0 * w_acc * double(dm[2u * i + 1u]);
        }
        return sum * double(distort_w);
    };

    // Analytical gradients.
    (void)eval_dist_loss(means, scales, rots, ops, nullptr);
    {
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render_depth_normal(enc, W, H, bg, dL_dpix, dL_dd, pred_d, dL_dn,
                                                  proj_g, gd_p, gn_p, false, distort_w, nullptr);
        rast.encode_backward_preprocess(enc, cam, W, H, 1.0f, proj_g, gm, gs_b, gr, go, gdc, grst, &gd_p);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    }
    std::vector<double> ag_m(gm.data_as<float>(), gm.data_as<float>() + P * 3u);
    std::vector<double> ag_s(gs_b.data_as<float>(), gs_b.data_as<float>() + P * 3u);
    std::vector<double> ag_r(gr.data_as<float>(), gr.data_as<float>() + P * 4u);
    std::vector<double> ag_o(go.data_as<float>(), go.data_as<float>() + P);

    auto fd_vec = [&](std::vector<float>& param, float eps) {
        std::vector<double> g(param.size(), 0.0);
        for (size_t i = 0; i < param.size(); ++i) {
            const float orig = param[i];
            param[i] = orig + eps;
            const double lp = eval_dist_loss(means, scales, rots, ops, nullptr);
            param[i] = orig - eps;
            const double lm = eval_dist_loss(means, scales, rots, ops, nullptr);
            param[i] = orig;
            g[i] = (lp - lm) / (2.0 * double(eps));
        }
        return g;
    };
    const auto fg_m = fd_vec(means, 1.0e-3f);
    const auto fg_s = fd_vec(scales, 1.0e-3f);
    const auto fg_r = fd_vec(rots, 1.0e-3f);
    const auto fg_o = fd_vec(ops, 1.0e-3f);
    const double cm = cosine_sim(ag_m, fg_m);
    const double cs = cosine_sim(ag_s, fg_s);
    const double cr = cosine_sim(ag_r, fg_r);
    const double co = cosine_sim(ag_o, fg_o);
    std::printf("[Test 2] Depth-distortion FD cos: means=%.5f  scales=%.5f  rots=%.5f  ops=%.5f\n",
                cm, cs, cr, co);
    check(cm > 0.998 && cs > 0.998 && cr > 0.998 && co > 0.998,
          "Depth-distortion analytical gradients must match finite differences");

    // Zero-mask leakage check.
    MetalBuffer zero_mask = ctx.make_buffer(px);
    std::memset(zero_mask.data(), 0, px);
    (void)eval_dist_loss(means, scales, rots, ops, &zero_mask);
    {
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render_depth_normal(enc, W, H, bg, dL_dpix, dL_dd, pred_d, dL_dn,
                                                  proj_g, gd_p, gn_p, false, distort_w, &zero_mask);
        rast.encode_backward_preprocess(enc, cam, W, H, 1.0f, proj_g, gm, gs_b, gr, go, gdc, grst, &gd_p);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    }
    double max_leak = 0.0;
    for (uint32_t i = 0; i < P * 3u; ++i) max_leak = std::max(max_leak, double(std::fabs(gm.data_as<float>()[i])));
    for (uint32_t i = 0; i < P; ++i) max_leak = std::max(max_leak, double(std::fabs(go.data_as<float>()[i])));
    check(max_leak == 0.0, "Masked pixels must produce zero depth-distortion gradient");

    // Non-multiple-of-16 masked edge-tile safety check (catches unguarded mask_u8[pix] OOB reads).
    {
        const uint32_t Wo = 21u, Ho = 19u;
        const size_t pxo = size_t(Wo) * Ho;
        const CameraParams camo = cam;
        MetalBuffer po_chw, po_d, po_n;
        MetalBuffer dlo_pix = ctx.make_buffer(pxo * 3u * sizeof(float));
        MetalBuffer dlo_d   = ctx.make_buffer(pxo * sizeof(float));
        MetalBuffer dlo_n   = ctx.make_buffer(pxo * 3u * sizeof(float));
        MetalBuffer mask_o  = ctx.make_buffer(pxo);
        std::memset(dlo_pix.data(), 0, pxo * 3u * sizeof(float));
        std::memset(dlo_d.data(), 0, pxo * sizeof(float));
        std::memset(dlo_n.data(), 0, pxo * 3u * sizeof(float));
        std::memset(mask_o.data(), 0, pxo);
        upload(means, scales, rots, ops);
        rast.forward_training_prepare(camo, Wo, Ho, 1.0f, po_chw, nullptr, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_compute_projected_normals(enc, camo, Wo, Ho, 1.0f);
        rast.encode_forward_training_render_depth_normal(enc, Wo, Ho, bg, po_chw, po_d, po_n);
        rast.encode_backward_render_depth_normal(enc, Wo, Ho, bg, dlo_pix, dlo_d, po_d, dlo_n,
                                                  proj_g, gd_p, gn_p, false, distort_w, &mask_o);
        rast.encode_backward_preprocess(enc, camo, Wo, Ho, 1.0f, proj_g, gm, gs_b, gr, go, gdc, grst, &gd_p);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        double odd_leak = 0.0;
        for (uint32_t i = 0; i < P * 3u; ++i) odd_leak = std::max(odd_leak, double(std::fabs(gm.data_as<float>()[i])));
        for (uint32_t i = 0; i < P; ++i) odd_leak = std::max(odd_leak, double(std::fabs(go.data_as<float>()[i])));
        check(odd_leak == 0.0, "Non-multiple-of-16 masked edge tiles must produce zero distortion gradient");
    }

    // 2-layer depth collapse optimization check.
    std::vector<float> m2 = {0.0f, 0.0f, 0.8f, 0.0f, 0.0f, -0.8f};
    std::vector<float> s2 = {std::log(0.6f), std::log(0.6f), -12.0f, std::log(0.6f), std::log(0.6f), -12.0f};
    std::vector<float> r2 = {1, 0, 0, 0, 1, 0, 0, 0};
    std::vector<float> o2 = {0.4f, 0.4f};
    std::vector<float> dc2(6, 0.5f);
    GaussianScene gs2{};
    gs2.count = 2u; gs2.sh_degree = 0u; gs2.compact_box_mult = 0.25f;
    gs2.means3D = m2.data(); gs2.scales_raw = s2.data(); gs2.rotations = r2.data();
    gs2.opacities = o2.data(); gs2.sh_dc = dc2.data();
    rast.upload_gaussians(gs2);
    MetalTrainer trainer(ctx, rast);
    trainer.reset_optimizer();
    const float z_gap_init = std::fabs(rast.means3D_buf().data_as<float>()[2] - rast.means3D_buf().data_as<float>()[5]);
    MetalBuffer target_u8 = ctx.make_buffer(px * 3u);
    std::memset(target_u8.data(), 160, px * 3u);
    LossConfig lc{}; lc.lambda_l1 = 0.0f; lc.lambda_dssim = 0.0f;
    AdamConfig ac{}; ac.lr_xyz = 0.04f; ac.lr_scales = 0.0f; ac.lr_rotations = 0.0f; ac.lr_opacities = 0.0f;
    BatchOptions bo{}; bo.lambda_distort = 4.0f;
    for (int it = 0; it < 40; ++it) {
        trainer.train_batch_step_ex({cam}, {&target_u8}, {W}, {H}, bg, lc, ac, bo);
    }
    const float z_gap_final = std::fabs(rast.means3D_buf().data_as<float>()[2] - rast.means3D_buf().data_as<float>()[5]);
    std::printf("[Test 2] 2-layer distortion collapse: z_gap %.3f -> %.3f (mask_leak=%.1e)\n",
                z_gap_init, z_gap_final, max_leak);
    check(z_gap_final < z_gap_init * 0.5f, "Depth-distortion regularization must collapse separated translucent layers");

    // Same-bucket inverted-order 1080p regression test (duplicate_with_keys_u32 tie).
    {
        const uint32_t Wf = 1920u, Hf = 1080u;
        const size_t pxf = size_t(Wf) * Hf;
        const CameraParams camf = make_lookat_cam({0.0f, 0.0f, 4.0f}, {0.0f, 0.0f, 0.0f}, 0.55f);
        std::vector<float> mf = {0.0f, 0.0f, -0.0004f, 0.0f, 0.0f, -0.0002f};
        std::vector<float> sf = {std::log(0.05f), std::log(0.05f), -12.0f, std::log(0.05f), std::log(0.05f), -12.0f};
        std::vector<float> rf = {1, 0, 0, 0, 1, 0, 0, 0};
        std::vector<float> of = {0.4f, 0.4f};
        std::vector<float> dcf(6, 0.0f);
        const float w_hi = 1.0f;

        MetalBuffer pf_chw, pf_d, pf_n;
        MetalBuffer dlf_pix = ctx.make_buffer(pxf * 3u * sizeof(float));
        MetalBuffer dlf_d   = ctx.make_buffer(pxf * sizeof(float));
        MetalBuffer dlf_n   = ctx.make_buffer(pxf * 3u * sizeof(float));
        std::memset(dlf_pix.data(), 0, pxf * 3u * sizeof(float));
        std::memset(dlf_d.data(), 0, pxf * sizeof(float));
        std::memset(dlf_n.data(), 0, pxf * 3u * sizeof(float));

        auto upload_f = [&](const std::vector<float>& m) {
            GaussianScene gs{};
            gs.count = 2u; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
            gs.means3D = m.data(); gs.scales_raw = sf.data();
            gs.rotations = rf.data(); gs.opacities = of.data(); gs.sh_dc = dcf.data();
            rast.upload_gaussians(gs);
        };
        auto eval_f = [&](const std::vector<float>& m) -> double {
            upload_f(m);
            rast.forward_training_prepare(camf, Wf, Hf, 1.0f, pf_chw, nullptr, false);
            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            rast.encode_compute_projected_normals(enc, camf, Wf, Hf, 1.0f);
            rast.encode_forward_training_render_depth_normal(enc, Wf, Hf, bg, pf_chw, pf_d, pf_n);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
            const float* dm = rast.dist_meta_buf().data_as<float>();
            const float* ft = rast.final_T_buf().data_as<float>();
            double sum = 0.0;
            for (size_t i = 0; i < pxf; ++i) {
                const double w_acc = 1.0 - double(ft[i]);
                sum += 2.0 * w_acc * double(dm[2u * i + 1u]);
            }
            return sum * double(w_hi);
        };

        const double base_l = eval_f(mf);
        {
            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            rast.encode_backward_render_depth_normal(enc, Wf, Hf, bg, dlf_pix, dlf_d, pf_d, dlf_n,
                                                      proj_g, gd_p, gn_p, false, w_hi, nullptr);
            rast.encode_backward_preprocess(enc, camf, Wf, Hf, 1.0f, proj_g, gm, gs_b, gr, go, gdc, grst, &gd_p);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
        }
        const std::vector<double> ag_z = {double(gm.data_as<float>()[2]), double(gm.data_as<float>()[5])};
        const float eps_z = 2.0e-5f;
        std::vector<double> fg_z(2, 0.0);
        for (size_t k = 0; k < 2; ++k) {
            const size_t idx = (k == 0) ? 2 : 5;
            const float orig = mf[idx];
            mf[idx] = orig + eps_z;
            const double lp = eval_f(mf);
            mf[idx] = orig - eps_z;
            const double lm = eval_f(mf);
            mf[idx] = orig;
            fg_z[k] = (lp - lm) / (2.0 * double(eps_z));
        }
        const double cos_z = cosine_sim(ag_z, fg_z);
        std::printf("[Test 2] 1080p same-bucket tie: loss=%.3e  ag_z=(%.3e, %.3e)  fd_z=(%.3e, %.3e)  cos=%.5f\n",
                    base_l, ag_z[0], ag_z[1], fg_z[0], fg_z[1], cos_z);
        check(base_l > 0.0, "Same-bucket inverted-order distortion loss must be strictly positive");
        check(ag_z[0] < 0.0 && ag_z[1] > 0.0, "Same-bucket inverted-order gradients must collapse, not repel");
        check(cos_z > 0.999, "1080p same-bucket distortion z-gradients must match central FD");
    }
}

// --- Test 3: Gradient-weighted 3DGS-MCMC sampling ---
void test_3_grad_weighted_mcmc(MetalContext& ctx) {
    const uint32_t P = 400u;
    const uint32_t dead_n = 100u;
    std::vector<float> means(P * 3u, 0.0f), scales(P * 3u, -2.0f), rots(P * 4u, 0.0f), ops(P, 0.5f), dc(P * 3u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) rots[4u * i + 0] = 1.0f;
    // Mark first 100 as dead.
    for (uint32_t i = 0; i < dead_n; ++i) ops[i] = -10.0f;

    auto run_bias_check = [&](float grad_weight, bool zero_denom) -> double {
        MetalRasterizer rast(ctx);
        GaussianScene gs{};
        gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
        gs.means3D = means.data(); gs.scales_raw = scales.data();
        gs.rotations = rots.data(); gs.opacities = ops.data(); gs.sh_dc = dc.data();
        rast.upload_gaussians(gs);
        // Tag x-coord = group id (0 for low-grad [100..249], 1 for high-grad [250..399]).
        float* mp = rast.means3D_buf().data_as<float>();
        for (uint32_t i = dead_n; i < P; ++i) mp[3u * i + 0] = (i >= 250u) ? 1.0f : 0.0f;

        MetalTrainer trainer(ctx, rast);
        trainer.reset_optimizer();
        DensityManager dm(ctx, rast, trainer);
        dm.reset_stats();
        auto* ds = dm.densification_stats_buf().data_as<DensificationStats>();
        for (uint32_t i = dead_n; i < P; ++i) {
            ds[i].denom = zero_denom ? 0u : 10u;
            ds[i].grad_abs_accum = (i >= 250u) ? 10.0f : 1.0f;
            ds[i].max_screen_extent = 0.0f;
        }
        TrainConfig cfg{};
        cfg.use_mcmc = true;
        cfg.mcmc_cap = P;  // relocate only (no growth)
        cfg.mcmc_min_opacity = 0.005f;
        cfg.mcmc_grad_weight = grad_weight;
        dm.run_mcmc_step(cfg, 42u);

        int hi_cnt = 0;
        const float* out_m = rast.means3D_buf().data_as<float>();
        for (uint32_t i = 0; i < dead_n; ++i) {
            if (out_m[3u * i + 0] > 0.5f) ++hi_cnt;
        }
        return double(hi_cnt) / double(dead_n);
    };

    const double frac_gw = run_bias_check(1.0f, false);
    const double frac_unif = run_bias_check(0.0f, false);
    const double frac_zero = run_bias_check(1.0f, true);
    std::printf("[Test 3] MCMC high-grad parent share: gw=1.0 -> %.1f%%  gw=0.0 -> %.1f%%  denom=0 -> %.1f%%\n",
                100.0 * frac_gw, 100.0 * frac_unif, 100.0 * frac_zero);
    check(frac_gw > 0.70, "Gradient-weighted MCMC must strongly prefer high-grad parents");
    check(frac_unif > 0.30 && frac_unif < 0.70, "Unweighted MCMC must stay balanced");
    check(frac_zero > 0.30 && frac_zero < 0.70, "denom=0 fallback must stay balanced");
}

// --- Test 4: capture_to_splat.py Depth Anything V3 disparity .npy + pearson_disp load ---
void test_4_da3_disparity_loader(MetalContext& ctx) {
    const std::string py = std::filesystem::exists("build/venv/bin/python")
        ? "build/venv/bin/python"
        : "python3";
    const std::string dir = "/tmp/igs_w11_da3_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/images");

    const std::string script =
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "sys.path.insert(0, 'metal/scripts')\n"
        "import capture_to_splat as c2s\n"
        "root = Path('" + dir + "')\n"
        "for i in range(2):\n"
        "    arr = np.full((32, 48, 3), 100 + i * 40, dtype=np.uint8)\n"
        "    Image.fromarray(arr).save(root / 'images' / f'f_{i}.png')\n"
        "frames = [{'file_path': f'images/f_{i}.png', 'transform_matrix': np.eye(4).tolist()} for i in range(2)]\n"
        "(root / 'transforms.json').write_text(json.dumps({'w':48,'h':32,'fl_x':40.0,'fl_y':40.0,'cx':24.0,'cy':16.0,'frames':frames}))\n"
        "def mock_da3(items, out_d):\n"
        "    for stem, p in items:\n"
        "        yy = np.linspace(1.0, 5.0, 32, dtype=np.float32)[:, None]\n"
        "        d = np.broadcast_to(yy, (32, 48)).copy()\n"
        "        dst = out_d / f'{stem}.npy'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        np.save(dst, c2s.depth_to_disparity(d))\n"
        "dep_dir = c2s.generate_monocular_depths(root, root, mode='on', backend_fn=mock_da3)\n"
        "assert dep_dir is not None and len(list(dep_dir.rglob('*.npy'))) == 2\n"
        "arr = np.load(dep_dir / 'images' / 'f_0.npy')\n"
        "assert arr.dtype == np.float32 and arr.shape == (32, 48) and arr[0,0] > arr[-1,0] > 0.0\n";
    const std::string cmd = py + " -c \"" + script + "\"";
    check(std::system(cmd.c_str()) == 0, "capture_to_splat DA3 disparity generation failed");

    SceneLoadOptions opts{};
    opts.depths_dir = dir + "/_da3_depths";
    const auto scene = load_scene(ctx, dir, opts);
    check(scene.depth_view_count == 2u, "colmap_loader must ingest both DA3 .npy disparity maps");

    // Multi-camera duplicate-basename & cache-invalidation regression check.
    const std::string mdir = "/tmp/igs_w11_da3_multicam";
    std::filesystem::remove_all(mdir);
    std::filesystem::create_directories(mdir + "/cam1");
    std::filesystem::create_directories(mdir + "/cam2");
    const std::string mscript =
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "sys.path.insert(0, 'metal/scripts')\n"
        "import capture_to_splat as c2s\n"
        "root = Path('" + mdir + "')\n"
        "Image.fromarray(np.full((32, 48, 3), 50, dtype=np.uint8)).save(root / 'cam1' / '000.png')\n"
        "Image.fromarray(np.full((32, 48, 3), 200, dtype=np.uint8)).save(root / 'cam2' / '000.png')\n"
        "frames = [\n"
        "    {'file_path': 'cam1/000.png', 'transform_matrix': np.eye(4).tolist()},\n"
        "    {'file_path': 'cam2/000.png', 'transform_matrix': np.eye(4).tolist()},\n"
        "]\n"
        "(root / 'transforms.json').write_text(json.dumps({'w':48,'h':32,'fl_x':40.0,'fl_y':40.0,'cx':24.0,'cy':16.0,'frames':frames}))\n"
        "calls = []\n"
        "def mock_cam(items, out_d):\n"
        "    calls.append([k for k, _ in items])\n"
        "    for stem, p in items:\n"
        "        val = float(np.asarray(Image.open(p))[0, 0, 0]) / 100.0 + 1.0\n"
        "        dst = out_d / f'{stem}.npy'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        np.save(dst, np.full((32, 48), val, dtype=np.float32))\n"
        "dep_dir = c2s.generate_monocular_depths(root, root, mode='on', model_id='m1', backend_fn=mock_cam)\n"
        "assert len(calls) == 1 and sorted(calls[0]) == ['cam1/000', 'cam2/000'], calls\n"
        "v1 = float(np.load(dep_dir / 'cam1' / '000.npy')[0, 0])\n"
        "v2 = float(np.load(dep_dir / 'cam2' / '000.npy')[0, 0])\n"
        "assert abs(v1 - 1.5) < 1e-4 and abs(v2 - 3.0) < 1e-4, (v1, v2)\n"
        "# Identical source + config must reuse cache.\n"
        "c2s.generate_monocular_depths(root, root, mode='on', model_id='m1', backend_fn=mock_cam)\n"
        "assert len(calls) == 1, 'Expected cache reuse on unchanged frames'\n"
        "# Mutating one image must invalidate only that frame.\n"
        "Image.fromarray(np.full((32, 48, 3), 120, dtype=np.uint8)).save(root / 'cam1' / '000.png')\n"
        "c2s.generate_monocular_depths(root, root, mode='on', model_id='m1', backend_fn=mock_cam)\n"
        "assert len(calls) == 2 and calls[1] == ['cam1/000'], calls\n"
        "v1b = float(np.load(dep_dir / 'cam1' / '000.npy')[0, 0])\n"
        "assert abs(v1b - 2.2) < 1e-4, v1b\n"
        "# Changing model_id must invalidate all cached maps.\n"
        "c2s.generate_monocular_depths(root, root, mode='on', model_id='m2', backend_fn=mock_cam)\n"
        "assert len(calls) == 3 and sorted(calls[2]) == ['cam1/000', 'cam2/000'], calls\n";
    check(std::system((py + " -c \"" + mscript + "\"").c_str()) == 0,
          "capture_to_splat multi-cam & cache-invalidation check failed");

    SceneLoadOptions mopts{};
    mopts.depths_dir = mdir + "/_da3_depths";
    const auto mscene = load_scene(ctx, mdir, mopts);
    check(mscene.depth_view_count == 2u, "colmap_loader must ingest both multi-camera depth maps");
    float d0 = 0.0f, d1 = 0.0f;
    for (const auto& v : mscene.train_views) {
        if (v.depth_path.find("cam1/000.npy") != std::string::npos) d0 = v.depth_f32.data_as<float>()[0];
        if (v.depth_path.find("cam2/000.npy") != std::string::npos) d1 = v.depth_f32.data_as<float>()[0];
    }
    check(std::fabs(d0 - 2.2f) < 1e-3f && std::fabs(d1 - 3.0f) < 1e-3f,
          "Multi-camera views must receive their own distinct disparity maps");
    // Symlinked & external absolute path regression check.
    const std::string ext_dir = "/tmp/igs_w11_da3_ext";
    const std::string sym_dir = "/tmp/igs_w11_da3_sym";
    std::filesystem::remove_all(ext_dir);
    std::filesystem::remove_all(sym_dir);
    std::filesystem::create_directories(ext_dir + "/originals");
    std::filesystem::create_directories(ext_dir + "/extcam");
    std::filesystem::create_directories(sym_dir + "/images");
    const std::string sscript =
        "import json, os, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "sys.path.insert(0, 'metal/scripts')\n"
        "import capture_to_splat as c2s\n"
        "ext = Path('" + ext_dir + "')\n"
        "sym = Path('" + sym_dir + "')\n"
        "Image.fromarray(np.full((32, 48, 3), 80, dtype=np.uint8)).save(ext / 'originals' / '000.png')\n"
        "Image.fromarray(np.full((32, 48, 3), 180, dtype=np.uint8)).save(ext / 'extcam' / '000.png')\n"
        "os.symlink(ext / 'originals' / '000.png', sym / 'images' / '000.png')\n"
        "frames = [\n"
        "    {'file_path': 'images/000.png', 'transform_matrix': np.eye(4).tolist()},\n"
        "    {'file_path': str(ext / 'extcam' / '000.png'), 'transform_matrix': np.eye(4).tolist()},\n"
        "]\n"
        "(sym / 'transforms.json').write_text(json.dumps({'w':48,'h':32,'fl_x':40.0,'fl_y':40.0,'cx':24.0,'cy':16.0,'frames':frames}))\n"
        "def mock_sym(items, out_d):\n"
        "    keys = sorted(k for k, _ in items)\n"
        "    assert keys == ['extcam/000', 'images/000'], keys\n"
        "    for stem, p in items:\n"
        "        val = float(np.asarray(Image.open(p))[0, 0, 0]) / 100.0 + 1.0\n"
        "        dst = out_d / f'{stem}.npy'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        np.save(dst, np.full((32, 48), val, dtype=np.float32))\n"
        "dep_dir = c2s.generate_monocular_depths(sym, sym, mode='on', backend_fn=mock_sym)\n"
        "assert (dep_dir / 'images' / '000.npy').is_file()\n"
        "assert (dep_dir / 'extcam' / '000.npy').is_file()\n";
    check(std::system((py + " -c \"" + sscript + "\"").c_str()) == 0,
          "capture_to_splat symlinked/external frame key check failed");

    SceneLoadOptions sopts{};
    sopts.depths_dir = sym_dir + "/_da3_depths";
    const auto sscene = load_scene(ctx, sym_dir, sopts);
    check(sscene.depth_view_count == 2u, "colmap_loader must ingest both symlinked and external depth maps");
    float sd0 = 0.0f, sd1 = 0.0f;
    for (const auto& v : sscene.train_views) {
        if (v.depth_path.find("images/000.npy") != std::string::npos) sd0 = v.depth_f32.data_as<float>()[0];
        if (v.depth_path.find("extcam/000.npy") != std::string::npos) sd1 = v.depth_f32.data_as<float>()[0];
    }
    check(std::fabs(sd0 - 1.8f) < 1e-3f && std::fabs(sd1 - 2.8f) < 1e-3f,
          "Symlinked and external views must receive their own distinct disparity maps");

    // External colliding parent/filename paths (/take1/images/000.png vs /take2/images/000.png).
    const std::string col_dir = "/tmp/igs_w11_da3_col";
    const std::string col_ds  = "/tmp/igs_w11_da3_col_ds";
    std::filesystem::remove_all(col_dir);
    std::filesystem::remove_all(col_ds);
    std::filesystem::create_directories(col_dir + "/take1/images");
    std::filesystem::create_directories(col_dir + "/take2/images");
    std::filesystem::create_directories(col_ds);
    const std::string cscript =
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "sys.path.insert(0, 'metal/scripts')\n"
        "import capture_to_splat as c2s\n"
        "col = Path('" + col_dir + "')\n"
        "ds = Path('" + col_ds + "')\n"
        "p1 = col / 'take1' / 'images' / '000.png'\n"
        "p2 = col / 'take2' / 'images' / '000.png'\n"
        "Image.fromarray(np.full((32, 48, 3), 60, dtype=np.uint8)).save(p1)\n"
        "Image.fromarray(np.full((32, 48, 3), 190, dtype=np.uint8)).save(p2)\n"
        "frames = [\n"
        "    {'file_path': str(p1), 'transform_matrix': np.eye(4).tolist()},\n"
        "    {'file_path': str(p2), 'transform_matrix': np.eye(4).tolist()},\n"
        "]\n"
        "(ds / 'transforms.json').write_text(json.dumps({'w':48,'h':32,'fl_x':40.0,'fl_y':40.0,'cx':24.0,'cy':16.0,'frames':frames}))\n"
        "def mock_col(items, out_d):\n"
        "    assert len(items) == 2 and items[0][0] != items[1][0], items\n"
        "    for stem, p in items:\n"
        "        val = float(np.asarray(Image.open(p))[0, 0, 0]) / 100.0 + 1.0\n"
        "        dst = out_d / f'{stem}.npy'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        np.save(dst, np.full((32, 48), val, dtype=np.float32))\n"
        "dep_dir = c2s.generate_monocular_depths(ds, ds, mode='on', backend_fn=mock_col)\n"
        "mf = json.loads((dep_dir / '.da3_cache_manifest.json').read_text())\n"
        "assert len(mf['depth_map']) == 2\n";
    check(std::system((py + " -c \"" + cscript + "\"").c_str()) == 0,
          "capture_to_splat colliding external path check failed");

    SceneLoadOptions copts{};
    copts.depths_dir = col_ds + "/_da3_depths";
    const auto cscene = load_scene(ctx, col_ds, copts);
    check(cscene.depth_view_count == 2u, "colmap_loader must ingest both colliding external depth maps");
    float cd0 = 0.0f, cd1 = 0.0f;
    for (const auto& v : cscene.train_views) {
        if (v.image_path.find("take1/images/000.png") != std::string::npos) cd0 = v.depth_f32.data_as<float>()[0];
        if (v.image_path.find("take2/images/000.png") != std::string::npos) cd1 = v.depth_f32.data_as<float>()[0];
    }
    check(std::fabs(cd0 - 1.6f) < 1e-3f && std::fabs(cd1 - 2.9f) < 1e-3f,
          "Colliding external absolute views must receive their own distinct hash-resolved disparity maps");

    std::printf("[Test 4] DA3 mock disparity .npy -> colmap_loader ingested %zu views cleanly; multi-cam (%.2f, %.2f) + symlink/ext (%.2f, %.2f) + colliding (%.2f, %.2f) + cache invalidation OK\n",
                scene.depth_view_count, d0, d1, sd0, sd1, cd0, cd1);
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(mdir);
    std::filesystem::remove_all(ext_dir);
    std::filesystem::remove_all(sym_dir);
    std::filesystem::remove_all(col_dir);
    std::filesystem::remove_all(col_ds);
}

}  // namespace

int main() {
    @autoreleasepool {
        try {
            MetalContext ctx;
            std::printf("Running Wave 11 tests on %s\n", ctx.device_name().c_str());
            test_1_photo_projected_uv_baking(ctx);
            test_2_depth_distortion_loss(ctx);
            test_3_grad_weighted_mcmc(ctx);
            test_4_da3_disparity_loader(ctx);
            std::printf("ALL WAVE 11 TESTS PASSED\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "WAVE 11 TEST FAILURE: %s\n", e.what());
            return 1;
        }
    }
}
