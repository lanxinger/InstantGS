#include "metal/common/exporters.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace igs_metal;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

CameraParams make_cam(float z_eye, float tan_fov) {
    CameraParams c{};
    c.viewmatrix[0] = 1.0f; c.viewmatrix[5] = 1.0f; c.viewmatrix[10] = 1.0f;
    c.viewmatrix[14] = z_eye; c.viewmatrix[15] = 1.0f;
    c.campos[2] = -z_eye;
    c.tan_fovx = tan_fov;
    c.tan_fovy = tan_fov;
    return c;
}

void test_slice_fwd_bwd_parity(MetalContext& ctx) {
    std::printf("[1/2] Testing tile-list slicing (>512 splats/tile) forward & backward parity...\n");
    // Pack 1,600 overlapping translucent Gaussians inside a single 64x48 viewport so tiles exceed 512 splats (3-4 slices).
    const uint32_t P = 1600;
    const uint32_t W = 64, H = 48;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> xy(-0.55f, 0.55f);
    std::uniform_real_distribution<float> zd(-0.8f, 0.8f);
    std::uniform_real_distribution<float> sc(-2.2f, -1.3f);
    std::uniform_real_distribution<float> col(-0.9f, 0.9f);
    std::uniform_real_distribution<float> op(-2.8f, -1.6f);

    std::vector<float> means(P * 3u), scales(P * 3u), rots(P * 4u, 0.0f), ops(P), dc(P * 3u), rest(P * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        means[3u * i + 0u] = xy(rng);
        means[3u * i + 1u] = xy(rng);
        means[3u * i + 2u] = zd(rng);
        scales[3u * i + 0u] = sc(rng);
        scales[3u * i + 1u] = sc(rng);
        scales[3u * i + 2u] = sc(rng);
        rots[4u * i + 0u] = 1.0f;
        ops[i] = op(rng);
        dc[3u * i + 0u] = col(rng);
        dc[3u * i + 1u] = col(rng);
        dc[3u * i + 2u] = col(rng);
    }

    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0; gs.compact_box_mult = 1.0f;
    gs.means3D = means.data(); gs.scales_raw = scales.data(); gs.rotations = rots.data();
    gs.opacities = ops.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();

    const CameraParams cam = make_cam(2.5f, 0.6f);
    const std::array<float, 3> bg = {0.1f, 0.2f, 0.3f};
    const size_t N = size_t(W) * H * 3u;
    std::vector<float> target(N);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) target[i] = u01(rng);

    MetalBuffer targ_buf = ctx.make_buffer(N * sizeof(float));
    targ_buf.upload(ctx.mtl_device(), target.data(), N * sizeof(float));
    const LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f, true};

    auto run_mode = [&](bool sliced, bool indirect, std::vector<float>& out_img, std::vector<float>& out_grads, uint32_t& max_tile) {
        MetalRasterizer rast(ctx);
        rast.set_tile_slicing(sliced);
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        MetalBuffer dL = ctx.make_buffer(N * sizeof(float));
        MetalBuffer pg = ctx.make_buffer(size_t(P) * IGS_PROJ_GRAD_FIELDS * sizeof(float));
        if (indirect) {
            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            rast.encode_training_prepare_and_bin_indirect(enc, cam, W, H, 1.0f, tr.pred_buf());
            rast.encode_forward_training_render_indirect(enc, W, H, bg, tr.pred_buf());
            tr.encode_loss(enc, tr.pred_buf(), targ_buf, W, H, lc, dL);
            rast.encode_backward_render(enc, W, H, bg, dL, pg, true);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
        } else {
            rast.forward_training(cam, W, H, bg, 1.0f, tr.pred_buf());
            tr.compute_loss(tr.pred_buf(), targ_buf, W, H, lc, dL);
            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            rast.encode_backward_render(enc, W, H, bg, dL, pg, false);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
        }
        const uint32_t nt = ((W + 15u) / 16u) * ((H + 7u) / 8u);
        const auto* rng_p = rast.tile_ranges_buf().data_as<TileRange>();
        max_tile = 0u;
        for (uint32_t t = 0; t < nt; ++t) {
            max_tile = std::max(max_tile, rng_p[t].end > rng_p[t].start ? (rng_p[t].end - rng_p[t].start) : 0u);
        }
        out_img.assign(tr.pred_buf().data_as<float>(), tr.pred_buf().data_as<float>() + N);
        out_grads.assign(pg.data_as<float>(), pg.data_as<float>() + size_t(P) * IGS_PROJ_GRAD_FIELDS);
    };

    std::vector<float> img_ref, g_ref, img_sl, g_sl, img_ind, g_ind;
    uint32_t max_t_ref = 0, max_t_sl = 0, max_t_ind = 0;
    run_mode(false, false, img_ref, g_ref, max_t_ref);
    run_mode(true,  false, img_sl,  g_sl,  max_t_sl);
    run_mode(true,  true,  img_ind, g_ind, max_t_ind);
    check(max_t_ref > IGS_SLICE_LEN, "Test fixture must exceed IGS_SLICE_LEN (512); got " + std::to_string(max_t_ref));

    auto compare = [&](const char* label, const std::vector<float>& img, const std::vector<float>& g) {
        float max_img_err = 0.0f;
        for (size_t i = 0; i < N; ++i) max_img_err = std::max(max_img_err, std::fabs(img[i] - img_ref[i]));
        double dot = 0.0, n1 = 0.0, n2 = 0.0, err2 = 0.0;
        for (size_t i = 0; i < g.size(); ++i) {
            check(std::isfinite(g[i]), std::string(label) + " produced non-finite gradient");
            dot += double(g[i]) * double(g_ref[i]);
            n1 += double(g[i]) * double(g[i]);
            n2 += double(g_ref[i]) * double(g_ref[i]);
            const double d = double(g[i]) - double(g_ref[i]);
            err2 += d * d;
        }
        const double cos_sim = dot / std::max(1e-24, std::sqrt(n1 * n2));
        const double rel_l2 = std::sqrt(err2 / std::max(1e-24, n2));
        std::printf("  %-14s max_tile=%u  max_img_err=%.2e  grad_cos=%.6f  rel_l2=%.2e\n",
                    label, max_t_sl, max_img_err, cos_sim, rel_l2);
        check(max_img_err < 1.0e-4f, std::string(label) + " forward image mismatch: " + std::to_string(max_img_err));
        check(cos_sim > 0.9999, std::string(label) + " backward grad cosine too low: " + std::to_string(cos_sim));
        check(rel_l2 < 1.5e-2, std::string(label) + " backward grad rel_l2 too high: " + std::to_string(rel_l2));
    };
    compare("sync sliced", img_sl, g_sl);
    compare("ind  sliced", img_ind, g_ind);
    (void)max_t_ind;
}

void test_sliced_mixed_short_and_long(MetalContext& ctx) {
    std::printf("[2/2] Testing mixed short (<=512) + long (>512) tiles in same frame...\n");
    const uint32_t P = 900;
    const uint32_t W = 96, H = 48;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> u(-0.2f, 0.2f);
    std::vector<float> means(P * 3u), scales(P * 3u, -2.1f), rots(P * 4u, 0.0f), ops(P, -2.2f), dc(P * 3u, 0.4f), rest(P * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        // Cluster 850 splats on the left side (creates >512 straggler tiles) and 50 on the right (short tiles).
        const float cx = (i < 850u) ? -0.65f : 0.7f;
        means[3u * i + 0u] = cx + u(rng);
        means[3u * i + 1u] = u(rng);
        means[3u * i + 2u] = u(rng);
        rots[4u * i + 0u] = 1.0f;
    }
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0; gs.compact_box_mult = 1.0f;
    gs.means3D = means.data(); gs.scales_raw = scales.data(); gs.rotations = rots.data();
    gs.opacities = ops.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();

    const CameraParams cam = make_cam(2.5f, 0.6f);
    const size_t N = size_t(W) * H * 3u;
    MetalBuffer targ = ctx.make_buffer(N * sizeof(float));
    std::vector<float> tv(N, 0.5f);
    targ.upload(ctx.mtl_device(), tv.data(), N * sizeof(float));
    const LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f, false};

    auto run_one = [&](bool sliced, std::vector<float>& img, std::vector<float>& g) {
        MetalRasterizer rast(ctx);
        rast.set_tile_slicing(sliced);
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        MetalBuffer dL = ctx.make_buffer(N * sizeof(float));
        MetalBuffer pg = ctx.make_buffer(size_t(P) * IGS_PROJ_GRAD_FIELDS * sizeof(float));
        rast.forward_training(cam, W, H, {0,0,0}, 1.0f, tr.pred_buf());
        tr.compute_loss(tr.pred_buf(), targ, W, H, lc, dL);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render(enc, W, H, {0,0,0}, dL, pg, false);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        img.assign(tr.pred_buf().data_as<float>(), tr.pred_buf().data_as<float>() + N);
        g.assign(pg.data_as<float>(), pg.data_as<float>() + size_t(P) * IGS_PROJ_GRAD_FIELDS);
    };
    std::vector<float> ir, gr, is, gs_out;
    run_one(false, ir, gr);
    run_one(true, is, gs_out);
    float max_i = 0.0f;
    for (size_t i = 0; i < N; ++i) max_i = std::max(max_i, std::fabs(is[i] - ir[i]));
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < gr.size(); ++i) {
        dot += double(gs_out[i]) * double(gr[i]);
        n1 += double(gs_out[i]) * double(gs_out[i]);
        n2 += double(gr[i]) * double(gr[i]);
    }
    const double cos_sim = dot / std::max(1e-24, std::sqrt(n1 * n2));
    std::printf("  mixed tiles    max_img_err=%.2e  grad_cos=%.6f\n", max_i, cos_sim);
    check(max_i < 1e-4f && cos_sim > 0.9999, "Mixed short+long slice parity failed");
}

void test_slice_cap_overflow_straddle(MetalContext& ctx) {
    std::printf("[3/3] Testing slice_cap overflow straddle (no stale/OOB dispatches)...\n");
    const uint32_t P = 1600;
    const uint32_t W = 64, H = 48;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> xy(-0.55f, 0.55f);
    std::uniform_real_distribution<float> zd(-0.8f, 0.8f);
    std::uniform_real_distribution<float> sc(-2.2f, -1.3f);
    std::uniform_real_distribution<float> col(-0.9f, 0.9f);
    std::uniform_real_distribution<float> op(-2.8f, -1.6f);
    std::vector<float> means(P * 3u), scales(P * 3u), rots(P * 4u, 0.0f), ops(P), dc(P * 3u), rest(P * 45u, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        means[3u * i + 0u] = xy(rng);
        means[3u * i + 1u] = xy(rng);
        means[3u * i + 2u] = zd(rng);
        scales[3u * i + 0u] = sc(rng);
        scales[3u * i + 1u] = sc(rng);
        scales[3u * i + 2u] = sc(rng);
        rots[4u * i + 0u] = 1.0f;
        ops[i] = op(rng);
        dc[3u * i + 0u] = col(rng);
        dc[3u * i + 1u] = col(rng);
        dc[3u * i + 2u] = col(rng);
    }
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0; gs.compact_box_mult = 1.0f;
    gs.means3D = means.data(); gs.scales_raw = scales.data(); gs.rotations = rots.data();
    gs.opacities = ops.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();
    const CameraParams cam = make_cam(2.5f, 0.6f);
    const size_t N = size_t(W) * H * 3u;
    MetalBuffer targ = ctx.make_buffer(N * sizeof(float));
    std::vector<float> tv(N, 0.5f);
    targ.upload(ctx.mtl_device(), tv.data(), N * sizeof(float));
    const LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f, false};

    auto run_one = [&](bool sliced, uint32_t cap, std::vector<float>& img, std::vector<float>& g) {
        MetalRasterizer rast(ctx);
        rast.set_tile_slicing(sliced);
        if (cap > 0u) rast.set_slice_cap_for_test(cap);
        rast.upload_gaussians(gs);
        MetalTrainer tr(ctx, rast);
        MetalBuffer dL = ctx.make_buffer(N * sizeof(float));
        MetalBuffer pg = ctx.make_buffer(size_t(P) * IGS_PROJ_GRAD_FIELDS * sizeof(float));
        rast.forward_training(cam, W, H, {0,0,0}, 1.0f, tr.pred_buf());
        tr.compute_loss(tr.pred_buf(), targ, W, H, lc, dL);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render(enc, W, H, {0,0,0}, dL, pg, false);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
        img.assign(tr.pred_buf().data_as<float>(), tr.pred_buf().data_as<float>() + N);
        g.assign(pg.data_as<float>(), pg.data_as<float>() + size_t(P) * IGS_PROJ_GRAD_FIELDS);
    };

    std::vector<float> ir, gr, io, go;
    run_one(false, 0u, ir, gr);
    // Tiny cap (5 slices) forces straddling overflow across multiple >512-splat tiles.
    run_one(true,  5u, io, go);
    float max_i = 0.0f;
    for (size_t i = 0; i < N; ++i) max_i = std::max(max_i, std::fabs(io[i] - ir[i]));
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < gr.size(); ++i) {
        check(std::isfinite(go[i]), "Overflow straddle produced non-finite gradient");
        dot += double(go[i]) * double(gr[i]);
        n1 += double(go[i]) * double(go[i]);
        n2 += double(gr[i]) * double(gr[i]);
    }
    const double cos_sim = dot / std::max(1e-24, std::sqrt(n1 * n2));
    std::printf("  cap=5 overflow max_img_err=%.2e  grad_cos=%.6f\n", max_i, cos_sim);
    check(max_i < 1e-4f && cos_sim > 0.9999, "Overflow straddle parity failed");
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("=== Wave 16 Tests (%s) ===\n", ctx.device_name().c_str());
        test_slice_fwd_bwd_parity(ctx);
        test_sliced_mixed_short_and_long(ctx);
        test_slice_cap_overflow_straddle(ctx);
        std::printf("ALL WAVE 16 TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave 16 test error: %s\n", e.what());
        return 1;
    }
}
