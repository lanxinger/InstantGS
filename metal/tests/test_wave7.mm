#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    const std::array<float, 3> right = norm3(cross3({0, 1, 0}, fwd));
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

double compute_psnr(const std::vector<float>& a, const std::vector<float>& b) {
    double mse = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        mse += d * d;
    }
    mse /= double(a.size());
    return mse > 0.0 ? (-10.0 * std::log10(mse)) : 999.0;
}

void test_1_metal4_runtime_blits_and_event(MetalContext& ctx) {
    check(ctx.mtl_queue4() != nullptr, "MTL4CommandQueue must be active");
    check(ctx.mtl_shared_event() != nullptr, "MTLSharedEvent must be active");

    const size_t N = 4096;
    MetalBuffer a = ctx.make_buffer(N * sizeof(uint32_t));
    MetalBuffer b = ctx.make_buffer(N * sizeof(uint32_t));
    check(a.gpu_address() != 0, "MetalBuffer gpu_address() must be non-zero");
    std::memset(a.data(), 0xAA, N * sizeof(uint32_t));
    std::memset(b.data(), 0x00, N * sizeof(uint32_t));

    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_fill_buffer(enc, a.binding(), N * sizeof(uint32_t), 0x3C, false);
    ctx.encode_copy_buffer(enc, a.binding(), b.binding(), N * sizeof(uint32_t), true);
    MetalContext::end_compute_encoder(enc);
    const uint64_t sig = MetalContext::commit_async_signal(cb);
    check(sig > 0, "expected positive MTLSharedEvent signal value");
    MetalContext::wait_completed(cb);

    uint32_t bad = 0;
    for (size_t i = 0; i < N; ++i) {
        if (b.data_as<uint32_t>()[i] != 0x3C3C3C3Cu) ++bad;
    }
    check(bad == 0, "inline fill/copy blit mismatch");
    std::printf("  [PASS] Test 1 (Metal 4.1 runtime & inline blit)   sig=%llu  mismatches=%u\n",
                (unsigned long long)sig, bad);
}

void test_2_single_cb_indirect_inference_and_overflow(MetalContext& ctx) {
    const uint32_t P = 64, W = 128, H = 96;
    std::mt19937 rng(701);
    std::uniform_real_distribution<float> ud(-0.9f, 0.9f);
    std::vector<float> xyz(P * 3), sc(P * 3), rot(P * 4), op(P), dc(P * 3), rest(P * 45);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng);
        sc[3 * i + 0] = std::log(0.12f + 0.05f * (i % 3));
        sc[3 * i + 1] = std::log(0.14f + 0.04f * (i % 2));
        sc[3 * i + 2] = std::log(0.10f + 0.03f * (i % 4));
        rot[4 * i + 0] = 0.8f; rot[4 * i + 1] = 0.2f * ud(rng);
        rot[4 * i + 2] = 0.2f * ud(rng); rot[4 * i + 3] = 0.2f * ud(rng);
        op[i] = 0.4f + 0.1f * (i % 5);
        dc[3 * i + 0] = ud(rng); dc[3 * i + 1] = ud(rng); dc[3 * i + 2] = ud(rng);
        for (uint32_t k = 0; k < 45; ++k) rest[45 * i + k] = 0.15f * ud(rng);
    }

    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.55f);
    MetalRasterizer rast(ctx);
    GaussianScene gs{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    rast.upload_gaussians(gs);

    std::vector<float> img_normal, img_overflow;
    const auto t_norm = rast.render_to_buffer(cam, W, H, {0.1f, 0.2f, 0.3f}, 1.0f, img_normal, false);
    check(t_norm.total_pairs > 16u, "expected multiple tile-Gaussian pairs");

    // Force tiny capacity to trigger GPU overflow detection -> auto-grow -> clean replay.
    rast.force_indirect_pair_capacity(8u);
    const auto t_ov = rast.render_to_buffer(cam, W, H, {0.1f, 0.2f, 0.3f}, 1.0f, img_overflow, false);
    check(t_ov.total_pairs == t_norm.total_pairs, "overflow retry pair count mismatch");
    const double psnr = compute_psnr(img_normal, img_overflow);
    check(psnr > 120.0, "overflow retry image did not match baseline bit-for-bit");

    // Empty scene (P=0) check.
    MetalRasterizer rast0(ctx);
    GaussianScene gs0{};
    rast0.upload_gaussians(gs0);
    std::vector<float> img0;
    rast0.render_to_buffer(cam, 32, 24, {0.25f, 0.5f, 0.75f}, 1.0f, img0, false);
    check(std::fabs(img0[0] - 0.25f) < 1e-6f && std::fabs(img0[32 * 24] - 0.5f) < 1e-6f, "P=0 bg mismatch");

    std::printf("  [PASS] Test 2 (Indirect inf + overflow + P=0)   pairs=%u  retry_psnr=%.1f dB\n",
                t_norm.total_pairs, psnr);
}

void test_3_single_cb_indirect_training_parity_and_overflow(MetalContext& ctx) {
    const uint32_t P = 64, W = 64, H = 48;
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> ud(-0.7f, 0.7f);
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.14f)), rot(P * 4, 0.0f),
                       op(P, 0.2f), dc(P * 3), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng);
        rot[4 * i + 0] = 1.0f;
        dc[3 * i + 0] = 0.2f * ud(rng); dc[3 * i + 1] = 0.2f * ud(rng); dc[3 * i + 2] = 0.2f * ud(rng);
    }
    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.2f}, 0.55f);
    MetalBuffer targ = ctx.make_buffer(size_t(W) * H * 3u);
    std::memset(targ.data(), 120, targ.size_bytes());
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    std::vector<CameraParams> cs{cam};
    std::vector<const MetalBuffer*> ts{&targ};
    std::vector<uint32_t> ws{W}, hs{H};

    auto run_train = [&](bool force_ov, bool async_en, int steps, float& out_loss, std::vector<float>& out_xyz, uint32_t& out_step) {
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        if (force_ov) rast.force_indirect_pair_capacity(8u);
        MetalTrainer tr(ctx, rast);
        BatchOptions bo{}; bo.async_pipeline = async_en;
        for (int s = 0; s < steps; ++s) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        tr.flush_async();
        out_loss = tr.last_completed_loss();
        out_step = tr.step();
        out_xyz.assign(rast.means3D_buf().data_as<float>(), rast.means3D_buf().data_as<float>() + P * 3);
    };

    float l_sync = 0, l_async = 0, l_ov = 0;
    uint32_t s_sync = 0, s_async = 0, s_ov = 0;
    std::vector<float> x_sync, x_async, x_ov;
    run_train(false, false, 10, l_sync, x_sync, s_sync);
    run_train(false, true, 10, l_async, x_async, s_async);
    run_train(true, false, 10, l_ov, x_ov, s_ov);

    check(s_sync == 10u && s_async == 10u && s_ov == 10u, "step count mismatch across sync/async/overflow");
    const double l_diff_a = std::fabs(double(l_sync) - double(l_async));
    const double l_diff_o = std::fabs(double(l_sync) - double(l_ov));
    double p_diff_a = 0.0, p_diff_o = 0.0;
    for (size_t i = 0; i < x_sync.size(); ++i) {
        p_diff_a = std::max(p_diff_a, std::fabs(double(x_sync[i]) - double(x_async[i])));
        p_diff_o = std::max(p_diff_o, std::fabs(double(x_sync[i]) - double(x_ov[i])));
        check(std::isfinite(x_ov[i]), "non-finite weight after overflow recovery");
    }
    check(l_diff_a < 1e-5 && p_diff_a < 1e-4, "async single-CB indirect parity mismatch");
    check(l_diff_o < 1e-5 && p_diff_o < 1e-4, "overflow single-CB indirect replay mismatch");
    std::printf("  [PASS] Test 3 (Indirect B=1 train + overflow)   l_diff=(%.2e,%.2e)  p_diff=(%.2e,%.2e)  steps=%u\n",
                l_diff_a, l_diff_o, p_diff_a, p_diff_o, s_ov);
}

void test_4_metal4_benchmarks(MetalContext& ctx) {
    std::mt19937 rng(709);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.5f}, 0.55f);

    auto bench_inf = [&](uint32_t P, uint32_t W, uint32_t H, int iters) {
        std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.02f)), rot(P * 4, 0.0f),
                           op(P, 0.4f), dc(P * 3, 0.1f), rest(P * 45, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng);
            rot[4 * i + 0] = 1.0f;
        }
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        std::vector<float> img;
        for (int w = 0; w < 3; ++w) rast.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, img, false);
        double sum_ms = 0.0;
        uint32_t pairs = 0;
        for (int i = 0; i < iters; ++i) {
            const auto t = rast.render_to_buffer(cam, W, H, {0, 0, 0}, 1.0f, img, false);
            sum_ms += t.total_ms;
            pairs = t.total_pairs;
        }
        const double avg_ms = sum_ms / iters;
        std::printf("  [BENCH] Single-CB Inf P=%u @ %ux%u (pairs=%u):  %.3f ms (%.1f FPS)\n",
                    P, W, H, pairs, avg_ms, 1000.0 / std::max(avg_ms, 1e-6));
    };

    bench_inf(100000u, 1280u, 720u, 20);
    bench_inf(1000000u, 1280u, 720u, 10);

    // P=50k @ 640x480 single-CB async B=1 training benchmark.
    const uint32_t BP = 50000, BW = 640, BH = 480;
    std::vector<float> bxyz(BP * 3), bsc(BP * 3, std::log(0.03f)), brot(BP * 4, 0.0f),
                       bop(BP, 0.5f), bdc(BP * 3, 0.0f), brest(BP * 45, 0.0f);
    for (uint32_t i = 0; i < BP; ++i) {
        bxyz[3 * i + 0] = ud(rng) * 0.8f; bxyz[3 * i + 1] = ud(rng) * 0.8f; bxyz[3 * i + 2] = ud(rng) * 0.8f;
        brot[4 * i + 0] = 1.0f;
    }
    MetalBuffer btarg = ctx.make_buffer(size_t(BW) * BH * 3u);
    std::memset(btarg.data(), 128, btarg.size_bytes());
    MetalRasterizer rast(ctx);
    GaussianScene gs{BP, 3, 0.25f, bxyz.data(), bsc.data(), brot.data(), bop.data(), bdc.data(), nullptr, 0, brest.data()};
    rast.upload_gaussians(gs);
    MetalTrainer tr(ctx, rast);
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    std::vector<CameraParams> cs{cam};
    std::vector<const MetalBuffer*> ts{&btarg};
    std::vector<uint32_t> ws{BW}, hs{BH};
    BatchOptions bo{}; bo.async_pipeline = true;
    for (int w = 0; w < 5; ++w) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
    tr.flush_async();
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
    tr.flush_async();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  [BENCH] Single-CB Async Train P=50k @ 640x480:  %.3f ms/it (%.1f it/s)\n",
                ms / 100.0, 100.0 / (ms / 1000.0));
}

void test_5_cmd_handle_pool_wraparound(MetalContext& ctx) {
    constexpr int N_CBS = 10;  // > kMaxCmdSlots (6)
    constexpr size_t ELEMS = 1024;
    std::vector<MetalBuffer> bufs;
    bufs.reserve(N_CBS);
    std::vector<void*> handles;
    handles.reserve(N_CBS);

    for (int i = 0; i < N_CBS; ++i) {
        bufs.push_back(ctx.make_buffer(ELEMS));
        std::memset(bufs[i].data(), 0, ELEMS);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        ctx.encode_fill_buffer(enc, bufs[i].binding(), ELEMS, static_cast<uint8_t>(0x10 + i), false);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_async(cb);
        handles.push_back(cb);
    }

    // All handles must be distinct even after pool wraparound (>6 slots).
    for (int i = 0; i < N_CBS; ++i) {
        for (int j = i + 1; j < N_CBS; ++j) {
            check(handles[i] != handles[j], "recycled command slot aliased an outstanding handle");
        }
    }

    for (int i = 0; i < N_CBS; ++i) {
        MetalContext::wait_completed(handles[i]);
        const uint8_t expect = static_cast<uint8_t>(0x10 + i);
        const uint8_t* p = bufs[i].data_as<uint8_t>();
        for (size_t k = 0; k < ELEMS; ++k) {
            check(p[k] == expect, "wrapped async command handle corrupted buffer contents");
        }
    }
    std::printf("  [PASS] Test 5 (CmdHandle pool wraparound, %d CBs) distinct=ok\n", N_CBS);
}

void test_6_async_overflow_replay_and_densify_stats(MetalContext& ctx) {
    const uint32_t P = 64, W = 64, H = 48;
    std::mt19937 rng(733);
    std::uniform_real_distribution<float> ud(-0.7f, 0.7f);
    std::vector<float> xyz(P * 3), sc(P * 3, std::log(0.14f)), rot(P * 4, 0.0f),
                       op(P, 0.2f), dc(P * 3), rest(P * 45, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i + 0] = ud(rng); xyz[3 * i + 1] = ud(rng); xyz[3 * i + 2] = ud(rng);
        rot[4 * i + 0] = 1.0f;
        dc[3 * i + 0] = 0.2f * ud(rng); dc[3 * i + 1] = 0.2f * ud(rng); dc[3 * i + 2] = 0.2f * ud(rng);
    }
    CameraParams cam = make_lookat_cam({0.0f, 0.0f, -3.2f}, 0.55f);
    MetalBuffer targ = ctx.make_buffer(size_t(W) * H * 3u);
    std::memset(targ.data(), 120, targ.size_bytes());
    LossConfig lc{0.8f, 0.2f, 0.0f, 1e-4f, 9e-4f};
    AdamConfig ac{};
    std::vector<CameraParams> cs{cam};
    std::vector<const MetalBuffer*> ts{&targ};
    std::vector<uint32_t> ws{W}, hs{H};

    auto run_with_stats = [&](bool force_ov, bool async_en, float& out_loss,
                              std::vector<float>& out_xyz, std::vector<uint32_t>& out_denom,
                              uint32_t& out_step) {
        MetalRasterizer rast(ctx);
        GaussianScene gs{P, 3, 0.25f, xyz.data(), sc.data(), rot.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
        rast.upload_gaussians(gs);
        if (force_ov) rast.force_indirect_pair_capacity(8u);
        MetalTrainer tr(ctx, rast);
        DensityManager dm(ctx, rast, tr);
        dm.reset_stats();
        BatchOptions bo{};
        bo.async_pipeline = async_en;
        bo.encode_step_stats = [&](void* enc, uint32_t /*bv*/, uint32_t vw, uint32_t vh) {
            dm.encode_accumulate_step_stats(enc, vw, vh, tr.active_indirect_state());
        };
        for (int s = 0; s < 5; ++s) tr.train_batch_step_ex(cs, ts, ws, hs, {0, 0, 0}, lc, ac, bo);
        tr.flush_async();
        out_loss = tr.last_completed_loss();
        out_step = tr.step();
        out_xyz.assign(rast.means3D_buf().data_as<float>(), rast.means3D_buf().data_as<float>() + P * 3);
        const auto* st = dm.densification_stats_buf().data_as<DensificationStats>();
        out_denom.resize(P);
        for (uint32_t i = 0; i < P; ++i) out_denom[i] = st[i].denom;
    };

    float l_ref = 0, l_ao = 0;
    uint32_t s_ref = 0, s_ao = 0;
    std::vector<float> x_ref, x_ao;
    std::vector<uint32_t> d_ref, d_ao;
    run_with_stats(false, false, l_ref, x_ref, d_ref, s_ref);
    run_with_stats(true, true, l_ao, x_ao, d_ao, s_ao);

    check(s_ref == 5u && s_ao == 5u, "async overflow dropped a training batch");
    double p_diff = 0.0;
    for (size_t i = 0; i < x_ref.size(); ++i) {
        p_diff = std::max(p_diff, std::fabs(double(x_ref[i]) - double(x_ao[i])));
    }
    uint32_t max_denom_diff = 0u;
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t dd = (d_ref[i] > d_ao[i]) ? (d_ref[i] - d_ao[i]) : (d_ao[i] - d_ref[i]);
        max_denom_diff = std::max(max_denom_diff, dd);
    }
    const double l_diff = std::fabs(double(l_ref) - double(l_ao));
    check(l_diff < 1e-5 && p_diff < 1e-4, "async overflow replay parity mismatch");
    check(max_denom_diff == 0u, "overflowed attempt double-counted densification stats denom");
    std::printf("  [PASS] Test 6 (Async ov replay + stats gate)   l_diff=%.2e  p_diff=%.2e  denom_diff=%u  steps=%u\n",
                l_diff, p_diff, max_denom_diff, s_ao);
}

}  // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("InstantGS Metal 4.1 Wave 7 Test Suite on %s\n\n", ctx.device_name().c_str());
        test_1_metal4_runtime_blits_and_event(ctx);
        test_2_single_cb_indirect_inference_and_overflow(ctx);
        test_3_single_cb_indirect_training_parity_and_overflow(ctx);
        test_5_cmd_handle_pool_wraparound(ctx);
        test_6_async_overflow_replay_and_densify_stats(ctx);
        test_4_metal4_benchmarks(ctx);
        std::printf("\nALL WAVE 7 TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
