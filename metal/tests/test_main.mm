#include "metal/common/sh_rest_codes.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr float kShC0 = 0.28209479177387814f;
constexpr float kShC1 = 0.4886025119029199f;
constexpr float kShC2[5] = {
    1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
    -1.0925484305920792f, 0.5462742152960396f
};
constexpr float kShC3[7] = {
    -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
    0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f
};

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct Vec3 {
    float x, y, z;
};

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 operator*(float s, Vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Pure CPU reference forward rasterizer matching InstantGS math.
std::vector<float> cpu_reference_render(
    const igs_metal::GaussianScene& scene,
    const igs_metal::CameraParams& cam,
    uint32_t W, uint32_t H,
    const std::array<float, 3>& bg,
    float scale_mod) {
    struct Splat {
        float x, y, conic_a, conic_b, conic_c, opacity_exp, depth;
        float r, g, b;
    };
    std::vector<Splat> splats;
    const float focal_x = static_cast<float>(W) / (2.0f * cam.tan_fovx);
    const float focal_y = static_cast<float>(H) / (2.0f * cam.tan_fovy);
    const float cx = 0.5f * static_cast<float>(W - 1u);
    const float cy = 0.5f * static_cast<float>(H - 1u);
    const float limx = 1.3f * cam.tan_fovx;
    const float limy = 1.3f * cam.tan_fovy;
    const float* m = cam.viewmatrix;

    for (uint32_t i = 0; i < scene.count; ++i) {
        const Vec3 p{scene.means3D[3 * i], scene.means3D[3 * i + 1], scene.means3D[3 * i + 2]};
        const float pz = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
        if (!(pz > 0.2f)) continue;
        const float px = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
        const float py = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
        const float inv_z = 1.0f / pz;
        const float img_x = focal_x * px * inv_z + cx;
        const float img_y = focal_y * py * inv_z + cy;

        const Vec3 s{
            std::exp(scene.scales_raw[3 * i]) * scale_mod,
            std::exp(scene.scales_raw[3 * i + 1]) * scale_mod,
            std::exp(scene.scales_raw[3 * i + 2]) * scale_mod};
        float qw = scene.rotations[4 * i];
        float qx = scene.rotations[4 * i + 1];
        float qy = scene.rotations[4 * i + 2];
        float qz = scene.rotations[4 * i + 3];
        const float inv_n = 1.0f / std::sqrt(std::max(qw*qw + qx*qx + qy*qy + qz*qz, 1e-24f));
        qw *= inv_n; qx *= inv_n; qy *= inv_n; qz *= inv_n;
        const Vec3 R0{1.f - 2.f*(qy*qy + qz*qz), 2.f*(qx*qy - qw*qz), 2.f*(qx*qz + qw*qy)};
        const Vec3 R1{2.f*(qx*qy + qw*qz), 1.f - 2.f*(qx*qx + qz*qz), 2.f*(qy*qz - qw*qx)};
        const Vec3 R2{2.f*(qx*qz - qw*qy), 2.f*(qy*qz + qw*qx), 1.f - 2.f*(qx*qx + qy*qy)};

        const float tx = std::clamp(px * inv_z, -limx, limx) * pz;
        const float ty = std::clamp(py * inv_z, -limy, limy) * pz;
        const float J00 = focal_x * inv_z, J02 = -(focal_x * tx) * inv_z * inv_z;
        const float J11 = focal_y * inv_z, J12 = -(focal_y * ty) * inv_z * inv_z;
        const Vec3 T0{m[0]*J00 + m[2]*J02, m[4]*J00 + m[6]*J02, m[8]*J00 + m[10]*J02};
        const Vec3 T1{m[1]*J11 + m[2]*J12, m[5]*J11 + m[6]*J12, m[9]*J11 + m[10]*J12};
        const Vec3 u0 = s * (R0 * T0.x + R1 * T0.y + R2 * T0.z);
        const Vec3 u1 = s * (R0 * T1.x + R1 * T1.y + R2 * T1.z);

        const float cxx_raw = dot(u0, u0), cxy = dot(u0, u1), cyy_raw = dot(u1, u1);
        const float det_unfiltered = std::max(1e-6f, cxx_raw * cyy_raw - cxy * cxy);
        const float cxx = cxx_raw + 0.1f, cyy = cyy_raw + 0.1f;
        const float det = cxx * cyy - cxy * cxy;
        if (!(det > 0.0f)) continue;
        const float cs = 0.5f * 1.4426950408889634f / det;
        const float op = (1.0f / (1.0f + std::exp(-scene.opacities[i]))) * std::sqrt(det_unfiltered / det);
        if (op < 1.0f / 256.0f) continue;

        Vec3 col = kShC0 * Vec3{scene.sh_dc[3*i], scene.sh_dc[3*i+1], scene.sh_dc[3*i+2]};
        if (scene.sh_degree > 0) {
            Vec3 d{p.x - cam.campos[0], p.y - cam.campos[1], p.z - cam.campos[2]};
            const float dn = 1.0f / std::sqrt(dot(d, d));
            d = d * dn;
            const float x = d.x, y = d.y, z = d.z;
            const float xx = x*x, yy = y*y, zz = z*z, xy = x*y, yz = y*z, xz = x*z;
            auto load = [&](int c) -> Vec3 {
                if (scene.sh_rest_f) {
                    const size_t b = static_cast<size_t>(i) * 45;
                    return {scene.sh_rest_f[b + c], scene.sh_rest_f[b + 15 + c], scene.sh_rest_f[b + 30 + c]};
                }
                float rgb[3];
                igs_metal::decode_sh_rest_coeff(scene.sh_rest_q, i, c, rgb);
                return {rgb[0], rgb[1], rgb[2]};
            };
            col = col + kShC1 * (-y * load(0) + z * load(1) - x * load(2));
            if (scene.sh_degree > 1) {
                col = col + kShC2[0]*xy*load(3) + kShC2[1]*yz*load(4)
                    + kShC2[2]*(2*zz - xx - yy)*load(5) + kShC2[3]*xz*load(6)
                    + kShC2[4]*(xx - yy)*load(7);
                if (scene.sh_degree > 2) {
                    col = col + kShC3[0]*y*(3*xx - yy)*load(8) + kShC3[1]*xy*z*load(9)
                        + kShC3[2]*y*(4*zz - xx - yy)*load(10)
                        + kShC3[3]*z*(2*zz - 3*xx - 3*yy)*load(11)
                        + kShC3[4]*x*(4*zz - xx - yy)*load(12)
                        + kShC3[5]*z*(xx - yy)*load(13) + kShC3[6]*x*(xx - 3*yy)*load(14);
                }
            }
        }
        col = {std::max(0.0f, col.x + 0.5f), std::max(0.0f, col.y + 0.5f), std::max(0.0f, col.z + 0.5f)};
        splats.push_back({img_x, img_y, cs * cyy, -cs * cxy, cs * cxx,
                          std::log2(std::min(op, 255.0f / 256.0f)), pz, col.x, col.y, col.z});
    }

    std::stable_sort(splats.begin(), splats.end(), [](const Splat& a, const Splat& b) {
        return a.depth < b.depth;
    });

    const size_t plane = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<float> out(plane * 3, 0.0f);
    for (uint32_t py = 0; py < H; ++py) {
        for (uint32_t px = 0; px < W; ++px) {
            float T = 1.0f, r = 0.0f, g = 0.0f, b = 0.0f;
            for (const auto& s : splats) {
                const float dx = static_cast<float>(px) - s.x;
                const float dy = static_cast<float>(py) - s.y;
                const float power = s.opacity_exp - (s.conic_a*dx*dx + s.conic_c*dy*dy + 2.0f*s.conic_b*dx*dy);
                if (power < -8.0f) continue;
                const float alpha = std::min(255.0f / 256.0f, std::exp2(power));
                const float w = T * alpha;
                r += w * s.r; g += w * s.g; b += w * s.b;
                T *= (1.0f - alpha);
                if (!(T > 1.0f / 8192.0f)) break;
            }
            const size_t idx = static_cast<size_t>(py) * W + px;
            out[idx] = r + T * bg[0];
            out[plane + idx] = g + T * bg[1];
            out[2 * plane + idx] = b + T * bg[2];
        }
    }
    return out;
}

void compare_images(const char* name, const std::vector<float>& gpu, const std::vector<float>& cpu,
                    float max_err_limit, double min_psnr) {
    require(gpu.size() == cpu.size(), "image size mismatch");
    double max_err = 0.0, mse = 0.0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        const double d = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(cpu[i]));
        max_err = std::max(max_err, d);
        mse += d * d;
    }
    mse /= static_cast<double>(gpu.size());
    const double psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 999.0;
    std::printf("  [PASS] %-36s max_err=%.6e  PSNR=%.2f dB\n", name, max_err, psnr);
    if (max_err > max_err_limit || psnr < min_psnr) {
        std::fprintf(stderr, "FAIL: %s exceeded threshold (max_err=%.6e > %.6e or PSNR=%.2f < %.2f)\n",
                     name, max_err, max_err_limit, psnr, min_psnr);
        std::exit(1);
    }
}

igs_metal::CameraParams identity_camera(float tan_fov = 0.6f) {
    igs_metal::CameraParams cam{};
    cam.viewmatrix[0] = 1.0f;
    cam.viewmatrix[5] = 1.0f;
    cam.viewmatrix[10] = 1.0f;
    cam.viewmatrix[15] = 1.0f;
    cam.campos[0] = cam.campos[1] = cam.campos[2] = 0.0f;
    cam.tan_fovx = tan_fov;
    cam.tan_fovy = tan_fov;
    return cam;
}

void test_prefix_scan(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> dist(0, 7);
    const std::vector<uint32_t> sizes = {1, 2, 255, 256, 257, 511, 512, 513, 10000, 1048577};
    for (uint32_t n : sizes) {
        std::vector<uint32_t> host_in(n);
        for (auto& v : host_in) v = dist(rng);
        auto in_buf = ctx.make_buffer(n * sizeof(uint32_t));
        auto out_buf = ctx.make_buffer(n * sizeof(uint32_t));
        in_buf.upload(ctx.mtl_device(), host_in.data(), n * sizeof(uint32_t));

        const uint32_t gpu_total = rast.exclusive_scan(in_buf, out_buf, n);
        const auto* gpu_out = out_buf.data_as<uint32_t>();

        uint32_t running = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (gpu_out[i] != running) {
                std::fprintf(stderr, "FAIL: scan mismatch n=%u i=%u gpu=%u expected=%u\n",
                             n, i, gpu_out[i], running);
                std::exit(1);
            }
            running += host_in[i];
        }
        require(gpu_total == running, "scan total sum mismatch");
    }
    std::printf("  [PASS] Prefix scan exact match across 10 sizes (1 .. 1,048,577)\n");
}

void test_radix_sort(igs_metal::MetalContext& ctx, igs_metal::MetalRasterizer& rast) {
    std::mt19937_64 rng(123);
    const std::vector<std::pair<uint32_t, uint32_t>> cases = {
        {1, 48}, {33, 48}, {4096, 48}, {200000, 48}, {1000000, 48},
        {50000, 40},  // all-same/small tile id with duplicate keys
    };
    for (auto [n, bits] : cases) {
        const uint64_t tile_mask = (bits == 40) ? 0xFFull : 0xFFFFull;
        std::vector<uint64_t> keys(n);
        std::vector<uint32_t> vals(n);
        std::vector<std::pair<uint64_t, uint32_t>> ref(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t tile = (bits == 40) ? (rng() & 3ull) : (rng() & tile_mask);
            const uint64_t depth = (i % 10 == 0) ? 0x3F800000ull : (rng() & 0x7FFFFFull) | 0x3F800000ull;
            keys[i] = (tile << 32) | depth;
            vals[i] = i;
            ref[i] = {keys[i], vals[i]};
        }
        std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        auto kb = ctx.make_buffer(n * sizeof(uint64_t));
        auto vb = ctx.make_buffer(n * sizeof(uint32_t));
        kb.upload(ctx.mtl_device(), keys.data(), n * sizeof(uint64_t));
        vb.upload(ctx.mtl_device(), vals.data(), n * sizeof(uint32_t));
        igs_metal::MetalBuffer* out_k = nullptr;
        igs_metal::MetalBuffer* out_v = nullptr;
        rast.radix_sort_pairs(kb, vb, n, bits, &out_k, &out_v);

        const auto* gk = out_k->data_as<uint64_t>();
        const auto* gv = out_v->data_as<uint32_t>();
        for (uint32_t i = 0; i < n; ++i) {
            if (gk[i] != ref[i].first || gv[i] != ref[i].second) {
                std::fprintf(stderr, "FAIL: radix sort mismatch n=%u bits=%u i=%u gpu=(%llx,%u) ref=(%llx,%u)\n",
                             n, bits, i, (unsigned long long)gk[i], gv[i],
                             (unsigned long long)ref[i].first, ref[i].second);
                std::exit(1);
            }
        }
    }
    std::printf("  [PASS] 64-bit stable radix sort exact match vs std::stable_sort (up to 1,000,000)\n");
}

void test_sh_rest_decode(igs_metal::MetalRasterizer& rast) {
    constexpr uint32_t P = 97;  // non-multiple of 32
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<float> f_rest(static_cast<size_t>(P) * 45);
    for (auto& v : f_rest) v = dist(rng);

    const auto packed = igs_metal::quantize_sh_rest(f_rest.data(), P);
    std::vector<float> gpu;
    rast.decode_sh_rest(packed.data(), packed.size(), P, gpu);

    float max_err = 0.0f;
    for (uint32_t i = 0; i < P; ++i) {
        for (int c = 0; c < 15; ++c) {
            float cpu_rgb[3];
            igs_metal::decode_sh_rest_coeff(packed.data(), i, c, cpu_rgb);
            const size_t o = (static_cast<size_t>(i) * 15 + c) * 3;
            for (int k = 0; k < 3; ++k) {
                max_err = std::max(max_err, std::fabs(gpu[o + k] - cpu_rgb[k]));
            }
        }
    }
    require(max_err < 1e-5f, "sh_rest decode mismatch");
    std::printf("  [PASS] Quantized sh_rest decode GPU vs CPU  max_err=%.6e\n", max_err);
}

void test_rasterizer_parity(igs_metal::MetalRasterizer& rast) {
    const std::array<float, 3> bg = {0.1f, 0.2f, 0.3f};
    const auto cam = identity_camera(0.6f);

    // Test A: single centered isotropic Gaussian (degree 0).
    {
        float xyz[] = {0.0f, 0.0f, 3.0f};
        float scales[] = {std::log(0.25f), std::log(0.25f), std::log(0.25f)};
        float rots[] = {1.0f, 0.0f, 0.0f, 0.0f};
        float op[] = {2.0f};
        float dc[] = {1.2f, -0.5f, 0.8f};
        igs_metal::GaussianScene s{1, 0, 1.0f, xyz, scales, rots, op, dc, nullptr, 0, nullptr};
        rast.upload_gaussians(s);
        std::vector<float> gpu;
        rast.render_to_buffer(cam, 128, 96, bg, 1.0f, gpu);
        auto cpu = cpu_reference_render(s, cam, 128, 96, bg, 1.0f);
        compare_images("A: Single isotropic (deg 0)", gpu, cpu, 1e-3f, 60.0);
    }

    // Test B: 64 overlapping anisotropic rotated Gaussians, degree-3 quantized SH.
    {
        constexpr uint32_t P = 64;
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> pos_xy(-1.2f, 1.2f), pos_z(1.2f, 6.0f);
        std::uniform_real_distribution<float> scl(std::log(0.08f), std::log(0.45f));
        std::uniform_real_distribution<float> qd(-1.0f, 1.0f), opd(-1.0f, 3.0f), shd(-0.8f, 0.8f);
        std::vector<float> xyz(3 * P), scales(3 * P), rots(4 * P), ops(P), dc(3 * P), f_rest(45 * P);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3*i] = pos_xy(rng); xyz[3*i+1] = pos_xy(rng); xyz[3*i+2] = pos_z(rng);
            scales[3*i] = scl(rng); scales[3*i+1] = scl(rng); scales[3*i+2] = scl(rng);
            for (int k = 0; k < 4; ++k) rots[4*i+k] = qd(rng);
            ops[i] = opd(rng);
            for (int k = 0; k < 3; ++k) dc[3*i+k] = shd(rng);
            for (int k = 0; k < 45; ++k) f_rest[45*i+k] = 0.25f * shd(rng);
        }
        const auto sh_q = igs_metal::quantize_sh_rest(f_rest.data(), P);
        igs_metal::GaussianScene s{P, 3, 1.0f, xyz.data(), scales.data(), rots.data(),
                                   ops.data(), dc.data(), sh_q.data(), sh_q.size(), nullptr};
        rast.upload_gaussians(s);
        std::vector<float> gpu;
        rast.render_to_buffer(cam, 160, 120, bg, 1.0f, gpu);
        auto cpu = cpu_reference_render(s, cam, 160, 120, bg, 1.0f);
        compare_images("B: 64 anisotropic (deg 3 quant SH)", gpu, cpu, 2e-3f, 55.0);
    }

    // Test C: edge cases (zero Gaussians, near-plane culling, non-tile-aligned dims, large splat).
    {
        igs_metal::GaussianScene empty{0, 0, 1.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr};
        rast.upload_gaussians(empty);
        std::vector<float> gpu;
        rast.render_to_buffer(cam, 100, 70, bg, 1.0f, gpu);
        auto cpu = cpu_reference_render(empty, cam, 100, 70, bg, 1.0f);
        compare_images("C1: Zero Gaussians (background)", gpu, cpu, 1e-6f, 100.0);

        float xyz[] = {0.0f, 0.0f, -2.0f, 0.0f, 0.0f, 0.15f, 50.0f, 50.0f, 2.0f, 0.0f, 0.0f, 2.0f};
        float scales[] = {0,0,0, 0,0,0, 0,0,0, std::log(1.8f), std::log(0.6f), std::log(0.5f)};
        float rots[] = {1,0,0,0, 1,0,0,0, 1,0,0,0, 0.9f, 0.1f, -0.2f, 0.35f};
        float ops[] = {2, 2, 2, 1.5f};
        float dc[] = {1,0,0, 0,1,0, 0,0,1, 0.8f, 0.4f, -0.3f};
        igs_metal::GaussianScene edge{4, 0, 1.0f, xyz, scales, rots, ops, dc, nullptr, 0, nullptr};
        rast.upload_gaussians(edge);
        rast.render_to_buffer(cam, 333, 217, bg, 1.0f, gpu);
        cpu = cpu_reference_render(edge, cam, 333, 217, bg, 1.0f);
        compare_images("C2: Culling + 333x217 + large splat", gpu, cpu, 2e-3f, 55.0);
    }
}

void benchmark_scenes(igs_metal::MetalRasterizer& rast) {
    const std::array<float, 3> bg = {0.0f, 0.0f, 0.0f};
    const auto cam = identity_camera(0.75f);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> pos_xy(-6.0f, 6.0f), pos_z(2.0f, 18.0f);
    std::uniform_real_distribution<float> scl(std::log(0.02f), std::log(0.09f));
    std::uniform_real_distribution<float> qd(-1.0f, 1.0f), opd(-1.5f, 2.5f), dcd(-1.5f, 1.5f);

    for (uint32_t P : {100000u, 1000000u}) {
        std::vector<float> xyz(3 * P), scales(3 * P), rots(4 * P), ops(P), dc(3 * P);
        for (uint32_t i = 0; i < P; ++i) {
            xyz[3*i] = pos_xy(rng); xyz[3*i+1] = pos_xy(rng); xyz[3*i+2] = pos_z(rng);
            scales[3*i] = scl(rng); scales[3*i+1] = scl(rng); scales[3*i+2] = scl(rng);
            for (int k = 0; k < 4; ++k) rots[4*i+k] = qd(rng);
            ops[i] = opd(rng);
            for (int k = 0; k < 3; ++k) dc[3*i+k] = dcd(rng);
        }
        igs_metal::GaussianScene s{P, 0, 0.25f, xyz.data(), scales.data(), rots.data(),
                                   ops.data(), dc.data(), nullptr, 0, nullptr};
        rast.upload_gaussians(s);
        std::vector<float> out;
        // Warmup.
        rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, false);
        const auto t = rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, true);
        const auto fast = rast.render_to_buffer(cam, 1280, 720, bg, 1.0f, out, false);
        std::printf("\nBenchmark P=%u @ 1280x720 (pairs=%u, sort_passes=%u):\n",
                    P, t.total_pairs, t.sort_passes);
        std::printf("  preprocess : %7.3f ms\n", t.preprocess_ms);
        std::printf("  scan       : %7.3f ms\n", t.scan_ms);
        std::printf("  duplicate  : %7.3f ms\n", t.duplicate_ms);
        std::printf("  radix sort : %7.3f ms\n", t.sort_ms);
        std::printf("  ranges     : %7.3f ms\n", t.ranges_ms);
        std::printf("  forward    : %7.3f ms\n", t.forward_ms);
        std::printf("  total (batched GPU) : %7.3f ms  (%.1f FPS)\n",
                    fast.total_ms, fast.total_ms > 0.0 ? 1000.0 / fast.total_ms : 0.0);
    }
}

}  // namespace

int main() {
    igs_metal::MetalContext ctx;
    std::printf("InstantGS Metal Test Suite on %s (max WG mem %zu KB)\n\n",
                ctx.device_name().c_str(), ctx.max_threadgroup_memory_bytes() / 1024);

    igs_metal::MetalRasterizer rast(ctx);
    test_prefix_scan(ctx, rast);
    test_radix_sort(ctx, rast);
    test_sh_rest_decode(rast);
    test_rasterizer_parity(rast);
    benchmark_scenes(rast);

    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}
