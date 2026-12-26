#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/common/mesh_export.h"
#include "metal/shaders/shader_types.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace igs_metal {
namespace {

// Standard 6-tetrahedra decomposition of a voxel cube (Marching Tetrahedra).
// Guarantees watertight, manifold, consistent outward-facing triangles with zero ambiguous cases.
constexpr int kCubeVerts[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

// 6 tetrahedra partitioning the unit cube along main diagonal (0 -> 6).
// Each tetrahedron has positive signed volume (v1-v0) . ((v2-v0) x (v3-v0)) > 0.
constexpr int kTets[6][4] = {
    {0, 5, 1, 6},
    {0, 1, 2, 6},
    {0, 2, 3, 6},
    {0, 3, 7, 6},
    {0, 7, 4, 6},
    {0, 4, 5, 6},
};

uint64_t pack_edge_key(uint64_t a, uint64_t b) {
    if (a > b) std::swap(a, b);
    // Hash two 32-bit voxel vertex indices into a 64-bit key.
    return (a << 32) | (b & 0xFFFFFFFFull);
}

void compute_vertex_normals(TriangleMesh& mesh) {
    mesh.normals.assign(mesh.positions.size(), {0.0f, 0.0f, 0.0f});
    for (const auto& f : mesh.faces) {
        const auto& p0 = mesh.positions[f[0]];
        const auto& p1 = mesh.positions[f[1]];
        const auto& p2 = mesh.positions[f[2]];
        const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const float nx = e1[1] * e2[2] - e1[2] * e2[1];
        const float ny = e1[2] * e2[0] - e1[0] * e2[2];
        const float nz = e1[0] * e2[1] - e1[1] * e2[0];
        for (uint32_t vi : f) {
            mesh.normals[vi][0] += nx;
            mesh.normals[vi][1] += ny;
            mesh.normals[vi][2] += nz;
        }
    }
    for (auto& n : mesh.normals) {
        const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (len > 1.0e-12f) {
            n[0] /= len; n[1] /= len; n[2] /= len;
        } else {
            n = {0.0f, 1.0f, 0.0f};
        }
    }
}

void append_le16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(uint8_t(v & 0xFFu));
    out.push_back(uint8_t((v >> 8) & 0xFFu));
}

void append_le32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(uint8_t(v & 0xFFu));
    out.push_back(uint8_t((v >> 8) & 0xFFu));
    out.push_back(uint8_t((v >> 16) & 0xFFu));
    out.push_back(uint8_t((v >> 24) & 0xFFu));
}

void append_bytes(std::vector<uint8_t>& out, const void* ptr, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    out.insert(out.end(), p, p + n);
}

std::string lowercase_ext(const std::string& path) {
    const size_t dot = path.rfind('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot);
    for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

float quantile_sorted(std::vector<float>& v, float q) {
    if (v.empty()) return 0.0f;
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(q * float(v.size() - 1))));
    std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(idx), v.end());
    return v[idx];
}

}  // namespace

TriangleMesh marching_cubes_tsdf(
    const float* tsdf,
    const float* weight,
    const float* rgb,
    uint32_t res_x, uint32_t res_y, uint32_t res_z,
    const std::array<float, 3>& origin,
    float voxel_size,
    float min_weight) {
    TriangleMesh mesh;
    if (!tsdf || !weight || res_x < 2 || res_y < 2 || res_z < 2) return mesh;

    const uint64_t total_vox = uint64_t(res_x) * uint64_t(res_y) * uint64_t(res_z);
    if (total_vox > 0xFFFFFFFFull) {
        throw std::runtime_error("TSDF grid exceeds 32-bit voxel index limit");
    }

    auto vindex = [&](uint32_t x, uint32_t y, uint32_t z) -> uint64_t {
        return (uint64_t(z) * uint64_t(res_y) + uint64_t(y)) * uint64_t(res_x) + uint64_t(x);
    };
    auto vpos = [&](uint32_t x, uint32_t y, uint32_t z) -> std::array<float, 3> {
        return {origin[0] + (float(x) + 0.5f) * voxel_size,
                origin[1] + (float(y) + 0.5f) * voxel_size,
                origin[2] + (float(z) + 0.5f) * voxel_size};
    };

    std::unordered_map<uint64_t, uint32_t> edge_vert_map;
    edge_vert_map.reserve(size_t(res_x) * size_t(res_y));

    auto interp_vert = [&](uint64_t ia, uint64_t ib,
                           const std::array<float, 3>& pa, const std::array<float, 3>& pb,
                           float fa, float fb) -> uint32_t {
        const uint64_t key = pack_edge_key(ia, ib);
        auto it = edge_vert_map.find(key);
        if (it != edge_vert_map.end()) return it->second;

        const float denom = fb - fa;
        const float t = (std::fabs(denom) > 1.0e-8f) ? std::clamp(-fa / denom, 0.0f, 1.0f) : 0.5f;
        const float u = 1.0f - t;
        std::array<float, 3> p = {u * pa[0] + t * pb[0], u * pa[1] + t * pb[1], u * pa[2] + t * pb[2]};
        std::array<float, 3> c = {0.8f, 0.8f, 0.8f};
        if (rgb) {
            c = {std::clamp(u * rgb[ia * 3u + 0u] + t * rgb[ib * 3u + 0u], 0.0f, 1.0f),
                 std::clamp(u * rgb[ia * 3u + 1u] + t * rgb[ib * 3u + 1u], 0.0f, 1.0f),
                 std::clamp(u * rgb[ia * 3u + 2u] + t * rgb[ib * 3u + 2u], 0.0f, 1.0f)};
        }
        const uint32_t idx = static_cast<uint32_t>(mesh.positions.size());
        mesh.positions.push_back(p);
        mesh.colors.push_back(c);
        edge_vert_map.emplace(key, idx);
        return idx;
    };

    auto emit_tri_oriented = [&](uint32_t a, uint32_t b, uint32_t c,
                                 const std::array<float, 3>& grad_dir) {
        const auto& pa = mesh.positions[a];
        const auto& pb = mesh.positions[b];
        const auto& pc = mesh.positions[c];
        const float e1[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const float e2[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
        const float nx = e1[1] * e2[2] - e1[2] * e2[1];
        const float ny = e1[2] * e2[0] - e1[0] * e2[2];
        const float nz = e1[0] * e2[1] - e1[1] * e2[0];
        // Positive TSDF lies outside the surface -> outward normal points along +grad(TSDF).
        if (nx * grad_dir[0] + ny * grad_dir[1] + nz * grad_dir[2] >= 0.0f) {
            mesh.faces.push_back({a, b, c});
        } else {
            mesh.faces.push_back({a, c, b});
        }
    };

    for (uint32_t z = 0; z + 1 < res_z; ++z) {
        for (uint32_t y = 0; y + 1 < res_y; ++y) {
            for (uint32_t x = 0; x + 1 < res_x; ++x) {
                uint64_t ci[8];
                float cf[8];
                bool all_valid = true;
                bool any_neg = false, any_pos = false;
                for (int k = 0; k < 8; ++k) {
                    const uint64_t idx = vindex(x + kCubeVerts[k][0], y + kCubeVerts[k][1], z + kCubeVerts[k][2]);
                    if (weight[idx] < min_weight) { all_valid = false; break; }
                    ci[k] = idx;
                    const float f = tsdf[idx];
                    cf[k] = f;
                    if (f < 0.0f) any_neg = true;
                    else any_pos = true;
                }
                if (!all_valid || !any_neg || !any_pos) continue;

                std::array<float, 3> cp[8];
                for (int k = 0; k < 8; ++k) {
                    cp[k] = vpos(x + kCubeVerts[k][0], y + kCubeVerts[k][1], z + kCubeVerts[k][2]);
                }

                for (int ti = 0; ti < 6; ++ti) {
                    int inside[4], outside[4];
                    int ni = 0, no = 0;
                    for (int m = 0; m < 4; ++m) {
                        const int v = kTets[ti][m];
                        if (cf[v] < 0.0f) inside[ni++] = v;
                        else outside[no++] = v;
                    }
                    if (ni == 0 || ni == 4) continue;
                    // Orient using this tetrahedron's own inside -> outside direction.
                    std::array<float, 3> in_c = {0.0f, 0.0f, 0.0f}, out_c = {0.0f, 0.0f, 0.0f};
                    for (int m = 0; m < ni; ++m)
                        for (int k = 0; k < 3; ++k) in_c[k] += cp[inside[m]][k];
                    for (int m = 0; m < no; ++m)
                        for (int k = 0; k < 3; ++k) out_c[k] += cp[outside[m]][k];
                    const std::array<float, 3> tet_out = {
                        out_c[0] / float(no) - in_c[0] / float(ni),
                        out_c[1] / float(no) - in_c[1] / float(ni),
                        out_c[2] / float(no) - in_c[2] / float(ni),
                    };
                    if (ni == 1) {
                        const int a = inside[0];
                        const uint32_t v0 = interp_vert(ci[a], ci[outside[0]], cp[a], cp[outside[0]], cf[a], cf[outside[0]]);
                        const uint32_t v1 = interp_vert(ci[a], ci[outside[1]], cp[a], cp[outside[1]], cf[a], cf[outside[1]]);
                        const uint32_t v2 = interp_vert(ci[a], ci[outside[2]], cp[a], cp[outside[2]], cf[a], cf[outside[2]]);
                        emit_tri_oriented(v0, v1, v2, tet_out);
                    } else if (ni == 3) {
                        const int a = outside[0];
                        const uint32_t v0 = interp_vert(ci[a], ci[inside[0]], cp[a], cp[inside[0]], cf[a], cf[inside[0]]);
                        const uint32_t v1 = interp_vert(ci[a], ci[inside[1]], cp[a], cp[inside[1]], cf[a], cf[inside[1]]);
                        const uint32_t v2 = interp_vert(ci[a], ci[inside[2]], cp[a], cp[inside[2]], cf[a], cf[inside[2]]);
                        emit_tri_oriented(v0, v1, v2, tet_out);
                    } else {
                        // ni == 2, no == 2 -> quad split into 2 triangles.
                        const int i0 = inside[0], i1 = inside[1];
                        const int o0 = outside[0], o1 = outside[1];
                        const uint32_t a = interp_vert(ci[i0], ci[o0], cp[i0], cp[o0], cf[i0], cf[o0]);
                        const uint32_t b = interp_vert(ci[i0], ci[o1], cp[i0], cp[o1], cf[i0], cf[o1]);
                        const uint32_t c = interp_vert(ci[i1], ci[o1], cp[i1], cp[o1], cf[i1], cf[o1]);
                        const uint32_t d = interp_vert(ci[i1], ci[o0], cp[i1], cp[o0], cf[i1], cf[o0]);
                        emit_tri_oriented(a, b, c, tet_out);
                        emit_tri_oriented(a, c, d, tet_out);
                    }
                }
            }
        }
    }

    compute_vertex_normals(mesh);
    return mesh;
}

TriangleMesh extract_tsdf_mesh(
    MetalContext& ctx,
    MetalRasterizer& rast,
    const std::vector<CameraParams>& cams,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    const TSDFExtractConfig& cfg,
    const std::vector<PhotoBakeView>* photo_views) {
    const uint32_t P = rast.gaussian_count();
    if (P == 0u || cams.empty()) return TriangleMesh{};

    // Compute robust 5th..95th percentile AABB over opaque Gaussians.
    const float* xyz = rast.means3D_buf().data_as<float>();
    const float* op = rast.opacities_buf().data_as<float>();
    std::vector<float> xs, ys, zs;
    xs.reserve(P); ys.reserve(P); zs.reserve(P);
    for (uint32_t i = 0; i < P; ++i) {
        if (op[i] < -2.0f) continue;  // skip near-transparent floaters (sigmoid < ~0.12)
        const float x = xyz[i * 3u + 0u];
        const float y = xyz[i * 3u + 1u];
        const float z = xyz[i * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        xs.push_back(x); ys.push_back(y); zs.push_back(z);
    }
    if (xs.empty()) {
        for (uint32_t i = 0; i < P; ++i) {
            xs.push_back(xyz[i * 3u + 0u]);
            ys.push_back(xyz[i * 3u + 1u]);
            zs.push_back(xyz[i * 3u + 2u]);
        }
    }
    std::vector<float> x1 = xs, x2 = xs, y1 = ys, y2 = ys, z1 = zs, z2 = zs;
    float min_x = quantile_sorted(x1, 0.05f), max_x = quantile_sorted(x2, 0.95f);
    float min_y = quantile_sorted(y1, 0.05f), max_y = quantile_sorted(y2, 0.95f);
    float min_z = quantile_sorted(z1, 0.05f), max_z = quantile_sorted(z2, 0.95f);
    const float sx = std::max(max_x - min_x, 1.0e-3f);
    const float sy = std::max(max_y - min_y, 1.0e-3f);
    const float sz = std::max(max_z - min_z, 1.0e-3f);
    min_x -= 0.1f * sx; max_x += 0.1f * sx;
    min_y -= 0.1f * sy; max_y += 0.1f * sy;
    min_z -= 0.1f * sz; max_z += 0.1f * sz;

    const float ex = max_x - min_x;
    const float ey = max_y - min_y;
    const float ez = max_z - min_z;
    const float max_e = std::max({ex, ey, ez, 1.0e-3f});
    const uint32_t max_res = std::max(16u, cfg.resolution);
    const float voxel_size = max_e / float(max_res);
    const uint32_t res_x = std::max(8u, static_cast<uint32_t>(std::ceil(ex / voxel_size)));
    const uint32_t res_y = std::max(8u, static_cast<uint32_t>(std::ceil(ey / voxel_size)));
    const uint32_t res_z = std::max(8u, static_cast<uint32_t>(std::ceil(ez / voxel_size)));
    const uint64_t total_vox = uint64_t(res_x) * uint64_t(res_y) * uint64_t(res_z);

    MetalBuffer tsdf_buf = ctx.make_buffer(total_vox * sizeof(float));
    MetalBuffer weight_buf = ctx.make_buffer(total_vox * sizeof(float));
    MetalBuffer rgb_buf = ctx.make_buffer(total_vox * 3u * sizeof(float));
    std::fill_n(tsdf_buf.data_as<float>(), total_vox, 1.0f);
    std::memset(weight_buf.data(), 0, total_vox * sizeof(float));
    std::memset(rgb_buf.data(), 0, total_vox * 3u * sizeof(float));

    const uint32_t n_cams = static_cast<uint32_t>(cams.size());
    const uint32_t n_sel = std::min(n_cams, std::max(1u, cfg.max_views));
    const float trunc_dist = std::max(cfg.trunc_mult * voxel_size, 1.0e-4f);
    const float diag = std::sqrt(ex * ex + ey * ey + ez * ez);

    MetalBuffer color_chw, depth_buf;
    const bool was_float = rast.sh_rest_is_float();
    for (uint32_t s = 0; s < n_sel; ++s) {
        const uint32_t vi = (n_sel == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (n_cams - 1u)) / (n_sel - 1u));
        const uint32_t W = widths[vi];
        const uint32_t H = heights[vi];
        if (W == 0u || H == 0u) continue;

        float view_max_z = 0.0f;
        const float* vm = cams[vi].viewmatrix;
        for (int cx_i = 0; cx_i < 2; ++cx_i) {
            const float wx = cx_i ? max_x : min_x;
            for (int cy_i = 0; cy_i < 2; ++cy_i) {
                const float wy = cy_i ? max_y : min_y;
                for (int cz_i = 0; cz_i < 2; ++cz_i) {
                    const float wz = cz_i ? max_z : min_z;
                    const float pz = vm[2] * wx + vm[6] * wy + vm[10] * wz + vm[14];
                    view_max_z = std::max(view_max_z, pz);
                }
            }
        }
        if (view_max_z <= IGS_NEAR_PLANE) continue;
        const float max_depth = view_max_z + std::max(trunc_dist * 4.0f, diag);

        rast.forward_training_prepare(cams[vi], W, H, cfg.scale_modifier, color_chw, nullptr, false);
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_forward_training_render_depth(enc, W, H, cfg.bg, color_chw, depth_buf, nullptr);

        TSDFUniforms tu{};
        std::memcpy(tu.viewmatrix, cams[vi].viewmatrix, sizeof(tu.viewmatrix));
        tu.origin[0] = min_x; tu.origin[1] = min_y; tu.origin[2] = min_z;
        tu.voxel_size = voxel_size;
        tu.res_x = res_x; tu.res_y = res_y; tu.res_z = res_z;
        tu.width = W; tu.height = H;
        tu.focal_x = float(W) / (2.0f * cams[vi].tan_fovx);
        tu.focal_y = float(H) / (2.0f * cams[vi].tan_fovy);
        tu.cx = camera_cx_px(cams[vi], W);
        tu.cy = camera_cy_px(cams[vi], H);
        tu.trunc_dist = trunc_dist;
        tu.max_depth = max_depth;

        ctx.encode_compute(enc, "tsdf_integrate",
                           {depth_buf.binding(), color_chw.binding(),
                            tsdf_buf.binding(), weight_buf.binding(), rgb_buf.binding()},
                           {{&tu, sizeof(tu)}},
                           res_x, res_y, res_z, 8, 4, 4, true);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    }
    (void)was_float;

    TriangleMesh mesh = marching_cubes_tsdf(
        tsdf_buf.data_as<float>(), weight_buf.data_as<float>(), rgb_buf.data_as<float>(),
        res_x, res_y, res_z, {min_x, min_y, min_z}, voxel_size, cfg.min_weight);
    if (cfg.target_faces > 0u && mesh.faces.size() > cfg.target_faces) {
        decimate_mesh_qem(mesh, cfg.target_faces);
    }
    if (cfg.bake_texture && !mesh.faces.empty()) {
        if (cfg.photo_project) {
            std::vector<PhotoBakeView> sel_views;
            std::vector<std::vector<float>> rendered_imgs;
            const uint32_t max_pv = std::max(1u, cfg.photo_views);
            if (photo_views && !photo_views->empty()) {
                const uint32_t nv = static_cast<uint32_t>(photo_views->size());
                const uint32_t ns = std::min(nv, max_pv);
                sel_views.reserve(ns);
                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t vi = (ns == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (nv - 1u)) / (ns - 1u));
                    const auto& pv = (*photo_views)[vi];
                    if (pv.width > 0u && pv.height > 0u && (pv.rgb_chw_u8 || pv.rgb_chw_f32)) {
                        sel_views.push_back(pv);
                    }
                }
            } else {
                const uint32_t ns = std::min(n_cams, max_pv);
                sel_views.reserve(ns);
                rendered_imgs.reserve(ns);
                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t vi = (ns == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (n_cams - 1u)) / (ns - 1u));
                    if (widths[vi] == 0u || heights[vi] == 0u) continue;
                    rendered_imgs.emplace_back();
                    rast.render_to_buffer(cams[vi], widths[vi], heights[vi], cfg.bg, cfg.scale_modifier, rendered_imgs.back());
                    PhotoBakeView pv{};
                    pv.cam = cams[vi];
                    pv.width = widths[vi];
                    pv.height = heights[vi];
                    pv.rgb_chw_f32 = rendered_imgs.back().data();
                    sel_views.push_back(pv);
                }
            }
            bake_mesh_uv_atlas_multiview(
                ctx, mesh, sel_views, cfg.atlas_res,
                rgb_buf.data_as<float>(), weight_buf.data_as<float>(),
                res_x, res_y, res_z, {min_x, min_y, min_z}, voxel_size);
        } else {
            bake_mesh_uv_atlas(
                mesh, cfg.atlas_res,
                rgb_buf.data_as<float>(), weight_buf.data_as<float>(),
                res_x, res_y, res_z, {min_x, min_y, min_z}, voxel_size);
        }
    }
    return mesh;
}

namespace {

struct Quadric {
    // Symmetric 4x4 matrix upper triangle:
    // [q0 q1 q2 q3]
    // [   q4 q5 q6]
    // [      q7 q8]
    // [         q9]
    double q[10] = {};

    void add_plane(double a, double b, double c, double d, double w = 1.0) {
        q[0] += w * a * a; q[1] += w * a * b; q[2] += w * a * c; q[3] += w * a * d;
        q[4] += w * b * b; q[5] += w * b * c; q[6] += w * b * d;
        q[7] += w * c * c; q[8] += w * c * d;
        q[9] += w * d * d;
    }

    Quadric operator+(const Quadric& o) const {
        Quadric r;
        for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
        return r;
    }

    double evaluate(double x, double y, double z) const {
        return q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
             + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
             + q[7] * z * z + 2.0 * q[8] * z
             + q[9];
    }

    bool solve_optimal(double out[3]) const {
        const double a00 = q[0], a01 = q[1], a02 = q[2];
        const double a11 = q[4], a12 = q[5], a22 = q[7];
        const double b0 = -q[3], b1 = -q[6], b2 = -q[8];
        const double c00 = a11 * a22 - a12 * a12;
        const double c01 = a02 * a12 - a01 * a22;
        const double c02 = a01 * a12 - a02 * a11;
        const double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (!std::isfinite(det) || std::fabs(det) < 1.0e-12) return false;
        const double inv = 1.0 / det;
        const double c11 = a00 * a22 - a02 * a02;
        const double c12 = a01 * a02 - a00 * a12;
        const double c22 = a00 * a11 - a01 * a01;
        out[0] = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
        out[1] = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
        out[2] = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
        return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
    }
};

struct QemEdgeItem {
    double cost = 0.0;
    uint32_t u = 0;
    uint32_t v = 0;
    uint32_t vu = 0;
    uint32_t vv = 0;
    std::array<double, 3> p_opt = {0.0, 0.0, 0.0};
    bool operator>(const QemEdgeItem& o) const { return cost > o.cost; }
};

void face_normal_vec(const std::array<float, 3>& a,
                     const std::array<float, 3>& b,
                     const std::array<float, 3>& c,
                     double out[3], double& out_area2) {
    const double e1x = double(b[0]) - double(a[0]);
    const double e1y = double(b[1]) - double(a[1]);
    const double e1z = double(b[2]) - double(a[2]);
    const double e2x = double(c[0]) - double(a[0]);
    const double e2y = double(c[1]) - double(a[1]);
    const double e2z = double(c[2]) - double(a[2]);
    out[0] = e1y * e2z - e1z * e2y;
    out[1] = e1z * e2x - e1x * e2z;
    out[2] = e1x * e2y - e1y * e2x;
    out_area2 = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
    if (out_area2 > 1.0e-18) {
        out[0] /= out_area2; out[1] /= out_area2; out[2] /= out_area2;
    }
}

std::vector<uint8_t> encode_rgb8_jpeg(const uint8_t* rgb, uint32_t width, uint32_t height, float quality) {
    @autoreleasepool {
        const size_t n = size_t(width) * size_t(height);
        std::vector<uint8_t> rgba(n * 4u, 255u);
        for (size_t i = 0; i < n; ++i) {
            rgba[4u * i + 0u] = rgb[3u * i + 0u];
            rgba[4u * i + 1u] = rgb[3u * i + 1u];
            rgba[4u * i + 2u] = rgb[3u * i + 2u];
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
        CGImageRef img = CGImageCreate(
            width, height, 8, 32, size_t(width) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast),
            prov, nullptr, false, kCGRenderingIntentDefault);
        NSMutableData* out_data = [NSMutableData data];
        CGImageDestinationRef dest = CGImageDestinationCreateWithData(
            (__bridge CFMutableDataRef)out_data,
            (__bridge CFStringRef)UTTypeJPEG.identifier,
            1, nullptr);
        if (!dest) {
            CGImageRelease(img);
            CGDataProviderRelease(prov);
            CGColorSpaceRelease(cs);
            throw std::runtime_error("Failed creating JPEG destination for mesh UV atlas");
        }
        NSDictionary* opts = @{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality: @(quality)};
        CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)opts);
        const bool ok = CGImageDestinationFinalize(dest);
        CFRelease(dest);
        CGImageRelease(img);
        CGDataProviderRelease(prov);
        CGColorSpaceRelease(cs);
        if (!ok) throw std::runtime_error("Failed encoding JPEG mesh UV atlas");
        const uint8_t* ptr = static_cast<const uint8_t*>([out_data bytes]);
        return std::vector<uint8_t>(ptr, ptr + [out_data length]);
    }
}

void write_zip_entry_aligned(std::vector<uint8_t>& zip,
                             const std::string& fname,
                             const uint8_t* data, size_t len,
                             uint32_t& out_crc, uint32_t& out_local_off) {
    out_local_off = static_cast<uint32_t>(zip.size());
    out_crc = static_cast<uint32_t>(crc32(0L, reinterpret_cast<const Bytef*>(data), static_cast<uInt>(len)));
    const uint32_t data_size = static_cast<uint32_t>(len);
    const size_t base_hdr = zip.size() + 30u + fname.size();
    size_t extra_len = 0u;
    if ((base_hdr % 64u) != 0u) {
        size_t need = 64u - (base_hdr % 64u);
        if (need < 4u) need += 64u;
        extra_len = need;
    }
    append_le32(zip, 0x04034B50u);
    append_le16(zip, 20u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);  // STORE
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le32(zip, out_crc);
    append_le32(zip, data_size);
    append_le32(zip, data_size);
    append_le16(zip, uint16_t(fname.size()));
    append_le16(zip, uint16_t(extra_len));
    append_bytes(zip, fname.data(), fname.size());
    if (extra_len >= 4u) {
        append_le16(zip, 0x1986u);
        append_le16(zip, uint16_t(extra_len - 4u));
        for (size_t i = 4u; i < extra_len; ++i) zip.push_back(0u);
    }
    append_bytes(zip, data, len);
}

void write_zip_cd_entry(std::vector<uint8_t>& zip,
                        const std::string& fname,
                        uint32_t crc, uint32_t data_size, uint32_t local_off) {
    append_le32(zip, 0x02014B50u);
    append_le16(zip, 20u);
    append_le16(zip, 20u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);  // STORE
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le32(zip, crc);
    append_le32(zip, data_size);
    append_le32(zip, data_size);
    append_le16(zip, uint16_t(fname.size()));
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le32(zip, 0u);
    append_le32(zip, local_off);
    append_bytes(zip, fname.data(), fname.size());
}

}  // namespace

void decimate_mesh_qem(TriangleMesh& mesh, uint32_t target_faces) {
    const uint32_t orig_f = static_cast<uint32_t>(mesh.faces.size());
    const uint32_t nv = static_cast<uint32_t>(mesh.positions.size());
    if (target_faces == 0u || orig_f <= target_faces || nv < 4u) return;

    const bool has_colors = (mesh.colors.size() == nv);
    std::vector<Quadric> quadrics(nv);
    std::vector<std::vector<uint32_t>> vert_faces(nv);
    std::vector<uint8_t> face_alive(orig_f, 1u);
    std::vector<uint8_t> vert_alive(nv, 1u);
    std::vector<uint32_t> vert_ver(nv, 0u);

    std::unordered_map<uint64_t, uint32_t> edge_face_count;
    edge_face_count.reserve(size_t(orig_f) * 2u);
    std::unordered_map<uint64_t, uint32_t> edge_single_face;
    edge_single_face.reserve(size_t(orig_f));

    for (uint32_t fi = 0; fi < orig_f; ++fi) {
        const auto& f = mesh.faces[fi];
        if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) {
            face_alive[fi] = 0u;
            continue;
        }
        double n[3], area2 = 0.0;
        face_normal_vec(mesh.positions[f[0]], mesh.positions[f[1]], mesh.positions[f[2]], n, area2);
        if (area2 > 1.0e-18) {
            const auto& p0 = mesh.positions[f[0]];
            const double d = -(n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2]);
            for (int k = 0; k < 3; ++k) {
                quadrics[f[k]].add_plane(n[0], n[1], n[2], d, 1.0);
                vert_faces[f[k]].push_back(fi);
            }
        } else {
            for (int k = 0; k < 3; ++k) vert_faces[f[k]].push_back(fi);
        }
        for (int k = 0; k < 3; ++k) {
            const uint64_t ek = pack_edge_key(f[k], f[(k + 1) % 3]);
            const uint32_t cnt = ++edge_face_count[ek];
            if (cnt == 1u) edge_single_face[ek] = fi;
        }
    }

    // Add perpendicular penalty planes on open boundary edges to preserve silhouettes.
    for (const auto& [ek, cnt] : edge_face_count) {
        if (cnt != 1u) continue;
        const uint32_t a = static_cast<uint32_t>(ek >> 32);
        const uint32_t b = static_cast<uint32_t>(ek & 0xFFFFFFFFull);
        const uint32_t fi = edge_single_face[ek];
        const auto& f = mesh.faces[fi];
        double fn[3], fa2 = 0.0;
        face_normal_vec(mesh.positions[f[0]], mesh.positions[f[1]], mesh.positions[f[2]], fn, fa2);
        if (fa2 <= 1.0e-18) continue;
        const double ex = double(mesh.positions[b][0]) - double(mesh.positions[a][0]);
        const double ey = double(mesh.positions[b][1]) - double(mesh.positions[a][1]);
        const double ez = double(mesh.positions[b][2]) - double(mesh.positions[a][2]);
        double bn[3] = {
            ey * fn[2] - ez * fn[1],
            ez * fn[0] - ex * fn[2],
            ex * fn[1] - ey * fn[0],
        };
        const double bl = std::sqrt(bn[0] * bn[0] + bn[1] * bn[1] + bn[2] * bn[2]);
        if (bl < 1.0e-12) continue;
        bn[0] /= bl; bn[1] /= bl; bn[2] /= bl;
        const double bd = -(bn[0] * mesh.positions[a][0] + bn[1] * mesh.positions[a][1] + bn[2] * mesh.positions[a][2]);
        quadrics[a].add_plane(bn[0], bn[1], bn[2], bd, 100.0);
        quadrics[b].add_plane(bn[0], bn[1], bn[2], bd, 100.0);
    }

    auto make_edge_item = [&](uint32_t a, uint32_t b) -> QemEdgeItem {
        if (a > b) std::swap(a, b);
        const Quadric Q = quadrics[a] + quadrics[b];
        const auto& pa = mesh.positions[a];
        const auto& pb = mesh.positions[b];
        const double elen = std::sqrt(
            std::pow(double(pa[0]) - double(pb[0]), 2) +
            std::pow(double(pa[1]) - double(pb[1]), 2) +
            std::pow(double(pa[2]) - double(pb[2]), 2));

        std::array<double, 3> p_best = {
            0.5 * (double(pa[0]) + double(pb[0])),
            0.5 * (double(pa[1]) + double(pb[1])),
            0.5 * (double(pa[2]) + double(pb[2])),
        };
        double c_best = Q.evaluate(p_best[0], p_best[1], p_best[2]);
        const double ca = Q.evaluate(pa[0], pa[1], pa[2]);
        if (ca < c_best) { c_best = ca; p_best = {pa[0], pa[1], pa[2]}; }
        const double cb = Q.evaluate(pb[0], pb[1], pb[2]);
        if (cb < c_best) { c_best = cb; p_best = {pb[0], pb[1], pb[2]}; }

        double p_opt[3];
        if (Q.solve_optimal(p_opt)) {
            const double mx = 0.5 * (double(pa[0]) + double(pb[0]));
            const double my = 0.5 * (double(pa[1]) + double(pb[1]));
            const double mz = 0.5 * (double(pa[2]) + double(pb[2]));
            const double dmid = std::sqrt((p_opt[0] - mx) * (p_opt[0] - mx) +
                                          (p_opt[1] - my) * (p_opt[1] - my) +
                                          (p_opt[2] - mz) * (p_opt[2] - mz));
            if (dmid <= 2.5 * std::max(elen, 1.0e-6)) {
                const double co = Q.evaluate(p_opt[0], p_opt[1], p_opt[2]);
                if (co < c_best) {
                    c_best = co;
                    p_best = {p_opt[0], p_opt[1], p_opt[2]};
                }
            }
        }
        return {std::max(0.0, c_best), a, b, vert_ver[a], vert_ver[b], p_best};
    };

    std::priority_queue<QemEdgeItem, std::vector<QemEdgeItem>, std::greater<QemEdgeItem>> pq;
    for (const auto& [ek, _] : edge_face_count) {
        const uint32_t a = static_cast<uint32_t>(ek >> 32);
        const uint32_t b = static_cast<uint32_t>(ek & 0xFFFFFFFFull);
        if (a != b) pq.push(make_edge_item(a, b));
    }

    uint32_t alive_faces = 0u;
    for (uint8_t a : face_alive) alive_faces += a;

    std::vector<uint32_t> nbr_scratch;
    while (alive_faces > target_faces && !pq.empty()) {
        const QemEdgeItem item = pq.top();
        pq.pop();
        const uint32_t u = item.u, v = item.v;
        if (!vert_alive[u] || !vert_alive[v] || u == v) continue;
        if (item.vu != vert_ver[u] || item.vv != vert_ver[v]) continue;

        const std::array<float, 3> p_new = {
            static_cast<float>(item.p_opt[0]),
            static_cast<float>(item.p_opt[1]),
            static_cast<float>(item.p_opt[2]),
        };

        // Check for triangle normal flips before committing collapse.
        bool flip = false;
        auto check_side = [&](uint32_t side, uint32_t other) {
            for (uint32_t fi : vert_faces[side]) {
                if (!face_alive[fi]) continue;
                const auto f = mesh.faces[fi];
                if (f[0] == other || f[1] == other || f[2] == other) continue;  // will vanish
                double n_old[3], a_old = 0.0;
                face_normal_vec(mesh.positions[f[0]], mesh.positions[f[1]], mesh.positions[f[2]], n_old, a_old);
                if (a_old <= 1.0e-18) continue;
                auto np0 = (f[0] == side) ? p_new : mesh.positions[f[0]];
                auto np1 = (f[1] == side) ? p_new : mesh.positions[f[1]];
                auto np2 = (f[2] == side) ? p_new : mesh.positions[f[2]];
                double n_new[3], a_new = 0.0;
                face_normal_vec(np0, np1, np2, n_new, a_new);
                if (a_new <= 1.0e-12 || a_new < 1.0e-4 * a_old ||
                    (n_old[0] * n_new[0] + n_old[1] * n_new[1] + n_old[2] * n_new[2]) < 0.2) {
                    flip = true;
                    return;
                }
            }
        };
        check_side(u, v);
        if (!flip) check_side(v, u);
        if (flip) continue;

        // Blend vertex color by relative distance to u and v.
        if (has_colors) {
            const auto& pu = mesh.positions[u];
            const auto& pv = mesh.positions[v];
            const double du = std::sqrt(std::pow(p_new[0] - pu[0], 2) + std::pow(p_new[1] - pu[1], 2) + std::pow(p_new[2] - pu[2], 2));
            const double dv = std::sqrt(std::pow(p_new[0] - pv[0], 2) + std::pow(p_new[1] - pv[1], 2) + std::pow(p_new[2] - pv[2], 2));
            const float t = (du + dv > 1.0e-12) ? static_cast<float>(du / (du + dv)) : 0.5f;
            for (int k = 0; k < 3; ++k) {
                mesh.colors[u][k] = (1.0f - t) * mesh.colors[u][k] + t * mesh.colors[v][k];
            }
        }

        mesh.positions[u] = p_new;
        quadrics[u] = quadrics[u] + quadrics[v];
        vert_alive[v] = 0u;
        ++vert_ver[u];

        // Redirect faces from v to u and remove degenerate faces.
        for (uint32_t fi : vert_faces[v]) {
            if (!face_alive[fi]) continue;
            auto& f = mesh.faces[fi];
            for (int k = 0; k < 3; ++k) {
                if (f[k] == v) f[k] = u;
            }
            if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) {
                face_alive[fi] = 0u;
                --alive_faces;
            } else {
                vert_faces[u].push_back(fi);
            }
        }
        vert_faces[v].clear();

        // Compact vert_faces[u] and deduplicate neighbor edges.
        nbr_scratch.clear();
        size_t write_i = 0u;
        for (size_t ri = 0u; ri < vert_faces[u].size(); ++ri) {
            const uint32_t fi = vert_faces[u][ri];
            if (!face_alive[fi]) continue;
            const auto& f = mesh.faces[fi];
            if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) {
                face_alive[fi] = 0u;
                --alive_faces;
                continue;
            }
            bool dup = false;
            for (size_t j = 0u; j < write_i; ++j) {
                if (vert_faces[u][j] == fi) { dup = true; break; }
            }
            if (!dup) {
                vert_faces[u][write_i++] = fi;
                for (int k = 0; k < 3; ++k) {
                    if (f[k] != u && vert_alive[f[k]]) nbr_scratch.push_back(f[k]);
                }
            }
        }
        vert_faces[u].resize(write_i);
        std::sort(nbr_scratch.begin(), nbr_scratch.end());
        nbr_scratch.erase(std::unique(nbr_scratch.begin(), nbr_scratch.end()), nbr_scratch.end());
        for (uint32_t nb : nbr_scratch) {
            pq.push(make_edge_item(u, nb));
        }
    }

    // Compact surviving vertices & faces.
    std::vector<uint32_t> remap(nv, 0xFFFFFFFFu);
    TriangleMesh out;
    out.positions.reserve(nv);
    if (has_colors) out.colors.reserve(nv);
    out.faces.reserve(alive_faces);
    for (uint32_t fi = 0; fi < orig_f; ++fi) {
        if (!face_alive[fi]) continue;
        std::array<uint32_t, 3> nf{};
        for (int k = 0; k < 3; ++k) {
            const uint32_t ov = mesh.faces[fi][k];
            if (remap[ov] == 0xFFFFFFFFu) {
                remap[ov] = static_cast<uint32_t>(out.positions.size());
                out.positions.push_back(mesh.positions[ov]);
                if (has_colors) out.colors.push_back(mesh.colors[ov]);
            }
            nf[k] = remap[ov];
        }
        if (nf[0] != nf[1] && nf[1] != nf[2] && nf[2] != nf[0]) {
            out.faces.push_back(nf);
        }
    }
    compute_vertex_normals(out);
    mesh = std::move(out);
}

void bake_mesh_uv_atlas(
    TriangleMesh& mesh,
    uint32_t atlas_res,
    const float* tsdf_rgb,
    const float* tsdf_weight,
    uint32_t res_x, uint32_t res_y, uint32_t res_z,
    const std::array<float, 3>& origin,
    float voxel_size) {
    const size_t nf = mesh.faces.size();
    if (nf == 0u || mesh.positions.empty()) return;

    const bool has_colors = (mesh.colors.size() == mesh.positions.size());
    const bool has_normals = (mesh.normals.size() == mesh.positions.size());
    const bool has_tsdf = (tsdf_rgb != nullptr && tsdf_weight != nullptr &&
                           res_x >= 2u && res_y >= 2u && res_z >= 2u && voxel_size > 0.0f);

    const uint32_t num_cells = static_cast<uint32_t>((nf + 1u) / 2u);
    const uint32_t grid_n = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(double(num_cells)))));
    uint32_t res = std::max(64u, atlas_res);
    if (res < grid_n * 4u && grid_n * 4u <= 4096u) {
        res = grid_n * 4u;
    }
    const float cell_f = float(res) / float(grid_n);
    const float pad = std::min(1.25f, std::max(0.5f, 0.10f * cell_f));
    const float diag_pad = pad * 1.41421356f;

    // Unweld vertices so every triangle owns its own UV right-triangle island.
    TriangleMesh out;
    out.positions.resize(nf * 3u);
    out.normals.resize(nf * 3u);
    out.colors.resize(nf * 3u);
    out.uvs.resize(nf * 3u);
    out.faces.resize(nf);

    std::vector<float> img_rgb(size_t(res) * size_t(res) * 3u, 0.0f);
    std::vector<uint8_t> valid(size_t(res) * size_t(res), 0u);

    auto sample_tsdf_color = [&](const std::array<float, 3>& p, std::array<float, 3>& c_out) -> bool {
        if (!has_tsdf) return false;
        const float gx = (p[0] - origin[0]) / voxel_size - 0.5f;
        const float gy = (p[1] - origin[1]) / voxel_size - 0.5f;
        const float gz = (p[2] - origin[2]) / voxel_size - 0.5f;
        const int x0 = std::clamp(int(std::floor(gx)), 0, int(res_x) - 2);
        const int y0 = std::clamp(int(std::floor(gy)), 0, int(res_y) - 2);
        const int z0 = std::clamp(int(std::floor(gz)), 0, int(res_z) - 2);
        const float fx = std::clamp(gx - float(x0), 0.0f, 1.0f);
        const float fy = std::clamp(gy - float(y0), 0.0f, 1.0f);
        const float fz = std::clamp(gz - float(z0), 0.0f, 1.0f);
        float wsum = 0.0f, cr = 0.0f, cg = 0.0f, cb = 0.0f;
        for (int dz = 0; dz < 2; ++dz) {
            const float wz = dz ? fz : (1.0f - fz);
            for (int dy = 0; dy < 2; ++dy) {
                const float wy = dy ? fy : (1.0f - fy);
                for (int dx = 0; dx < 2; ++dx) {
                    const float wx = dx ? fx : (1.0f - fx);
                    const uint64_t idx = (uint64_t(z0 + dz) * uint64_t(res_y) + uint64_t(y0 + dy)) * uint64_t(res_x) + uint64_t(x0 + dx);
                    const float vw = tsdf_weight[idx];
                    if (vw <= 1.0e-5f) continue;
                    const float wt = wx * wy * wz * vw;
                    wsum += wt;
                    cr += wt * tsdf_rgb[idx * 3u + 0u];
                    cg += wt * tsdf_rgb[idx * 3u + 1u];
                    cb += wt * tsdf_rgb[idx * 3u + 2u];
                }
            }
        }
        if (wsum <= 1.0e-5f) return false;
        c_out = {std::clamp(cr / wsum, 0.0f, 1.0f),
                 std::clamp(cg / wsum, 0.0f, 1.0f),
                 std::clamp(cb / wsum, 0.0f, 1.0f)};
        return true;
    };

    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& f = mesh.faces[fi];
        const size_t base = fi * 3u;
        out.faces[fi] = {uint32_t(base), uint32_t(base + 1u), uint32_t(base + 2u)};
        for (int k = 0; k < 3; ++k) {
            out.positions[base + k] = mesh.positions[f[k]];
            out.normals[base + k] = has_normals ? mesh.normals[f[k]] : std::array<float, 3>{0.0f, 1.0f, 0.0f};
            out.colors[base + k] = has_colors ? mesh.colors[f[k]] : std::array<float, 3>{0.8f, 0.8f, 0.8f};
        }

        const uint32_t cell = static_cast<uint32_t>(fi / 2u);
        const uint32_t cx = cell % grid_n;
        const uint32_t cy = cell / grid_n;
        const float x0 = float(cx) * cell_f;
        const float y0 = float(cy) * cell_f;
        const float x1 = x0 + cell_f;
        const float y1 = y0 + cell_f;

        float tx[3], ty[3];
        if ((fi & 1u) == 0u) {
            // Lower-left right triangle (in top-left image pixel coords).
            tx[0] = x0 + pad; tx[1] = std::max(x0 + pad + 0.5f, x1 - pad - diag_pad); tx[2] = x0 + pad;
            ty[0] = y0 + pad; ty[1] = y0 + pad; ty[2] = std::max(y0 + pad + 0.5f, y1 - pad - diag_pad);
        } else {
            // Upper-right right triangle.
            tx[0] = x1 - pad; tx[1] = std::min(x1 - pad - 0.5f, x0 + pad + diag_pad); tx[2] = x1 - pad;
            ty[0] = y1 - pad; ty[1] = y1 - pad; ty[2] = std::min(y1 - pad - 0.5f, y0 + pad + diag_pad);
        }
        for (int k = 0; k < 3; ++k) {
            const float u = std::clamp(tx[k] / float(res), 0.0f, 1.0f);
            const float v_top = std::clamp(ty[k] / float(res), 0.0f, 1.0f);
            // Store UV in bottom-left convention (USDZ native; GLB flips to 1 - v).
            out.uvs[base + k] = {u, 1.0f - v_top};
        }

        // Rasterize triangle in top-left image pixel coordinates.
        const int min_px = std::clamp(int(std::floor(std::min({tx[0], tx[1], tx[2]}))), 0, int(res) - 1);
        const int max_px = std::clamp(int(std::ceil(std::max({tx[0], tx[1], tx[2]}))), 0, int(res) - 1);
        const int min_py = std::clamp(int(std::floor(std::min({ty[0], ty[1], ty[2]}))), 0, int(res) - 1);
        const int max_py = std::clamp(int(std::ceil(std::max({ty[0], ty[1], ty[2]}))), 0, int(res) - 1);
        const float denom = (ty[1] - ty[2]) * (tx[0] - tx[2]) + (tx[2] - tx[1]) * (ty[0] - ty[2]);
        const bool deg_tri = (std::fabs(denom) < 1.0e-6f);
        bool wrote_any = false;

        for (int py = min_py; py <= max_py; ++py) {
            for (int px = min_px; px <= max_px; ++px) {
                const float cxp = float(px) + 0.5f;
                const float cyp = float(py) + 0.5f;
                float b0 = 1.0f / 3.0f, b1 = 1.0f / 3.0f, b2 = 1.0f / 3.0f;
                if (!deg_tri) {
                    b0 = ((ty[1] - ty[2]) * (cxp - tx[2]) + (tx[2] - tx[1]) * (cyp - ty[2])) / denom;
                    b1 = ((ty[2] - ty[0]) * (cxp - tx[2]) + (tx[0] - tx[2]) * (cyp - ty[2])) / denom;
                    b2 = 1.0f - b0 - b1;
                    if (b0 < -0.05f || b1 < -0.05f || b2 < -0.05f) continue;
                    b0 = std::max(0.0f, b0); b1 = std::max(0.0f, b1); b2 = std::max(0.0f, b2);
                    const float bs = b0 + b1 + b2;
                    if (bs > 0.0f) { b0 /= bs; b1 /= bs; b2 /= bs; }
                }
                const std::array<float, 3> wp = {
                    b0 * out.positions[base][0] + b1 * out.positions[base + 1][0] + b2 * out.positions[base + 2][0],
                    b0 * out.positions[base][1] + b1 * out.positions[base + 1][1] + b2 * out.positions[base + 2][1],
                    b0 * out.positions[base][2] + b1 * out.positions[base + 1][2] + b2 * out.positions[base + 2][2],
                };
                std::array<float, 3> c{};
                if (!sample_tsdf_color(wp, c)) {
                    c = {
                        b0 * out.colors[base][0] + b1 * out.colors[base + 1][0] + b2 * out.colors[base + 2][0],
                        b0 * out.colors[base][1] + b1 * out.colors[base + 1][1] + b2 * out.colors[base + 2][1],
                        b0 * out.colors[base][2] + b1 * out.colors[base + 1][2] + b2 * out.colors[base + 2][2],
                    };
                }
                const size_t pidx = size_t(py) * size_t(res) + size_t(px);
                img_rgb[pidx * 3u + 0u] = c[0];
                img_rgb[pidx * 3u + 1u] = c[1];
                img_rgb[pidx * 3u + 2u] = c[2];
                valid[pidx] = 1u;
                wrote_any = true;
            }
        }
        if (!wrote_any) {
            const int px = std::clamp(int((tx[0] + tx[1] + tx[2]) / 3.0f), 0, int(res) - 1);
            const int py = std::clamp(int((ty[0] + ty[1] + ty[2]) / 3.0f), 0, int(res) - 1);
            const size_t pidx = size_t(py) * size_t(res) + size_t(px);
            const std::array<float, 3> wp = {
                (out.positions[base][0] + out.positions[base + 1][0] + out.positions[base + 2][0]) / 3.0f,
                (out.positions[base][1] + out.positions[base + 1][1] + out.positions[base + 2][1]) / 3.0f,
                (out.positions[base][2] + out.positions[base + 1][2] + out.positions[base + 2][2]) / 3.0f,
            };
            std::array<float, 3> c{};
            if (!sample_tsdf_color(wp, c)) {
                c = {
                    (out.colors[base][0] + out.colors[base + 1][0] + out.colors[base + 2][0]) / 3.0f,
                    (out.colors[base][1] + out.colors[base + 1][1] + out.colors[base + 2][1]) / 3.0f,
                    (out.colors[base][2] + out.colors[base + 1][2] + out.colors[base + 2][2]) / 3.0f,
                };
            }
            img_rgb[pidx * 3u + 0u] = c[0];
            img_rgb[pidx * 3u + 1u] = c[1];
            img_rgb[pidx * 3u + 2u] = c[2];
            valid[pidx] = 1u;
        }
    }

    // 2-pass 8-neighbor gutter dilation so mip/bilinear filtering never samples black seams.
    std::vector<float> next_rgb = img_rgb;
    std::vector<uint8_t> next_valid = valid;
    for (int pass = 0; pass < 2; ++pass) {
        next_rgb = img_rgb;
        next_valid = valid;
        for (uint32_t y = 0; y < res; ++y) {
            for (uint32_t x = 0; x < res; ++x) {
                const size_t idx = size_t(y) * size_t(res) + size_t(x);
                if (valid[idx]) continue;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = int(y) + dy;
                    if (ny < 0 || ny >= int(res)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = int(x) + dx;
                        if (nx < 0 || nx >= int(res) || (dx == 0 && dy == 0)) continue;
                        const size_t nidx = size_t(ny) * size_t(res) + size_t(nx);
                        if (!valid[nidx]) continue;
                        r += img_rgb[nidx * 3u + 0u];
                        g += img_rgb[nidx * 3u + 1u];
                        b += img_rgb[nidx * 3u + 2u];
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    next_rgb[idx * 3u + 0u] = r / float(cnt);
                    next_rgb[idx * 3u + 1u] = g / float(cnt);
                    next_rgb[idx * 3u + 2u] = b / float(cnt);
                    next_valid[idx] = 1u;
                }
            }
        }
        img_rgb.swap(next_rgb);
        valid.swap(next_valid);
    }

    std::vector<uint8_t> rgb_u8(size_t(res) * size_t(res) * 3u, 0u);
    for (size_t i = 0; i < img_rgb.size(); ++i) {
        rgb_u8[i] = static_cast<uint8_t>(std::clamp(std::lround(img_rgb[i] * 255.0f), 0L, 255L));
    }
    out.texture_encoded = encode_rgb8_jpeg(rgb_u8.data(), res, res, 0.88f);
    out.texture_mime = "image/jpeg";
    mesh = std::move(out);
}

void bake_mesh_uv_atlas_multiview(
    MetalContext& ctx,
    TriangleMesh& mesh,
    const std::vector<PhotoBakeView>& views,
    uint32_t atlas_res,
    const float* tsdf_rgb,
    const float* tsdf_weight,
    uint32_t res_x, uint32_t res_y, uint32_t res_z,
    const std::array<float, 3>& origin,
    float voxel_size) {
    const size_t nf = mesh.faces.size();
    if (nf == 0u || mesh.positions.empty()) return;
    if (views.empty()) {
        bake_mesh_uv_atlas(mesh, atlas_res, tsdf_rgb, tsdf_weight, res_x, res_y, res_z, origin, voxel_size);
        return;
    }

    const bool has_colors = (mesh.colors.size() == mesh.positions.size());
    const bool has_normals = (mesh.normals.size() == mesh.positions.size());
    const bool has_tsdf = (tsdf_rgb != nullptr && tsdf_weight != nullptr &&
                           res_x >= 2u && res_y >= 2u && res_z >= 2u && voxel_size > 0.0f);

    const uint32_t num_cells = static_cast<uint32_t>((nf + 1u) / 2u);
    const uint32_t grid_n = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(double(num_cells)))));
    uint32_t res = std::max(64u, atlas_res);
    if (res < grid_n * 4u && grid_n * 4u <= 4096u) {
        res = grid_n * 4u;
    }
    const float cell_f = float(res) / float(grid_n);
    const float pad = std::min(1.25f, std::max(0.5f, 0.10f * cell_f));
    const float diag_pad = pad * 1.41421356f;
    const size_t atlas_px = size_t(res) * size_t(res);

    TriangleMesh out;
    out.positions.resize(nf * 3u);
    out.normals.resize(nf * 3u);
    out.colors.resize(nf * 3u);
    out.uvs.resize(nf * 3u);
    out.faces.resize(nf);

    MetalBuffer atlas_pos_buf = ctx.make_buffer(atlas_px * sizeof(float) * 4u);
    MetalBuffer atlas_norm_buf = ctx.make_buffer(atlas_px * sizeof(float) * 4u);
    MetalBuffer atlas_acc_buf = ctx.make_buffer(atlas_px * sizeof(float) * 4u);
    std::memset(atlas_pos_buf.data(), 0, atlas_px * sizeof(float) * 4u);
    std::memset(atlas_norm_buf.data(), 0, atlas_px * sizeof(float) * 4u);
    std::memset(atlas_acc_buf.data(), 0, atlas_px * sizeof(float) * 4u);
    float* ap_ptr = atlas_pos_buf.data_as<float>();
    float* an_ptr = atlas_norm_buf.data_as<float>();

    std::vector<float> fallback_rgb(atlas_px * 3u, 0.0f);
    std::vector<uint8_t> valid(atlas_px, 0u);
    std::vector<float> tri_verts(nf * 9u);

    auto sample_tsdf_color = [&](const std::array<float, 3>& p, std::array<float, 3>& c_out) -> bool {
        if (!has_tsdf) return false;
        const float gx = (p[0] - origin[0]) / voxel_size - 0.5f;
        const float gy = (p[1] - origin[1]) / voxel_size - 0.5f;
        const float gz = (p[2] - origin[2]) / voxel_size - 0.5f;
        const int x0 = std::clamp(int(std::floor(gx)), 0, int(res_x) - 2);
        const int y0 = std::clamp(int(std::floor(gy)), 0, int(res_y) - 2);
        const int z0 = std::clamp(int(std::floor(gz)), 0, int(res_z) - 2);
        const float fx = std::clamp(gx - float(x0), 0.0f, 1.0f);
        const float fy = std::clamp(gy - float(y0), 0.0f, 1.0f);
        const float fz = std::clamp(gz - float(z0), 0.0f, 1.0f);
        float wsum = 0.0f, cr = 0.0f, cg = 0.0f, cb = 0.0f;
        for (int dz = 0; dz < 2; ++dz) {
            const float wz = dz ? fz : (1.0f - fz);
            for (int dy = 0; dy < 2; ++dy) {
                const float wy = dy ? fy : (1.0f - fy);
                for (int dx = 0; dx < 2; ++dx) {
                    const float wx = dx ? fx : (1.0f - fx);
                    const uint64_t idx = (uint64_t(z0 + dz) * uint64_t(res_y) + uint64_t(y0 + dy)) * uint64_t(res_x) + uint64_t(x0 + dx);
                    const float vw = tsdf_weight[idx];
                    if (vw <= 1.0e-5f) continue;
                    const float wt = wx * wy * wz * vw;
                    wsum += wt;
                    cr += wt * tsdf_rgb[idx * 3u + 0u];
                    cg += wt * tsdf_rgb[idx * 3u + 1u];
                    cb += wt * tsdf_rgb[idx * 3u + 2u];
                }
            }
        }
        if (wsum <= 1.0e-5f) return false;
        c_out = {std::clamp(cr / wsum, 0.0f, 1.0f),
                 std::clamp(cg / wsum, 0.0f, 1.0f),
                 std::clamp(cb / wsum, 0.0f, 1.0f)};
        return true;
    };

    float bb_min[3] = {mesh.positions[0][0], mesh.positions[0][1], mesh.positions[0][2]};
    float bb_max[3] = {bb_min[0], bb_min[1], bb_min[2]};
    for (const auto& p : mesh.positions) {
        for (int k = 0; k < 3; ++k) {
            bb_min[k] = std::min(bb_min[k], p[k]);
            bb_max[k] = std::max(bb_max[k], p[k]);
        }
    }

    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& f = mesh.faces[fi];
        const size_t base = fi * 3u;
        out.faces[fi] = {uint32_t(base), uint32_t(base + 1u), uint32_t(base + 2u)};
        for (int k = 0; k < 3; ++k) {
            out.positions[base + k] = mesh.positions[f[k]];
            out.normals[base + k] = has_normals ? mesh.normals[f[k]] : std::array<float, 3>{0.0f, 1.0f, 0.0f};
            out.colors[base + k] = has_colors ? mesh.colors[f[k]] : std::array<float, 3>{0.8f, 0.8f, 0.8f};
            tri_verts[fi * 9u + k * 3u + 0u] = out.positions[base + k][0];
            tri_verts[fi * 9u + k * 3u + 1u] = out.positions[base + k][1];
            tri_verts[fi * 9u + k * 3u + 2u] = out.positions[base + k][2];
        }

        double fn[3], fa2 = 0.0;
        face_normal_vec(out.positions[base], out.positions[base + 1], out.positions[base + 2], fn, fa2);
        const float fnx = (fa2 > 1e-18) ? float(fn[0]) : out.normals[base][0];
        const float fny = (fa2 > 1e-18) ? float(fn[1]) : out.normals[base][1];
        const float fnz = (fa2 > 1e-18) ? float(fn[2]) : out.normals[base][2];

        const uint32_t cell = static_cast<uint32_t>(fi / 2u);
        const uint32_t cx = cell % grid_n;
        const uint32_t cy = cell / grid_n;
        const float x0 = float(cx) * cell_f;
        const float y0 = float(cy) * cell_f;
        const float x1 = x0 + cell_f;
        const float y1 = y0 + cell_f;

        float tx[3], ty[3];
        if ((fi & 1u) == 0u) {
            tx[0] = x0 + pad; tx[1] = std::max(x0 + pad + 0.5f, x1 - pad - diag_pad); tx[2] = x0 + pad;
            ty[0] = y0 + pad; ty[1] = y0 + pad; ty[2] = std::max(y0 + pad + 0.5f, y1 - pad - diag_pad);
        } else {
            tx[0] = x1 - pad; tx[1] = std::min(x1 - pad - 0.5f, x0 + pad + diag_pad); tx[2] = x1 - pad;
            ty[0] = y1 - pad; ty[1] = y1 - pad; ty[2] = std::min(y1 - pad - 0.5f, y0 + pad + diag_pad);
        }
        for (int k = 0; k < 3; ++k) {
            const float u = std::clamp(tx[k] / float(res), 0.0f, 1.0f);
            const float v_top = std::clamp(ty[k] / float(res), 0.0f, 1.0f);
            out.uvs[base + k] = {u, 1.0f - v_top};
        }

        const int min_px = std::clamp(int(std::floor(std::min({tx[0], tx[1], tx[2]}))), 0, int(res) - 1);
        const int max_px = std::clamp(int(std::ceil(std::max({tx[0], tx[1], tx[2]}))), 0, int(res) - 1);
        const int min_py = std::clamp(int(std::floor(std::min({ty[0], ty[1], ty[2]}))), 0, int(res) - 1);
        const int max_py = std::clamp(int(std::ceil(std::max({ty[0], ty[1], ty[2]}))), 0, int(res) - 1);
        const float denom = (ty[1] - ty[2]) * (tx[0] - tx[2]) + (tx[2] - tx[1]) * (ty[0] - ty[2]);
        const bool deg_tri = (std::fabs(denom) < 1.0e-6f);
        bool wrote_any = false;

        auto write_texel = [&](int px, int py, float b0, float b1, float b2) {
            const std::array<float, 3> wp = {
                b0 * out.positions[base][0] + b1 * out.positions[base + 1][0] + b2 * out.positions[base + 2][0],
                b0 * out.positions[base][1] + b1 * out.positions[base + 1][1] + b2 * out.positions[base + 2][1],
                b0 * out.positions[base][2] + b1 * out.positions[base + 1][2] + b2 * out.positions[base + 2][2],
            };
            const size_t pidx = size_t(py) * size_t(res) + size_t(px);
            ap_ptr[pidx * 4u + 0u] = wp[0];
            ap_ptr[pidx * 4u + 1u] = wp[1];
            ap_ptr[pidx * 4u + 2u] = wp[2];
            ap_ptr[pidx * 4u + 3u] = 1.0f;
            an_ptr[pidx * 4u + 0u] = fnx;
            an_ptr[pidx * 4u + 1u] = fny;
            an_ptr[pidx * 4u + 2u] = fnz;
            an_ptr[pidx * 4u + 3u] = 0.0f;

            std::array<float, 3> c{};
            if (!sample_tsdf_color(wp, c)) {
                c = {
                    b0 * out.colors[base][0] + b1 * out.colors[base + 1][0] + b2 * out.colors[base + 2][0],
                    b0 * out.colors[base][1] + b1 * out.colors[base + 1][1] + b2 * out.colors[base + 2][1],
                    b0 * out.colors[base][2] + b1 * out.colors[base + 1][2] + b2 * out.colors[base + 2][2],
                };
            }
            fallback_rgb[pidx * 3u + 0u] = c[0];
            fallback_rgb[pidx * 3u + 1u] = c[1];
            fallback_rgb[pidx * 3u + 2u] = c[2];
            valid[pidx] = 1u;
            wrote_any = true;
        };

        for (int py = min_py; py <= max_py; ++py) {
            for (int px = min_px; px <= max_px; ++px) {
                const float cxp = float(px) + 0.5f;
                const float cyp = float(py) + 0.5f;
                float b0 = 1.0f / 3.0f, b1 = 1.0f / 3.0f, b2 = 1.0f / 3.0f;
                if (!deg_tri) {
                    b0 = ((ty[1] - ty[2]) * (cxp - tx[2]) + (tx[2] - tx[1]) * (cyp - ty[2])) / denom;
                    b1 = ((ty[2] - ty[0]) * (cxp - tx[2]) + (tx[0] - tx[2]) * (cyp - ty[2])) / denom;
                    b2 = 1.0f - b0 - b1;
                    if (b0 < -0.05f || b1 < -0.05f || b2 < -0.05f) continue;
                    b0 = std::max(0.0f, b0); b1 = std::max(0.0f, b1); b2 = std::max(0.0f, b2);
                    const float bs = b0 + b1 + b2;
                    if (bs > 0.0f) { b0 /= bs; b1 /= bs; b2 /= bs; }
                }
                write_texel(px, py, b0, b1, b2);
            }
        }
        if (!wrote_any) {
            const int px = std::clamp(int((tx[0] + tx[1] + tx[2]) / 3.0f), 0, int(res) - 1);
            const int py = std::clamp(int((ty[0] + ty[1] + ty[2]) / 3.0f), 0, int(res) - 1);
            write_texel(px, py, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
        }
    }

    // Hardware depth pass pipeline (legacy MTLCommandQueue) for exact triangle visibility testing.
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device();
        id<MTLCommandQueue> rqueue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue();
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)ctx.mtl_library();
        id<MTLFunction> vs = [lib newFunctionWithName:@"mesh_depth_vs"];
        id<MTLFunction> fs = [lib newFunctionWithName:@"mesh_depth_fs"];
        if (!vs || !fs) {
            throw std::runtime_error("Missing mesh_depth_vs/mesh_depth_fs in metallib");
        }
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = vs;
        rpd.fragmentFunction = fs;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        NSError* err = nil;
        id<MTLRenderPipelineState> rpso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (!rpso) {
            throw std::runtime_error(std::string("Failed creating mesh depth PSO: ") +
                                     (err ? [[err localizedDescription] UTF8String] : "unknown"));
        }
        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionLess;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];

        id<MTLBuffer> vbuf = [dev newBufferWithBytes:tri_verts.data()
                                              length:tri_verts.size() * sizeof(float)
                                             options:MTLResourceStorageModeShared];

        id<MTLTexture> z_tex = nil;
        id<MTLTexture> d_tex = nil;
        uint32_t tex_w = 0u, tex_h = 0u;
        MetalBuffer img_u8_buf = ctx.make_buffer(16u);
        MetalBuffer img_f32_buf = ctx.make_buffer(16u);
        MetalBuffer mask_buf = ctx.make_buffer(16u);
        std::memset(img_u8_buf.data(), 0, 16u);
        std::memset(img_f32_buf.data(), 0, 16u);
        std::memset(mask_buf.data(), 0, 16u);

        const float diag = std::sqrt(
            std::pow(bb_max[0] - bb_min[0], 2.0f) +
            std::pow(bb_max[1] - bb_min[1], 2.0f) +
            std::pow(bb_max[2] - bb_min[2], 2.0f));
        const float depth_eps = std::max(has_tsdf ? (voxel_size * 0.75f) : (diag * 0.005f), 1.0e-3f);

        for (const auto& pv : views) {
            if (pv.width == 0u || pv.height == 0u || (!pv.rgb_chw_u8 && !pv.rgb_chw_f32)) continue;
            if (!z_tex || tex_w != pv.width || tex_h != pv.height) {
                tex_w = pv.width;
                tex_h = pv.height;
                MTLTextureDescriptor* cd = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                 width:tex_w height:tex_h mipmapped:NO];
                cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                cd.storageMode = MTLStorageModePrivate;
                z_tex = [dev newTextureWithDescriptor:cd];

                MTLTextureDescriptor* dd = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                 width:tex_w height:tex_h mipmapped:NO];
                dd.usage = MTLTextureUsageRenderTarget;
                dd.storageMode = MTLStorageModePrivate;
                d_tex = [dev newTextureWithDescriptor:dd];
            }

            float max_vz = 1.0f;
            const float* vm = pv.cam.viewmatrix;
            for (int ix = 0; ix < 2; ++ix) {
                const float wx = ix ? bb_max[0] : bb_min[0];
                for (int iy = 0; iy < 2; ++iy) {
                    const float wy = iy ? bb_max[1] : bb_min[1];
                    for (int iz = 0; iz < 2; ++iz) {
                        const float wz = iz ? bb_max[2] : bb_min[2];
                        const float pz = vm[2] * wx + vm[6] * wy + vm[10] * wz + vm[14];
                        max_vz = std::max(max_vz, pz);
                    }
                }
            }
            const float far_z = std::max(100.0f, max_vz * 2.0f + diag * 2.0f);
            const float fx = float(pv.width) / (2.0f * pv.cam.tan_fovx);
            const float fy = float(pv.height) / (2.0f * pv.cam.tan_fovy);
            const float cx = camera_cx_px(pv.cam, pv.width);
            const float cy = camera_cy_px(pv.cam, pv.height);

            MeshDepthUniforms du{};
            std::memcpy(du.viewmatrix, pv.cam.viewmatrix, sizeof(du.viewmatrix));
            du.focal_x = fx; du.focal_y = fy; du.cx = cx; du.cy = cy;
            du.near_z = IGS_NEAR_PLANE; du.far_z = far_z;
            du.width = pv.width; du.height = pv.height;

            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = z_tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(1.0e30, 0.0, 0.0, 1.0);
            rp.depthAttachment.texture = d_tex;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;

            id<MTLCommandBuffer> rcb = [rqueue commandBuffer];
            id<MTLRenderCommandEncoder> renc = [rcb renderCommandEncoderWithDescriptor:rp];
            [renc setRenderPipelineState:rpso];
            [renc setDepthStencilState:dss];
            [renc setCullMode:MTLCullModeNone];
            [renc setVertexBuffer:vbuf offset:0 atIndex:0];
            [renc setVertexBytes:&du length:sizeof(du) atIndex:1];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:nf * 3u];
            [renc endEncoding];
            [rcb commit];
            [rcb waitUntilCompleted];

            const size_t pixels = size_t(pv.width) * size_t(pv.height);
            const bool is_u8 = (pv.rgb_chw_u8 != nullptr);
            if (is_u8) {
                img_u8_buf.resize(ctx.mtl_device(), pixels * 3u);
                std::memcpy(img_u8_buf.data(), pv.rgb_chw_u8, pixels * 3u);
            } else {
                img_f32_buf.resize(ctx.mtl_device(), pixels * 3u * sizeof(float));
                std::memcpy(img_f32_buf.data(), pv.rgb_chw_f32, pixels * 3u * sizeof(float));
            }
            const bool has_mask = (pv.mask_u8 != nullptr);
            if (has_mask) {
                mask_buf.resize(ctx.mtl_device(), pixels);
                std::memcpy(mask_buf.data(), pv.mask_u8, pixels);
            }

            MeshProjectUniforms pu{};
            std::memcpy(pu.viewmatrix, pv.cam.viewmatrix, sizeof(pu.viewmatrix));
            pu.cam_pos[0] = pv.cam.campos[0];
            pu.cam_pos[1] = pv.cam.campos[1];
            pu.cam_pos[2] = pv.cam.campos[2];
            pu.cam_pos[3] = 1.0f;
            pu.focal_x = fx; pu.focal_y = fy; pu.cx = cx; pu.cy = cy;
            pu.width = pv.width; pu.height = pv.height;
            pu.atlas_res = res;
            pu.is_u8 = is_u8 ? 1u : 0u;
            pu.has_mask = has_mask ? 1u : 0u;
            pu.depth_eps = depth_eps;
            pu.min_cos = 0.15f;

            void* cb = ctx.begin_command_buffer();
            void* enc = ctx.begin_compute_encoder(cb);
            ctx.encode_compute_texture(
                enc, "mesh_project_view_atlas",
                {atlas_pos_buf.binding(), atlas_norm_buf.binding(),
                 img_u8_buf.binding(), img_f32_buf.binding(),
                 mask_buf.binding(), atlas_acc_buf.binding()},
                {(__bridge void*)z_tex},
                {{&pu, sizeof(pu)}},
                res, res, 1, 16, 16, 1, false);
            MetalContext::end_compute_encoder(enc);
            MetalContext::commit_and_wait(cb);
        }
    }

    const float* acc_ptr = atlas_acc_buf.data_as<float>();
    std::vector<float> img_rgb = std::move(fallback_rgb);
    for (size_t i = 0; i < atlas_px; ++i) {
        if (!valid[i]) continue;
        const float w = acc_ptr[i * 4u + 3u];
        if (w > 1.0e-6f) {
            const float inv_w = 1.0f / w;
            img_rgb[i * 3u + 0u] = std::clamp(acc_ptr[i * 4u + 0u] * inv_w, 0.0f, 1.0f);
            img_rgb[i * 3u + 1u] = std::clamp(acc_ptr[i * 4u + 1u] * inv_w, 0.0f, 1.0f);
            img_rgb[i * 3u + 2u] = std::clamp(acc_ptr[i * 4u + 2u] * inv_w, 0.0f, 1.0f);
        }
    }

    // 4-pass 8-neighbor gutter dilation so mip/bilinear filtering never samples black seams.
    std::vector<float> next_rgb(img_rgb.size());
    std::vector<uint8_t> next_valid(valid.size());
    for (int pass = 0; pass < 4; ++pass) {
        next_rgb = img_rgb;
        next_valid = valid;
        for (uint32_t y = 0; y < res; ++y) {
            for (uint32_t x = 0; x < res; ++x) {
                const size_t idx = size_t(y) * size_t(res) + size_t(x);
                if (valid[idx]) continue;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = int(y) + dy;
                    if (ny < 0 || ny >= int(res)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = int(x) + dx;
                        if (nx < 0 || nx >= int(res) || (dx == 0 && dy == 0)) continue;
                        const size_t nidx = size_t(ny) * size_t(res) + size_t(nx);
                        if (!valid[nidx]) continue;
                        r += img_rgb[nidx * 3u + 0u];
                        g += img_rgb[nidx * 3u + 1u];
                        b += img_rgb[nidx * 3u + 2u];
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    next_rgb[idx * 3u + 0u] = r / float(cnt);
                    next_rgb[idx * 3u + 1u] = g / float(cnt);
                    next_rgb[idx * 3u + 2u] = b / float(cnt);
                    next_valid[idx] = 1u;
                }
            }
        }
        img_rgb.swap(next_rgb);
        valid.swap(next_valid);
    }

    std::vector<uint8_t> rgb_u8(atlas_px * 3u, 0u);
    for (size_t i = 0; i < img_rgb.size(); ++i) {
        rgb_u8[i] = static_cast<uint8_t>(std::clamp(std::lround(img_rgb[i] * 255.0f), 0L, 255L));
    }
    out.texture_encoded = encode_rgb8_jpeg(rgb_u8.data(), res, res, 0.92f);
    out.texture_mime = "image/jpeg";
    mesh = std::move(out);
}

void export_mesh_obj(const std::string& path, const TriangleMesh& mesh) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open OBJ for writing: " + path);
    out << "# InstantGS Metal Wave 8 TSDF mesh\n";
    out << "# vertices=" << mesh.positions.size() << " faces=" << mesh.faces.size() << "\n";
    out << std::fixed << std::setprecision(6);
    const bool has_c = (mesh.colors.size() == mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        const auto& p = mesh.positions[i];
        out << "v " << p[0] << " " << p[1] << " " << p[2];
        if (has_c) {
            const auto& c = mesh.colors[i];
            out << " " << c[0] << " " << c[1] << " " << c[2];
        }
        out << "\n";
    }
    const bool has_n = (mesh.normals.size() == mesh.positions.size());
    for (size_t i = 0; i < mesh.normals.size(); ++i) {
        const auto& n = mesh.normals[i];
        out << "vn " << n[0] << " " << n[1] << " " << n[2] << "\n";
    }
    for (const auto& f : mesh.faces) {
        if (has_n) {
            out << "f " << (f[0] + 1) << "//" << (f[0] + 1)
                << " " << (f[1] + 1) << "//" << (f[1] + 1)
                << " " << (f[2] + 1) << "//" << (f[2] + 1) << "\n";
        } else {
            out << "f " << (f[0] + 1) << " " << (f[1] + 1) << " " << (f[2] + 1) << "\n";
        }
    }
}

void export_mesh_glb(const std::string& path, const TriangleMesh& mesh) {
    if (mesh.positions.empty() || mesh.faces.empty()) {
        throw std::runtime_error("Cannot export empty mesh to GLB: " + path);
    }
    const size_t nv = mesh.positions.size();
    const size_t nf = mesh.faces.size();
    const bool has_tex = (!mesh.texture_encoded.empty() && mesh.uvs.size() == nv);

    std::array<float, 3> pmin = mesh.positions[0], pmax = mesh.positions[0];
    for (const auto& p : mesh.positions) {
        for (int k = 0; k < 3; ++k) {
            pmin[k] = std::min(pmin[k], p[k]);
            pmax[k] = std::max(pmax[k], p[k]);
        }
    }

    std::vector<uint8_t> bin;
    const size_t pos_off = 0;
    const size_t pos_bytes = nv * 12;
    append_bytes(bin, mesh.positions.data(), pos_bytes);

    const size_t norm_off = bin.size();
    const size_t norm_bytes = nv * 12;
    if (mesh.normals.size() == nv) {
        append_bytes(bin, mesh.normals.data(), norm_bytes);
    } else {
        std::vector<std::array<float, 3>> def_n(nv, {0.0f, 1.0f, 0.0f});
        append_bytes(bin, def_n.data(), norm_bytes);
    }

    size_t attr2_off = bin.size();
    size_t attr2_bytes = 0;
    if (has_tex) {
        // Flip v from bottom-left (USDZ) to top-left (glTF 2.0 TEXCOORD_0).
        std::vector<std::array<float, 2>> uv_gl(nv);
        for (size_t i = 0; i < nv; ++i) {
            uv_gl[i] = {mesh.uvs[i][0], 1.0f - mesh.uvs[i][1]};
        }
        attr2_bytes = nv * 8;
        append_bytes(bin, uv_gl.data(), attr2_bytes);
    } else {
        attr2_bytes = nv * 12;
        if (mesh.colors.size() == nv) {
            auto srgb_to_linear = [](float c) -> float {
                c = std::clamp(c, 0.0f, 1.0f);
                return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
            };
            std::vector<std::array<float, 3>> lin_colors(nv);
            for (size_t i = 0; i < nv; ++i) {
                lin_colors[i] = {
                    srgb_to_linear(mesh.colors[i][0]),
                    srgb_to_linear(mesh.colors[i][1]),
                    srgb_to_linear(mesh.colors[i][2]),
                };
            }
            append_bytes(bin, lin_colors.data(), attr2_bytes);
        } else {
            std::vector<std::array<float, 3>> def_c(nv, {0.8f, 0.8f, 0.8f});
            append_bytes(bin, def_c.data(), attr2_bytes);
        }
    }

    const size_t idx_off = bin.size();
    const size_t idx_bytes = nf * 12;
    append_bytes(bin, mesh.faces.data(), idx_bytes);
    while (bin.size() % 4 != 0) bin.push_back(0);

    size_t img_off = 0, img_bytes = 0;
    if (has_tex) {
        img_off = bin.size();
        img_bytes = mesh.texture_encoded.size();
        append_bytes(bin, mesh.texture_encoded.data(), img_bytes);
        while (bin.size() % 4 != 0) bin.push_back(0);
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    const std::string mime = mesh.texture_mime.empty() ? "image/jpeg" : mesh.texture_mime;
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"InstantGS Metal\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],";
    if (has_tex) {
        js << "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},"
           << "\"metallicFactor\":0.0,\"roughnessFactor\":0.85}}],"
           << "\"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}],"
           << "\"images\":[{\"bufferView\":4,\"mimeType\":\"" << mime << "\"}],"
           << "\"textures\":[{\"sampler\":0,\"source\":0}],"
           << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},"
           << "\"indices\":3,\"material\":0}]}],";
    } else {
        js << "\"materials\":[{\"pbrMetallicRoughness\":{\"metallicFactor\":0.0,\"roughnessFactor\":0.85}}],"
           << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},"
           << "\"indices\":3,\"material\":0}]}],";
    }
    js << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << pos_off << ",\"byteLength\":" << pos_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << norm_off << ",\"byteLength\":" << norm_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << attr2_off << ",\"byteLength\":" << attr2_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << idx_off << ",\"byteLength\":" << idx_bytes << ",\"target\":34963}";
    if (has_tex) {
        js << ",{\"buffer\":0,\"byteOffset\":" << img_off << ",\"byteLength\":" << img_bytes << "}";
    }
    js << "],\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\","
       << "\"min\":[" << pmin[0] << "," << pmin[1] << "," << pmin[2] << "],"
       << "\"max\":[" << pmax[0] << "," << pmax[1] << "," << pmax[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"" << (has_tex ? "VEC2" : "VEC3") << "\"},"
       << "{\"bufferView\":3,\"componentType\":5125,\"count\":" << (nf * 3) << ",\"type\":\"SCALAR\"}"
       << "]}";
    std::string json = js.str();
    while (json.size() % 4 != 0) json.push_back(' ');

    std::vector<uint8_t> glb;
    glb.reserve(12 + 8 + json.size() + 8 + bin.size());
    append_le32(glb, 0x46546C67u);  // "glTF"
    append_le32(glb, 2u);
    append_le32(glb, uint32_t(12 + 8 + json.size() + 8 + bin.size()));
    append_le32(glb, uint32_t(json.size()));
    append_le32(glb, 0x4E4F534Au);  // "JSON"
    append_bytes(glb, json.data(), json.size());
    append_le32(glb, uint32_t(bin.size()));
    append_le32(glb, 0x004E4942u);  // "BIN\0"
    append_bytes(glb, bin.data(), bin.size());

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open GLB for writing: " + path);
    out.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
}

void export_mesh_usdz(const std::string& path, const TriangleMesh& mesh) {
    if (mesh.positions.empty() || mesh.faces.empty()) {
        throw std::runtime_error("Cannot export empty mesh to USDZ: " + path);
    }
    const size_t nv = mesh.positions.size();
    const size_t nf = mesh.faces.size();
    const bool has_tex = (!mesh.texture_encoded.empty() && mesh.uvs.size() == nv);

    std::ostringstream ua;
    ua << std::fixed << std::setprecision(5);
    ua << "#usda 1.0\n(\n"
       << "    defaultPrim = \"Scene\"\n"
       << "    metersPerUnit = 1\n"
       << "    upAxis = \"Y\"\n"
       << ")\n\n"
       << "def Xform \"Scene\"\n{\n"
       << "    def Mesh \"Mesh\" (\n"
       << "        prepend apiSchemas = [\"MaterialBindingAPI\"]\n"
       << "    )\n    {\n"
       << "        rel material:binding = </Scene/Material>\n"
       << "        uniform token subdivisionScheme = \"none\"\n"
       << "        int[] faceVertexCounts = [";
    for (size_t i = 0; i < nf; ++i) {
        if (i > 0) ua << ", ";
        ua << "3";
    }
    ua << "]\n        int[] faceVertexIndices = [";
    for (size_t i = 0; i < nf; ++i) {
        if (i > 0) ua << ", ";
        ua << mesh.faces[i][0] << ", " << mesh.faces[i][1] << ", " << mesh.faces[i][2];
    }
    ua << "]\n        point3f[] points = [";
    for (size_t i = 0; i < nv; ++i) {
        if (i > 0) ua << ", ";
        ua << "(" << mesh.positions[i][0] << ", " << mesh.positions[i][1] << ", " << mesh.positions[i][2] << ")";
    }
    ua << "]\n        normal3f[] normals = [";
    for (size_t i = 0; i < nv; ++i) {
        if (i > 0) ua << ", ";
        const auto n = (i < mesh.normals.size()) ? mesh.normals[i] : std::array<float, 3>{0.0f, 1.0f, 0.0f};
        ua << "(" << n[0] << ", " << n[1] << ", " << n[2] << ")";
    }
    ua << "] (\n            interpolation = \"vertex\"\n        )\n";
    if (has_tex) {
        ua << "        texCoord2f[] primvars:st = [";
        for (size_t i = 0; i < nv; ++i) {
            if (i > 0) ua << ", ";
            ua << "(" << mesh.uvs[i][0] << ", " << mesh.uvs[i][1] << ")";
        }
        ua << "] (\n            interpolation = \"vertex\"\n        )\n    }\n\n"
           << "    def Material \"Material\"\n    {\n"
           << "        token outputs:surface.connect = </Scene/Material/PreviewSurface.outputs:surface>\n"
           << "        def Shader \"PreviewSurface\"\n        {\n"
           << "            uniform token info:id = \"UsdPreviewSurface\"\n"
           << "            color3f inputs:diffuseColor.connect = </Scene/Material/DiffuseTexture.outputs:rgb>\n"
           << "            float inputs:metallic = 0\n"
           << "            float inputs:roughness = 0.85\n"
           << "            token outputs:surface\n"
           << "        }\n"
           << "        def Shader \"StReader\"\n        {\n"
           << "            uniform token info:id = \"UsdPrimvarReader_float2\"\n"
           << "            string inputs:varname = \"st\"\n"
           << "            float2 outputs:result\n"
           << "        }\n"
           << "        def Shader \"DiffuseTexture\"\n        {\n"
           << "            uniform token info:id = \"UsdUVTexture\"\n"
           << "            asset inputs:file = @texture.jpg@\n"
           << "            float2 inputs:st.connect = </Scene/Material/StReader.outputs:result>\n"
           << "            token inputs:sourceColorSpace = \"sRGB\"\n"
           << "            token inputs:wrapS = \"clamp\"\n"
           << "            token inputs:wrapT = \"clamp\"\n"
           << "            float3 outputs:rgb\n"
           << "        }\n"
           << "    }\n}\n";
    } else {
        ua << "        color3f[] primvars:displayColor = [";
        for (size_t i = 0; i < nv; ++i) {
            if (i > 0) ua << ", ";
            const auto c = (i < mesh.colors.size()) ? mesh.colors[i] : std::array<float, 3>{0.8f, 0.8f, 0.8f};
            ua << "(" << c[0] << ", " << c[1] << ", " << c[2] << ")";
        }
        ua << "] (\n            interpolation = \"vertex\"\n        )\n    }\n\n"
           << "    def Material \"Material\"\n    {\n"
           << "        token outputs:surface.connect = </Scene/Material/PreviewSurface.outputs:surface>\n"
           << "        def Shader \"PreviewSurface\"\n        {\n"
           << "            uniform token info:id = \"UsdPreviewSurface\"\n"
           << "            color3f inputs:diffuseColor.connect = </Scene/Material/ColorReader.outputs:result>\n"
           << "            float inputs:metallic = 0\n"
           << "            float inputs:roughness = 0.85\n"
           << "            token outputs:surface\n"
           << "        }\n"
           << "        def Shader \"ColorReader\"\n        {\n"
           << "            uniform token info:id = \"UsdPrimvarReader_float3\"\n"
           << "            string inputs:varname = \"displayColor\"\n"
           << "            float3 outputs:result\n"
           << "        }\n"
           << "    }\n}\n";
    }

    const std::string usda = ua.str();
    std::vector<uint8_t> zip;
    uint32_t crc_usda = 0, off_usda = 0;
    write_zip_entry_aligned(zip, "scene.usda",
                            reinterpret_cast<const uint8_t*>(usda.data()), usda.size(),
                            crc_usda, off_usda);
    uint32_t crc_tex = 0, off_tex = 0;
    if (has_tex) {
        write_zip_entry_aligned(zip, "texture.jpg",
                                mesh.texture_encoded.data(), mesh.texture_encoded.size(),
                                crc_tex, off_tex);
    }

    const uint32_t cd_off = static_cast<uint32_t>(zip.size());
    write_zip_cd_entry(zip, "scene.usda", crc_usda, static_cast<uint32_t>(usda.size()), off_usda);
    uint16_t entry_count = 1u;
    if (has_tex) {
        write_zip_cd_entry(zip, "texture.jpg", crc_tex,
                           static_cast<uint32_t>(mesh.texture_encoded.size()), off_tex);
        entry_count = 2u;
    }
    const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_off;

    append_le32(zip, 0x06054B50u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le16(zip, entry_count);
    append_le16(zip, entry_count);
    append_le32(zip, cd_size);
    append_le32(zip, cd_off);
    append_le16(zip, 0u);

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open USDZ for writing: " + path);
    out.write(reinterpret_cast<const char*>(zip.data()), static_cast<std::streamsize>(zip.size()));
}

void export_mesh_auto(const std::string& path, const TriangleMesh& mesh) {
    const std::string ext = lowercase_ext(path);
    if (ext == ".obj") export_mesh_obj(path, mesh);
    else if (ext == ".glb") export_mesh_glb(path, mesh);
    else if (ext == ".usdz") export_mesh_usdz(path, mesh);
    else throw std::runtime_error("Unsupported mesh export extension '" + ext + "' (use .obj, .glb, or .usdz)");
}

}  // namespace igs_metal
