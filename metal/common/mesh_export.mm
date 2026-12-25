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
#include <sstream>
#include <stdexcept>
#include <unordered_map>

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
    const TSDFExtractConfig& cfg) {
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
        tu.cx = 0.5f * float(W - 1u);
        tu.cy = 0.5f * float(H - 1u);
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

    return marching_cubes_tsdf(
        tsdf_buf.data_as<float>(), weight_buf.data_as<float>(), rgb_buf.data_as<float>(),
        res_x, res_y, res_z, {min_x, min_y, min_z}, voxel_size, cfg.min_weight);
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

    const size_t col_off = bin.size();
    const size_t col_bytes = nv * 12;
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
        append_bytes(bin, lin_colors.data(), col_bytes);
    } else {
        std::vector<std::array<float, 3>> def_c(nv, {0.8f, 0.8f, 0.8f});
        append_bytes(bin, def_c.data(), col_bytes);
    }

    const size_t idx_off = bin.size();
    const size_t idx_bytes = nf * 12;
    append_bytes(bin, mesh.faces.data(), idx_bytes);
    while (bin.size() % 4 != 0) bin.push_back(0);

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"InstantGS Metal\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],"
       << "\"materials\":[{\"pbrMetallicRoughness\":{\"metallicFactor\":0.0,\"roughnessFactor\":0.85}}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},"
       << "\"indices\":3,\"material\":0}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << pos_off << ",\"byteLength\":" << pos_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << norm_off << ",\"byteLength\":" << norm_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << col_off << ",\"byteLength\":" << col_bytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << idx_off << ",\"byteLength\":" << idx_bytes << ",\"target\":34963}"
       << "],\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\","
       << "\"min\":[" << pmin[0] << "," << pmin[1] << "," << pmin[2] << "],"
       << "\"max\":[" << pmax[0] << "," << pmax[1] << "," << pmax[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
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
    ua << "] (\n            interpolation = \"vertex\"\n        )\n"
       << "        color3f[] primvars:displayColor = [";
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

    const std::string usda = ua.str();
    const std::string fname = "scene.usda";
    const uint32_t data_crc = uint32_t(crc32(0L, reinterpret_cast<const Bytef*>(usda.data()), uInt(usda.size())));
    const uint32_t data_size = uint32_t(usda.size());

    // USDZ spec requires store-only (method 0) ZIP with 64-byte aligned payload offset.
    std::vector<uint8_t> zip;
    const size_t base_hdr = 30 + fname.size();
    size_t extra_len = 0;
    if ((base_hdr % 64) != 0) {
        size_t need = 64 - (base_hdr % 64);
        if (need < 4) need += 64;
        extra_len = need;
    }

    // Local file header (offset 0).
    append_le32(zip, 0x04034B50u);
    append_le16(zip, 20u);                 // version needed
    append_le16(zip, 0u);                  // flags
    append_le16(zip, 0u);                  // method = STORE
    append_le16(zip, 0u);                  // mod time
    append_le16(zip, 0u);                  // mod date
    append_le32(zip, data_crc);
    append_le32(zip, data_size);
    append_le32(zip, data_size);
    append_le16(zip, uint16_t(fname.size()));
    append_le16(zip, uint16_t(extra_len));
    append_bytes(zip, fname.data(), fname.size());
    if (extra_len >= 4) {
        append_le16(zip, 0x1986u);         // Apple USDZ alignment extra field ID
        append_le16(zip, uint16_t(extra_len - 4));
        for (size_t i = 4; i < extra_len; ++i) zip.push_back(0);
    }
    // Payload starts on exact 64-byte boundary.
    append_bytes(zip, usda.data(), usda.size());

    // Central directory header.
    const uint32_t cd_off = uint32_t(zip.size());
    append_le32(zip, 0x02014B50u);
    append_le16(zip, 20u);                 // version made by
    append_le16(zip, 20u);                 // version needed
    append_le16(zip, 0u);                  // flags
    append_le16(zip, 0u);                  // method = STORE
    append_le16(zip, 0u);                  // mod time
    append_le16(zip, 0u);                  // mod date
    append_le32(zip, data_crc);
    append_le32(zip, data_size);
    append_le32(zip, data_size);
    append_le16(zip, uint16_t(fname.size()));
    append_le16(zip, 0u);                  // extra length
    append_le16(zip, 0u);                  // comment length
    append_le16(zip, 0u);                  // disk number
    append_le16(zip, 0u);                  // internal attrs
    append_le32(zip, 0u);                  // external attrs
    append_le32(zip, 0u);                  // local header offset
    append_bytes(zip, fname.data(), fname.size());
    const uint32_t cd_size = uint32_t(zip.size()) - cd_off;

    // End of central directory.
    append_le32(zip, 0x06054B50u);
    append_le16(zip, 0u);
    append_le16(zip, 0u);
    append_le16(zip, 1u);
    append_le16(zip, 1u);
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
