#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "metal/cli/colmap_loader.h"

namespace igs_metal {

struct ColorMatchStats {
    bool applied = false;
    size_t tracks_used = 0;
    float min_gain = 1.0f;
    float max_gain = 1.0f;
};

namespace color_match_detail {

inline double srgb_to_linear(double v) {
    return (v <= 0.04045) ? (v / 12.92) : std::pow((v + 0.055) / 1.055, 2.4);
}

inline double linear_to_srgb(double l) {
    l = std::clamp(l, 0.0, 1.0);
    return (l <= 0.0031308) ? (l * 12.92) : (1.055 * std::pow(l, 1.0 / 2.4) - 0.055);
}

// Highlight-preserving shoulder rolloff above 0.8 linear (matches Gossamer ColorMatch.swift).
inline double adjust_linear(double l, double gain) {
    const double t = std::clamp((l - 0.8) / 0.2, 0.0, 1.0);
    return std::clamp(l * gain + std::max(1.0 - gain, 0.0) * t * t * (3.0 - 2.0 * t), 0.0, 1.0);
}

inline bool solve_symmetric(std::vector<double>& a, std::vector<double>& b, int n) {
    // Simple Gauss-Jordan with partial pivoting for small symmetric systems (n <= ~1000).
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = std::fabs(a[size_t(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            const double val = std::fabs(a[size_t(r) * n + col]);
            if (val > best) { best = val; pivot = r; }
        }
        if (best < 1.0e-12) return false;
        if (pivot != col) {
            for (int c = col; c < n; ++c) {
                std::swap(a[size_t(col) * n + c], a[size_t(pivot) * n + c]);
            }
            std::swap(b[col], b[pivot]);
        }
        const double inv_diag = 1.0 / a[size_t(col) * n + col];
        for (int c = col; c < n; ++c) a[size_t(col) * n + c] *= inv_diag;
        b[col] *= inv_diag;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = a[size_t(r) * n + col];
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c) a[size_t(r) * n + c] -= f * a[size_t(col) * n + c];
            b[r] -= f * b[col];
        }
    }
    return true;
}

inline void apply_gain_to_u8_chw(MetalBuffer& buf, uint32_t w, uint32_t h, const std::array<uint8_t, 256>* lut) {
    if (!buf.valid() || w == 0u || h == 0u) return;
    const size_t plane = size_t(w) * size_t(h);
    uint8_t* ptr = buf.data_as<uint8_t>();
    for (int c = 0; c < 3; ++c) {
        uint8_t* ch = ptr + size_t(c) * plane;
        const auto& table = lut[c];
        for (size_t i = 0; i < plane; ++i) ch[i] = table[ch[i]];
    }
}

}  // namespace color_match_detail

// Gossamer-inspired linear-light exposure & white-balance pre-pass across training views.
// Projects shared 3D sparse points into unclipped (20..225) pixels, runs 6-round Cauchy IRLS
// per RGB channel, and applies highlight-preserving shoulder rolloff in place.
inline ColorMatchStats apply_linear_color_match(ColmapScene& scene, size_t max_points = 4096) {
    ColorMatchStats stats{};
    const size_t V = scene.train_views.size();
    const size_t P = scene.points_xyz.size() / 3u;
    if (V < 2u || P < 16u || V > 1024u) return stats;

    // Precompute log-linear table for uint8 values [0..255].
    std::array<double, 256> log_table{};
    for (int i = 0; i < 256; ++i) {
        log_table[i] = std::log(std::max(color_match_detail::srgb_to_linear(double(i) / 255.0), 1.0e-4));
    }

    struct Obs { uint16_t view; uint8_t rgb[3]; };
    std::vector<std::vector<Obs>> tracks;
    const size_t step = std::max<size_t>(1u, P / max_points);
    tracks.reserve(std::min(P, max_points));

    for (size_t pi = 0; pi < P; pi += step) {
        const double wx = scene.points_xyz[3u * pi + 0u];
        const double wy = scene.points_xyz[3u * pi + 1u];
        const double wz = scene.points_xyz[3u * pi + 2u];
        std::vector<Obs> obs;
        for (size_t vi = 0; vi < V; ++vi) {
            const auto& v = scene.train_views[vi];
            // Pick smallest valid in-memory image mip for fast, anti-aliased track color sampling.
            const MetalBuffer* img = nullptr;
            const MetalBuffer* msk = nullptr;
            uint32_t w = 0, h = 0;
            if (v.image_chw_quarter.valid()) {
                img = &v.image_chw_quarter; msk = v.has_mask && v.mask_chw_quarter.valid() ? &v.mask_chw_quarter : nullptr;
                w = v.width_quarter; h = v.height_quarter;
            } else if (v.image_chw_half.valid()) {
                img = &v.image_chw_half; msk = v.has_mask && v.mask_chw_half.valid() ? &v.mask_chw_half : nullptr;
                w = v.width_half; h = v.height_half;
            } else if (v.image_chw.valid()) {
                img = &v.image_chw; msk = v.has_mask && v.mask_chw.valid() ? &v.mask_chw : nullptr;
                w = v.width; h = v.height;
            }
            if (!img || w < 4u || h < 4u) continue;
            const auto& M = v.camera.viewmatrix;
            const double pz = M[2] * wx + M[6] * wy + M[10] * wz + M[14];
            if (pz <= 0.2) continue;
            const double px = M[0] * wx + M[4] * wy + M[8] * wz + M[12];
            const double py = M[1] * wx + M[5] * wy + M[9] * wz + M[13];
            const double fx = double(w) / (2.0 * double(v.camera.tan_fovx));
            const double fy = double(h) / (2.0 * double(v.camera.tan_fovy));
            const double cx = static_cast<double>(camera_cx_px(v.camera, w));
            const double cy = static_cast<double>(camera_cy_px(v.camera, h));
            const int ix = static_cast<int>(std::llround(fx * (px / pz) + cx));
            const int iy = static_cast<int>(std::llround(fy * (py / pz) + cy));
            if (ix < 1 || iy < 1 || ix >= int(w) - 1 || iy >= int(h) - 1) continue;
            const size_t p_idx = size_t(iy) * size_t(w) + size_t(ix);
            if (msk && msk->data_as<uint8_t>()[p_idx] == 0u) continue;
            const size_t plane = size_t(w) * size_t(h);
            const uint8_t* ptr = img->data_as<uint8_t>();
            obs.push_back({static_cast<uint16_t>(vi), {ptr[p_idx], ptr[plane + p_idx], ptr[2u * plane + p_idx]}});
        }
        if (obs.size() >= 3u) tracks.push_back(std::move(obs));
    }
    if (tracks.size() < 16u) return stats;
    stats.tracks_used = tracks.size();

    std::array<std::vector<double>, 3> logs;
    for (int c = 0; c < 3; ++c) {
        logs[c].assign(V, 0.0);
        struct ChObs { uint16_t view; double lv; };
        std::vector<std::vector<ChObs>> seen;
        seen.reserve(tracks.size());
        for (const auto& t : tracks) {
            std::vector<ChObs> co;
            for (const auto& o : t) {
                if (o.rgb[c] >= 20u && o.rgb[c] <= 225u) {
                    co.push_back({o.view, log_table[o.rgb[c]]});
                }
            }
            if (co.size() >= 2u) seen.push_back(std::move(co));
        }
        if (seen.empty()) continue;

        for (int round = 0; round < 6; ++round) {
            const double scale = (round == 0) ? 1.0 : 0.15;
            std::vector<double> a(V * V, 0.0), b(V, 0.0);
            for (size_t i = 0; i < V; ++i) a[i * V + i] = 2.0;  // Fixes global brightness gauge.
            std::vector<double> vals, ws;
            for (const auto& list : seen) {
                vals.clear();
                ws.clear();
                vals.reserve(list.size());
                for (const auto& co : list) vals.push_back(co.lv + logs[c][co.view]);
                std::vector<double> sorted_v = vals;
                std::nth_element(sorted_v.begin(), sorted_v.begin() + sorted_v.size() / 2, sorted_v.end());
                const double med = sorted_v[sorted_v.size() / 2];
                double total = 0.0, mean = 0.0;
                ws.reserve(list.size());
                for (size_t k = 0; k < list.size(); ++k) {
                    const double d = (vals[k] - med) / scale;
                    const double w = 1.0 / (1.0 + d * d);
                    ws.push_back(w);
                    total += w;
                    mean += w * list[k].lv;
                }
                if (total <= 1.0e-12) continue;
                mean /= total;
                for (size_t i = 0; i < list.size(); ++i) {
                    const size_t vi = list[i].view;
                    const double wi = ws[i];
                    b[vi] += wi * (mean - list[i].lv);
                    a[vi * V + vi] += wi;
                    for (size_t j = 0; j < list.size(); ++j) {
                        a[vi * V + list[j].view] -= wi * ws[j] / total;
                    }
                }
            }
            if (color_match_detail::solve_symmetric(a, b, static_cast<int>(V))) {
                logs[c] = std::move(b);
            }
        }
    }

    double max_abs = 0.0;
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < V; ++i) max_abs = std::max(max_abs, std::fabs(logs[c][i]));
    }
    if (max_abs <= 0.02) return stats;

    float min_g = 1.0e9f, max_g = 0.0f;
    for (size_t i = 0; i < V; ++i) {
        std::array<std::array<uint8_t, 256>, 3> lut{};
        for (int c = 0; c < 3; ++c) {
            const double gain = std::exp(std::clamp(logs[c][i], -1.6, 1.6));
            min_g = std::min(min_g, static_cast<float>(gain));
            max_g = std::max(max_g, static_cast<float>(gain));
            for (int v = 0; v < 256; ++v) {
                const double l = color_match_detail::srgb_to_linear(double(v) / 255.0);
                const double adj = color_match_detail::linear_to_srgb(color_match_detail::adjust_linear(l, gain));
                lut[c][v] = static_cast<uint8_t>(std::clamp(std::llround(adj * 255.0), 0ll, 255ll));
            }
        }
        auto& tv = scene.train_views[i];
        tv.color_match_lut = lut;
        tv.has_color_match_lut = true;
        color_match_detail::apply_gain_to_u8_chw(tv.image_chw, tv.width, tv.height, lut.data());
        color_match_detail::apply_gain_to_u8_chw(tv.image_chw_half, tv.width_half, tv.height_half, lut.data());
        color_match_detail::apply_gain_to_u8_chw(tv.image_chw_quarter, tv.width_quarter, tv.height_quarter, lut.data());
    }
    stats.applied = true;
    stats.min_gain = min_g;
    stats.max_gain = max_g;
    return stats;
}

}  // namespace igs_metal
