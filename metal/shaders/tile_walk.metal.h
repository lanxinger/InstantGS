#pragma once

#include "shader_types.h"

// Shared exact tile-walk geometry matching instantgs/rasterizer/tile_walk.cuh.
// Used identically by preprocess.metal (Count) and binning.metal (Emit) so emitted
// pair counts match prefix-scanned offsets exactly.

struct TileWalkGeometry {
    bool valid;
    bool along_y;
    float disc;
    float t;
    float inv_a_v;
    float2 lo;
    float2 hi;
    float u_at_v_lo;
    float u_at_v_hi;
    int2 rect_lo;
    int2 rect_hi;
    int2 cut_lo;
    int2 cut_hi;
};

inline float2 igs_ellipse_intersection(
    float3 con, float disc, float t, float2 p, bool along_y, float u_line, float inv_a_v)
{
    const float h = u_line - (along_y ? p.y : p.x);
    const float a_v = along_y ? con.x : con.z;
    const float root = sqrt(max(0.0f, disc * h * h + t * a_v));
    const float p_v = along_y ? p.x : p.y;
    return float2((-con.y * h - root) * inv_a_v + p_v, (-con.y * h + root) * inv_a_v + p_v);
}

inline int2 igs_slice_tiles(
    thread const TileWalkGeometry& g, float u0, float u1, float2 lower, float2 upper,
    float inv_tile_v, int2 rect_lo, int2 rect_hi)
{
    const bool holds_v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
    const bool holds_v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
    const float v_lo = holds_v_lo ? g.lo.y : min(lower.x, upper.x);
    const float v_hi = holds_v_hi ? g.hi.y : max(lower.y, upper.y);
    return int2(
        max(rect_lo.y, min(rect_hi.y, int(v_lo * inv_tile_v))),
        min(rect_hi.y, max(rect_lo.y, int(v_hi * inv_tile_v + 1.0f))));
}

inline uint32_t igs_walk_tile_id(bool along_y, int u, int v, uint32_t grid_x)
{
    return along_y ? (uint32_t(u) * grid_x + uint32_t(v)) : (uint32_t(v) * grid_x + uint32_t(u));
}

inline float2 igs_first_span(thread const TileWalkGeometry& g, float3 con, float2 p, float u)
{
    return (g.lo.x <= u)
        ? igs_ellipse_intersection(con, g.disc, g.t, p, g.along_y, u, g.inv_a_v)
        : float2(g.hi.y, g.lo.y);
}

// con = (conic_a, conic_b, conic_c) positive-definite negated conic scaled by -0.5*log2(e).
inline TileWalkGeometry igs_prepare_tile_walk(
    float2 p, float3 con, float opacity, uint32_t grid_x, uint32_t grid_y,
    float compact_box_mult, float2 last_pixel)
{
    TileWalkGeometry g;
    g.valid = false;
    const float disc = con.y * con.y - con.x * con.z;
    const float t_full = log2(opacity * IGS_INV_MIN_ALPHA);
    const float t = compact_box_mult * t_full;
    if (!(con.x > 0.0f && disc < 0.0f && isfinite(disc) && t >= 0.0f && isfinite(t))) {
        return g;
    }

    const float inv_neg_disc = 1.0f / (-disc);
    const float scale = t * inv_neg_disc;
    const float2 radius = float2(sqrt(scale * con.z), sqrt(scale * con.x));
    const float2 lo = p - radius;
    const float2 hi = p + radius;

    const int2 rect_lo = int2(
        max(0, min(int(grid_x), int(lo.x / float(IGS_BLOCK_X)))),
        max(0, min(int(grid_y), int(lo.y / float(IGS_BLOCK_Y)))));
    const int2 rect_hi = int2(
        max(0, min(int(grid_x), int(hi.x / float(IGS_BLOCK_X) + 1.0f))),
        max(0, min(int(grid_y), int(hi.y / float(IGS_BLOCK_Y) + 1.0f))));
    const int tiles_x = rect_hi.x - rect_lo.x;
    const int tiles_y = rect_hi.y - rect_lo.y;
    if (tiles_x <= 0 || tiles_y <= 0) {
        return g;
    }

    const float cut_t = t_full + IGS_CUTOFF_MARGIN_BASE + IGS_CUTOFF_MARGIN_TERMS
        * (8.0f * con.x * con.z * inv_neg_disc * t_full + 256.0f * con.x + 64.0f * con.z);
    const float half_x = sqrt(max(0.0f, cut_t * con.z * inv_neg_disc));
    const float half_y = sqrt(max(0.0f, cut_t * con.x * inv_neg_disc));
    const int2 pix_min = int2(int(max(ceil(p.x - half_x), 0.0f)), int(max(ceil(p.y - half_y), 0.0f)));
    const int2 pix_max = int2(int(min(floor(p.x + half_x), last_pixel.x)),
                              int(min(floor(p.y + half_y), last_pixel.y)));
    const int2 cut_lo = int2(max(rect_lo.x, pix_min.x >> 4), max(rect_lo.y, pix_min.y >> 3));
    int2 cut_hi = int2(min(rect_hi.x, (pix_max.x >> 4) + 1), min(rect_hi.y, (pix_max.y >> 3) + 1));
    if (pix_min.x > pix_max.x || pix_min.y > pix_max.y) {
        cut_hi.x = cut_lo.x;
    }

    const bool along_y = tiles_y < tiles_x;
    const float u = along_y ? p.y : p.x;
    const float radius_v = along_y ? radius.x : radius.y;
    const float inv_a_u = 1.0f / (along_y ? con.z : con.x);
    const float shift = con.y * radius_v * inv_a_u;

    g.along_y = along_y;
    g.disc = disc;
    g.t = t;
    g.inv_a_v = 1.0f / (along_y ? con.x : con.z);
    g.lo = along_y ? float2(lo.y, lo.x) : lo;
    g.hi = along_y ? float2(hi.y, hi.x) : hi;
    g.u_at_v_lo = u + shift;
    g.u_at_v_hi = u - shift;
    g.rect_lo = along_y ? int2(rect_lo.y, rect_lo.x) : rect_lo;
    g.rect_hi = along_y ? int2(rect_hi.y, rect_hi.x) : rect_hi;
    g.cut_lo = along_y ? int2(cut_lo.y, cut_lo.x) : cut_lo;
    g.cut_hi = along_y ? int2(cut_hi.y, cut_hi.x) : cut_hi;
    g.valid = true;
    return g;
}

inline uint32_t igs_count_tiles(thread const TileWalkGeometry& g, float3 con, float2 p)
{
    const int2 rect_lo = g.cut_lo;
    const int2 rect_hi = g.cut_hi;
    const float tile_u = g.along_y ? float(IGS_BLOCK_Y) : float(IGS_BLOCK_X);
    const float inv_tile_v = g.along_y ? (1.0f / float(IGS_BLOCK_X)) : (1.0f / float(IGS_BLOCK_Y));
    const float2 empty_span = float2(g.hi.y, g.lo.y);

    float u0 = float(rect_lo.x) * tile_u;
    float2 lower = igs_first_span(g, con, p, u0);
    float2 upper = empty_span;
    uint32_t touched = 0u;
    for (int u = rect_lo.x; u < rect_hi.x; ++u) {
        const float u1 = u0 + tile_u;
        if (u1 <= g.hi.x) {
            upper = igs_ellipse_intersection(con, g.disc, g.t, p, g.along_y, u1, g.inv_a_v);
        }
        const int2 tiles = igs_slice_tiles(g, u0, u1, lower, upper, inv_tile_v, rect_lo, rect_hi);
        touched += uint32_t(max(0, tiles.y - tiles.x));
        lower = upper;
        u0 = u1;
    }
    return touched;
}
