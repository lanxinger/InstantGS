#include "shader_types.h"
#include "tile_walk.metal.h"

kernel void duplicate_with_keys(
    device const Mean2DConicOpacity* projected [[buffer(0)]],
    device const uint32_t* tiles_touched       [[buffer(1)]],
    device const uint32_t* point_offsets       [[buffer(2)]],
    device uint64_t* keys_out                  [[buffer(3)]],
    device uint32_t* vals_out                  [[buffer(4)]],
    constant BinningUniforms& u                [[buffer(5)]],
    uint idx                                   [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    const uint32_t expected = tiles_touched[idx];
    if (expected == 0u) return;

    const Mean2DConicOpacity g_in = projected[idx];
    const float2 p = float2(g_in.x, g_in.y);
    const float3 con = float3(g_in.conic_a, g_in.conic_b, g_in.conic_c);
    const float2 last_pixel = float2(u.last_pixel_x, u.last_pixel_y);
    const TileWalkGeometry geom = igs_prepare_tile_walk(
        p, con, g_in.opacity, u.grid_x, u.grid_y, u.compact_box_mult, last_pixel);
    if (!geom.valid) return;

    // Exact IEEE-754 float depth bits (valid strictly increasing order since depth > 0).
    const uint32_t depth_bits = as_type<uint32_t>(g_in.depth);
    const int2 rect_lo = geom.cut_lo;
    const int2 rect_hi = geom.cut_hi;
    const float tile_u = geom.along_y ? float(IGS_BLOCK_Y) : float(IGS_BLOCK_X);
    const float inv_tile_v = geom.along_y ? (1.0f / float(IGS_BLOCK_X)) : (1.0f / float(IGS_BLOCK_Y));
    const float2 empty_span = float2(geom.hi.y, geom.lo.y);

    float u0 = float(rect_lo.x) * tile_u;
    float2 lower = igs_first_span(geom, con, p, u0);
    float2 upper = empty_span;
    uint32_t off = point_offsets[idx];
    uint32_t written = 0u;

    for (int u_slice = rect_lo.x; u_slice < rect_hi.x; ++u_slice) {
        const float u1 = u0 + tile_u;
        if (u1 <= geom.hi.x) {
            upper = igs_ellipse_intersection(con, geom.disc, geom.t, p, geom.along_y, u1, geom.inv_a_v);
        }
        const int2 tiles = igs_slice_tiles(geom, u0, u1, lower, upper, inv_tile_v, rect_lo, rect_hi);
        for (int v_slice = tiles.x; v_slice < tiles.y; ++v_slice) {
            if (written < expected) {
                const uint32_t tile_id = igs_walk_tile_id(geom.along_y, u_slice, v_slice, u.grid_x);
                keys_out[off + written] = (uint64_t(tile_id) << 32) | uint64_t(depth_bits);
                vals_out[off + written] = idx;
                ++written;
            }
        }
        lower = upper;
        u0 = u1;
    }
}

kernel void clear_tile_ranges(
    device TileRange* ranges    [[buffer(0)]],
    constant uint32_t& count    [[buffer(1)]],
    uint gid                    [[thread_position_in_grid]])
{
    if (gid >= count) return;
    ranges[gid].start = 0u;
    ranges[gid].end = 0u;
}

kernel void identify_tile_ranges(
    device const uint64_t* keys_sorted [[buffer(0)]],
    device TileRange* ranges           [[buffer(1)]],
    constant BinningUniforms& u        [[buffer(2)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= u.num_pairs) return;
    const uint32_t cur_tile = uint32_t(keys_sorted[idx] >> 32);
    if (cur_tile >= u.num_tiles) return;

    if (idx == 0u) {
        ranges[cur_tile].start = 0u;
    } else {
        const uint32_t prev_tile = uint32_t(keys_sorted[idx - 1u] >> 32);
        if (cur_tile != prev_tile) {
            if (prev_tile < u.num_tiles) {
                ranges[prev_tile].end = idx;
            }
            ranges[cur_tile].start = idx;
        }
    }
    if (idx == u.num_pairs - 1u) {
        ranges[cur_tile].end = u.num_pairs;
    }
}

// 32-bit packed (tile_id, fp32_prefix_depth) fast path for num_tiles <= 65535.
kernel void duplicate_with_keys_u32(
    device const Mean2DConicOpacity* projected [[buffer(0)]],
    device const uint32_t* tiles_touched       [[buffer(1)]],
    device const uint32_t* point_offsets       [[buffer(2)]],
    device uint32_t* keys_out                  [[buffer(3)]],
    device uint32_t* vals_out                  [[buffer(4)]],
    constant BinningUniforms& u                [[buffer(5)]],
    uint idx                                   [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    const uint32_t expected = tiles_touched[idx];
    if (expected == 0u) return;

    const Mean2DConicOpacity g_in = projected[idx];
    const float2 p = float2(g_in.x, g_in.y);
    const float3 con = float3(g_in.conic_a, g_in.conic_b, g_in.conic_c);
    const float2 last_pixel = float2(u.last_pixel_x, u.last_pixel_y);
    const TileWalkGeometry geom = igs_prepare_tile_walk(
        p, con, g_in.opacity, u.grid_x, u.grid_y, u.compact_box_mult, last_pixel);
    if (!geom.valid) return;

    // Positive IEEE-754 float: drop sign bit (always 0) and keep top (32 - tile_bits) depth bits.
    const uint32_t d_raw = as_type<uint32_t>(g_in.depth);
    const uint32_t d_quant = (d_raw << 1u) >> u.tile_bits;
    const int2 rect_lo = geom.cut_lo;
    const int2 rect_hi = geom.cut_hi;
    const float tile_u = geom.along_y ? float(IGS_BLOCK_Y) : float(IGS_BLOCK_X);
    const float inv_tile_v = geom.along_y ? (1.0f / float(IGS_BLOCK_X)) : (1.0f / float(IGS_BLOCK_Y));
    const float2 empty_span = float2(geom.hi.y, geom.lo.y);

    float u0 = float(rect_lo.x) * tile_u;
    float2 lower = igs_first_span(geom, con, p, u0);
    float2 upper = empty_span;
    uint32_t off = point_offsets[idx];
    uint32_t written = 0u;

    for (int u_slice = rect_lo.x; u_slice < rect_hi.x; ++u_slice) {
        const float u1 = u0 + tile_u;
        if (u1 <= geom.hi.x) {
            upper = igs_ellipse_intersection(con, geom.disc, geom.t, p, geom.along_y, u1, geom.inv_a_v);
        }
        const int2 tiles = igs_slice_tiles(geom, u0, u1, lower, upper, inv_tile_v, rect_lo, rect_hi);
        for (int v_slice = tiles.x; v_slice < tiles.y; ++v_slice) {
            if (written < expected) {
                const uint32_t tile_id = igs_walk_tile_id(geom.along_y, u_slice, v_slice, u.grid_x);
                keys_out[off + written] = (tile_id << u.depth_bits) | d_quant;
                vals_out[off + written] = idx;
                ++written;
            }
        }
        lower = upper;
        u0 = u1;
    }
}

kernel void identify_tile_ranges_u32(
    device const uint32_t* keys_sorted [[buffer(0)]],
    device TileRange* ranges           [[buffer(1)]],
    constant BinningUniforms& u        [[buffer(2)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= u.num_pairs) return;
    const uint32_t cur_tile = keys_sorted[idx] >> u.depth_bits;
    if (cur_tile >= u.num_tiles) return;

    if (idx == 0u) {
        ranges[cur_tile].start = 0u;
    } else {
        const uint32_t prev_tile = keys_sorted[idx - 1u] >> u.depth_bits;
        if (cur_tile != prev_tile) {
            if (prev_tile < u.num_tiles) {
                ranges[prev_tile].end = idx;
            }
            ranges[cur_tile].start = idx;
        }
    }
    if (idx == u.num_pairs - 1u) {
        ranges[cur_tile].end = u.num_pairs;
    }
}
