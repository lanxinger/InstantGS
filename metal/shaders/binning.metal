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

// Wave 7: GPU-driven indirect dispatch preparation (1 thread) eliminating cb1 -> CPU -> cb2 sync.
kernel void prepare_indirect_dispatch(
    device const uint32_t* total_pairs_buf [[buffer(0)]],
    device IndirectPipelineState* out      [[buffer(1)]],
    constant IndirectPrepUniforms& u       [[buffer(2)]],
    uint gid                               [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    const uint32_t total = total_pairs_buf[0];
    const uint32_t overflow = (total > u.pair_capacity) ? 1u : 0u;
    const uint32_t clamped = (overflow != 0u) ? 0u : total;

    out->overflow = overflow;
    out->total_pairs = total;
    out->clamped_pairs = clamped;
    out->pad0 = 0u;

    out->bin_u.num_gaussians = u.num_gaussians;
    out->bin_u.num_tiles = u.num_tiles;
    out->bin_u.num_pairs = clamped;
    out->bin_u.grid_x = u.grid_x;
    out->bin_u.grid_y = u.grid_y;
    out->bin_u.compact_box_mult = u.compact_box_mult;
    out->bin_u.last_pixel_x = u.last_pixel_x;
    out->bin_u.last_pixel_y = u.last_pixel_y;
    out->bin_u.tile_bits = u.tile_bits;
    out->bin_u.depth_bits = u.depth_bits;
    out->bin_u.pad0 = 0u;
    out->bin_u.pad1 = 0u;

    const bool do_sort = (clamped > 1u);
    const uint32_t radix_blocks = do_sort ? ((clamped + IGS_RADIX_BLOCK_ITEMS - 1u) / IGS_RADIX_BLOCK_ITEMS) : 0u;
    for (uint32_t p = 0u; p < 4u; ++p) {
        out->radix_u[p].count = clamped;
        out->radix_u[p].num_blocks = radix_blocks;
        out->radix_u[p].bit_shift = p * IGS_RADIX_BITS;
        out->radix_u[p].pad = 0u;
    }

    const uint32_t hist_count = do_sort ? (IGS_RADIX_BINS * radix_blocks) : 0u;
    const uint32_t nb0 = (hist_count > 0u) ? ((hist_count + IGS_SCAN_BLOCK_ITEMS - 1u) / IGS_SCAN_BLOCK_ITEMS) : 0u;
    const uint32_t nb1 = (nb0 > 1u) ? ((nb0 + IGS_SCAN_BLOCK_ITEMS - 1u) / IGS_SCAN_BLOCK_ITEMS) : 0u;
    const uint32_t nb2 = (nb1 > 1u) ? ((nb1 + IGS_SCAN_BLOCK_ITEMS - 1u) / IGS_SCAN_BLOCK_ITEMS) : 0u;

    out->scan_l0_u.count = hist_count; out->scan_l0_u.num_blocks = nb0; out->scan_l0_u.write_total = 0u; out->scan_l0_u.pad = 0u;
    out->scan_l1_u.count = nb0;        out->scan_l1_u.num_blocks = nb1; out->scan_l1_u.write_total = 0u; out->scan_l1_u.pad = 0u;
    out->scan_l2_u.count = nb1;        out->scan_l2_u.num_blocks = nb2; out->scan_l2_u.write_total = 0u; out->scan_l2_u.pad = 0u;

    const uint32_t dup_tgs = (clamped > 0u) ? ((u.num_gaussians + 127u) / 128u) : 0u;
    const uint32_t rng_tgs = (clamped > 0u) ? ((clamped + 255u) / 256u) : 0u;
    const uint32_t g_tgs128 = (overflow == 0u) ? ((u.num_gaussians + 127u) / 128u) : 0u;
    const uint32_t rest_elems = u.num_gaussians * IGS_SH_REST_VALUES;
    const uint32_t rest_tgs256 = (overflow == 0u) ? ((rest_elems + 255u) / 256u) : 0u;

    out->args_dup       = { dup_tgs, 1u, 1u, 0u };
    out->args_radix     = { radix_blocks, 1u, 1u, 0u };
    out->args_scan_l0   = { nb0, 1u, 1u, 0u };
    out->args_scan_l1   = { nb1, 1u, 1u, 0u };
    out->args_scan_l2   = { nb2, 1u, 1u, 0u };
    out->args_scan_add1 = { nb1, 1u, 1u, 0u };
    out->args_scan_add0 = { (nb0 > 1u) ? nb0 : 0u, 1u, 1u, 0u };
    out->args_ranges    = { rng_tgs, 1u, 1u, 0u };
    out->args_bwd_prep  = { g_tgs128, 1u, 1u, 0u };
    out->args_adam_g    = { g_tgs128, 1u, 1u, 0u };
    out->args_adam_rest = { rest_tgs256, 1u, 1u, 0u };
    out->args_adam_app  = { (overflow == 0u) ? 1u : 0u, 1u, 1u, 0u };
    out->args_bilagrid  = { (overflow == 0u) ? ((IGS_BILAGRID_ELEMS + 255u) / 256u) : 0u, 1u, 1u, 0u };
}

// Wave 16: Builds parallel slices for straggler tiles with length > u.slice_len (no prefix scan needed).
kernel void build_tile_slices(
    device const TileRange* ranges         [[buffer(0)]],
    device TileRange* tile_slice_ranges    [[buffer(1)]],
    device TileSlice* slices               [[buffer(2)]],
    device uint32_t* slice_active          [[buffer(3)]],
    device atomic_uint* slice_counter      [[buffer(4)]],
    device atomic_uint* slice_overflow     [[buffer(5)]],
    constant SliceBuildUniforms& u         [[buffer(6)]],
    uint tile_id                           [[thread_position_in_grid]])
{
    if (tile_id >= u.num_tiles) return;
    const TileRange r = ranges[tile_id];
    const uint32_t len = (r.end > r.start) ? (r.end - r.start) : 0u;
    if (len <= u.slice_len) {
        tile_slice_ranges[tile_id] = {0u, 0u};
        return;
    }
    const uint32_t count = (len + u.slice_len - 1u) / u.slice_len;
    const uint32_t base = atomic_fetch_add_explicit(slice_counter, count, memory_order_relaxed);
    if (base + count > u.slice_cap) {
        atomic_store_explicit(slice_overflow, 1u, memory_order_relaxed);
        tile_slice_ranges[tile_id] = {0u, 0u};
        // Explicitly invalidate any in-bounds slots reserved by this rejected allocation
        // so indirect dispatch never executes stale descriptors or active flags.
        const uint32_t cap_end = min(base + count, u.slice_cap);
        for (uint32_t s = base; s < cap_end; ++s) {
            slices[s] = {0u, 0u, 0u, 0u};
            slice_active[s] = 0u;
        }
        return;
    }
    tile_slice_ranges[tile_id] = {base, base + count};
    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t beg = r.start + k * u.slice_len;
        slices[base + k] = {tile_id, beg, min(beg + u.slice_len, r.end), 0u};
    }
}

// Single-thread indirect dispatch arg prep for render_forward_slices & backward_render_slices.
kernel void prepare_slice_dispatch(
    device SliceMeta* meta         [[buffer(0)]],
    constant SliceBuildUniforms& u [[buffer(1)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    const uint32_t used = min(meta->counter, u.slice_cap);
    meta->total_slices = used;
    meta->args_slices = {used, 1u, 1u, 0u};
}
