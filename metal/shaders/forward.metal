#include "shader_types.h"

kernel void fill_background_buffer(
    device float* out_chw        [[buffer(0)]],
    constant RenderUniforms& u   [[buffer(1)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    out_chw[p] = u.bg_r;
    out_chw[plane + p] = u.bg_g;
    out_chw[2u * plane + p] = u.bg_b;
}

kernel void fill_background_texture(
    texture2d<float, access::write> out_tex [[texture(0)]],
    constant RenderUniforms& u              [[buffer(0)]],
    uint2 gid                               [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    out_tex.write(float4(clamp(u.bg_r, 0.0f, 1.0f),
                         clamp(u.bg_g, 0.0f, 1.0f),
                         clamp(u.bg_b, 0.0f, 1.0f), 1.0f), gid);
}

inline float3 evaluate_tile_pixel(
    device const TileRange* ranges,
    device const uint32_t* point_list,
    device const Mean2DConicOpacity* projected,
    device const RGBOpacity* rgb_opacity,
    constant RenderUniforms& u,
    threadgroup float2* shared_xy,
    threadgroup packed_float3* shared_conic,
    threadgroup half4* shared_rgb,
    threadgroup uint32_t* sg_active,
    uint2 tg_id,
    uint2 local_xy,
    uint local_rank,
    uint sg_id,
    uint lane)
{
    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = projected[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = float4(shared_rgb[j]);
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    // conic_a, conic_b, conic_c already include +0.5 * log2(e).
                    const float mahal = con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy;
                    float alpha;
                    if (c.w > 0.0f) {
                        // SOG v3 §3.6 opaque-core profile (cutoff c = 3.0, f = exp(-4.5)).
                        const float r2 = mahal * (2.0f / IGS_LOG2E);
                        if (r2 > 9.0f) continue;
                        const float s = max(0.0f, sqrt(max(r2, 0.0f)) - c.w * 3.0f) / max(1.0f - c.w, 1.0e-4f);
                        alpha = min(IGS_MAX_ALPHA, max(0.0f, (exp(-0.5f * s * s) - 0.0111089965f) / 0.9888910035f));
                        if (alpha < (1.0f / IGS_INV_MIN_ALPHA)) continue;
                    } else {
                        const float power = c.w - mahal;
                        if (power < IGS_MIN_ALPHA_LOG2) continue;
                        alpha = min(IGS_MAX_ALPHA, exp2(power));
                    }
                    const float next_T = T * (1.0f - alpha);
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    T = next_T;
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) {
                sg_active[sg_id] = act;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) {
                break;
            }
        }
    }

    return C + T * float3(u.bg_r, u.bg_g, u.bg_b);
}

kernel void render_forward_buffer(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device float* out_chw                    [[buffer(4)]],
    constant RenderUniforms& u               [[buffer(5)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];

    const float3 color = evaluate_tile_pixel(
        ranges, point_list, proj, rgb_opacity, u,
        shared_xy, shared_conic, shared_rgb, sg_active, tg_id, local_xy, local_rank, sg_id, lane);

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    if (pix_x < u.width && pix_y < u.height) {
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
    }
}

kernel void render_forward_texture(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    texture2d<float, access::write> out_tex  [[texture(0)]],
    constant RenderUniforms& u               [[buffer(4)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];

    const float3 color = evaluate_tile_pixel(
        ranges, point_list, proj, rgb_opacity, u,
        shared_xy, shared_conic, shared_rgb, sg_active, tg_id, local_xy, local_rank, sg_id, lane);

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    if (pix_x < u.width && pix_y < u.height) {
        out_tex.write(float4(clamp(color, 0.0f, 1.0f), 1.0f), uint2(pix_x, pix_y));
    }
}

// Training forward pass: compact FP32 tile cache (drops dead opacity/depth/pad fields, -25% TG mem).
kernel void render_forward_training(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device float* out_chw                    [[buffer(4)]],
    device uint32_t* n_contrib               [[buffer(5)]],
    device float* final_T                    [[buffer(6)]],
    device uint32_t* tile_max_contrib        [[buffer(7)]],
    constant RenderUniforms& u               [[buffer(8)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];
    threadgroup uint32_t sg_max[4];  // 128 / 32 = 4 SIMD groups

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);
    uint32_t last_contrib = 0u;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = float4(pc.r, pc.g, pc.b, pc.opacity_exp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = shared_rgb[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) {
                        continue;
                    }
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    T *= (1.0f - alpha);
                    last_contrib = base_offset + j + 1u;
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) {
                sg_active[sg_id] = act;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) {
                break;
            }
        }
    }

    const uint32_t smax = simd_max(inside ? last_contrib : 0u);
    if (lane == 0u) {
        sg_max[sg_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const uint32_t tmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
        tile_max_contrib[tile_id] = tmax;
    }

    if (inside) {
        const float3 color = C + T * float3(u.bg_r, u.bg_g, u.bg_b);
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
        n_contrib[p] = last_contrib;
        final_T[p] = T;
    }
}

// Wave 16: Short-tile fast pass that immediately skips tiles handled by parallel slices.
kernel void render_forward_training_short(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device float* out_chw                    [[buffer(4)]],
    device uint32_t* n_contrib               [[buffer(5)]],
    device float* final_T                    [[buffer(6)]],
    device uint32_t* tile_max_contrib        [[buffer(7)]],
    device const TileRange* tile_slice_ranges[[buffer(8)]],
    constant RenderUniforms& u               [[buffer(9)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange sr = tile_slice_ranges[tile_id];
    if (sr.end > sr.start) return;

    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];
    threadgroup uint32_t sg_max[4];

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);
    uint32_t last_contrib = 0u;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = float4(pc.r, pc.g, pc.b, pc.opacity_exp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = shared_rgb[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) {
                        continue;
                    }
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    T *= (1.0f - alpha);
                    last_contrib = base_offset + j + 1u;
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    const uint32_t smax = simd_max(inside ? last_contrib : 0u);
    if (lane == 0u) sg_max[sg_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        tile_max_contrib[tile_id] = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    }

    if (inside) {
        const float3 color = C + T * float3(u.bg_r, u.bg_g, u.bg_b);
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
        n_contrib[p] = last_contrib;
        final_T[p] = T;
    }
}

// Wave 16: Parallel forward slice blending (1 TG per slice, starts from C=0, T=1).
kernel void render_forward_slices(
    device const TileSlice* slices           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device float4* slice_states              [[buffer(4)]],
    constant RenderUniforms& u               [[buffer(5)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];

    const uint32_t slice_idx = tg_id.x;
    const TileSlice sl = slices[slice_idx];
    const uint32_t num_splats = (sl.end > sl.begin) ? (sl.end - sl.begin) : 0u;
    if (num_splats == 0u) return;
    const uint32_t tx = sl.tile_id % u.grid_x;
    const uint32_t ty = sl.tile_id / u.grid_x;
    const uint32_t pix_x = tx * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = ty * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[sl.begin + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = float4(pc.r, pc.g, pc.b, pc.opacity_exp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = shared_rgb[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) continue;
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    T *= (1.0f - alpha);
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    slice_states[uint64_t(slice_idx) * uint64_t(IGS_BLOCK_SIZE) + uint64_t(local_rank)] = float4(C, T);
}

// Wave 16: Composes each sliced tile's slice states front-to-back and stores entering (C_front, T_front)
// back into slice_states in place for parallel front-to-back backward_render_slices.
kernel void join_slices_forward(
    device const TileRange* tile_slice_ranges [[buffer(0)]],
    device float4* slice_states               [[buffer(1)]],
    device uint32_t* slice_active             [[buffer(2)]],
    device float* out_chw                     [[buffer(3)]],
    device uint32_t* n_contrib                [[buffer(4)]],
    device float* final_T                     [[buffer(5)]],
    device uint32_t* tile_max_contrib         [[buffer(6)]],
    constant RenderUniforms& u                [[buffer(7)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange sr = tile_slice_ranges[tile_id];
    if (sr.end <= sr.start) return;

    threadgroup uint32_t sg_act[4];
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);

    float4 front = float4(0.0f, 0.0f, 0.0f, 1.0f);
    for (uint32_t s = sr.start; s < sr.end; ++s) {
        const bool alive = inside && (front.w > IGS_STOP_TRANSMITTANCE);
        const uint32_t any_sg = simd_any(alive) ? 1u : 0u;
        if (lane == 0u) sg_act[sg_id] = any_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t any_tile = (sg_act[0] | sg_act[1]) | (sg_act[2] | sg_act[3]);
        if (local_rank == 0u) slice_active[s] = any_tile;

        const uint64_t idx = uint64_t(s) * uint64_t(IGS_BLOCK_SIZE) + uint64_t(local_rank);
        const float4 cur = slice_states[idx];
        slice_states[idx] = front;
        if (alive) {
            front = float4(front.xyz + front.w * cur.xyz, front.w * cur.w);
        }
        // Barrier ensures sg_act[0..3] aren't overwritten before every simdgroup reads them.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (local_rank == 0u) {
        tile_max_contrib[tile_id] = 0u;  // Signals unsliced backward_render to skip this tile.
    }
    if (inside) {
        const float3 color = front.xyz + front.w * float3(u.bg_r, u.bg_g, u.bg_b);
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
        n_contrib[p] = 0u;
        final_T[p] = front.w;
    }
}

// Smooth Turbo polynomial colormap (Google AI Blog, Anton Mikhailov).
inline float3 turbo_colormap(float t) {
    t = clamp(t, 0.0f, 1.0f);
    const float4 kRedVec4   = float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const float4 kGreenVec4 = float4(0.09140261f, 2.19418839f,   4.84296658f, -14.18503333f);
    const float4 kBlueVec4  = float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const float2 kRedVec2   = float2(-152.94239396f, 59.28637943f);
    const float2 kGreenVec2 = float2(   4.27729857f,  2.82956604f);
    const float2 kBlueVec2  = float2( -89.90310912f, 27.34824973f);

    const float4 v4 = float4(1.0f, t, t * t, t * t * t);
    const float2 v2 = v4.zw * v4.z;
    return clamp(float3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)), 0.0f, 1.0f);
}

// Renders expected inverse depth (sum(w / max(depth, 1e-4)) / sum(w)) mapped through Turbo.
// u.bg_r = inv_near, u.bg_g = inv_far.
kernel void render_forward_depth_texture(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    texture2d<float, access::write> out_tex  [[texture(0)]],
    constant RenderUniforms& u               [[buffer(4)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float2 shared_op_invz[IGS_BLOCK_SIZE];  // (opacity_exp, 1/depth)
    threadgroup uint32_t sg_active[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float inv_z_acc = 0.0f;
    float weight_acc = 0.0f;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_op_invz[local_rank] = float2(pc.opacity_exp, 1.0f / max(pg.depth, 1.0e-4f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float2 oz = shared_op_invz[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float mahal = con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy;
                    float alpha;
                    if (oz.x > 0.0f) {
                        // Match SOG v3 §3.6 opaque-core profile used in color & temporal kernels.
                        const float r2 = mahal * (2.0f / IGS_LOG2E);
                        if (r2 > 9.0f) continue;
                        const float s = max(0.0f, sqrt(max(r2, 0.0f)) - oz.x * 3.0f) / max(1.0f - oz.x, 1.0e-4f);
                        alpha = min(IGS_MAX_ALPHA, max(0.0f, (exp(-0.5f * s * s) - 0.0111089965f) / 0.9888910035f));
                        if (alpha < (1.0f / IGS_INV_MIN_ALPHA)) continue;
                    } else {
                        const float power = oz.x - mahal;
                        if (power < IGS_MIN_ALPHA_LOG2) continue;
                        alpha = min(IGS_MAX_ALPHA, exp2(power));
                    }
                    const float w = T * alpha;
                    inv_z_acc += w * oz.y;
                    weight_acc += w;
                    T *= (1.0f - alpha);
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    if (inside) {
        if (weight_acc < 1.0e-4f) {
            out_tex.write(float4(0.05f, 0.06f, 0.08f, 1.0f), uint2(pix_x, pix_y));
        } else {
            const float inv_z = inv_z_acc / weight_acc;
            const float inv_near = u.bg_r;
            const float inv_far = u.bg_g;
            const float t = (inv_z - inv_far) / max(inv_near - inv_far, 1.0e-5f);
            out_tex.write(float4(turbo_colormap(t), 1.0f), uint2(pix_x, pix_y));
        }
    }
}

// Training forward pass with expected view-space depth output (D = sum(w * z) / (1 - T)).
kernel void render_forward_training_depth(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device float* out_chw                    [[buffer(4)]],
    device uint32_t* n_contrib               [[buffer(5)]],
    device float* final_T                    [[buffer(6)]],
    device uint32_t* tile_max_contrib        [[buffer(7)]],
    device float* out_depth                  [[buffer(8)]],
    constant RenderUniforms& u               [[buffer(9)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup float shared_depth[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];
    threadgroup uint32_t sg_max[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);
    float depth_acc = 0.0f;
    uint32_t last_contrib = 0u;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = float4(pc.r, pc.g, pc.b, pc.opacity_exp);
                shared_depth[local_rank] = pg.depth;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = shared_rgb[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) {
                        continue;
                    }
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    depth_acc += w * shared_depth[j];
                    T *= (1.0f - alpha);
                    last_contrib = base_offset + j + 1u;
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    const uint32_t smax = simd_max(inside ? last_contrib : 0u);
    if (lane == 0u) sg_max[sg_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        tile_max_contrib[tile_id] = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    }

    if (inside) {
        const float3 color = C + T * float3(u.bg_r, u.bg_g, u.bg_b);
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
        n_contrib[p] = last_contrib;
        final_T[p] = T;
        const float W_acc = 1.0f - T;
        out_depth[p] = (W_acc > 1.0e-4f) ? (depth_acc / W_acc) : 0.0f;
    }
}

// Single-pass temporal G-buffer render for MetalFX Temporal Upscaling:
// writes RGBA8 color, R32F NDC depth (0=near, 1=far), and RG16F motion vectors (prev - cur input pixels).
kernel void render_forward_temporal_gbuffer(
    device const TileRange* ranges            [[buffer(0)]],
    device const uint32_t* point_list         [[buffer(1)]],
    device const Mean2DConicOpacity* proj     [[buffer(2)]],
    device const RGBOpacity* rgb_opacity      [[buffer(3)]],
    texture2d<float, access::write> out_col   [[texture(0)]],
    texture2d<float, access::write> out_depth [[texture(1)]],
    texture2d<float, access::write> out_mot   [[texture(2)]],
    constant TemporalRenderUniforms& u        [[buffer(4)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup float shared_depth[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);
    float depth_acc = 0.0f;
    float weight_acc = 0.0f;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
                shared_depth[local_rank] = pg.depth;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = float4(shared_rgb[j]);
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float mahal = con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy;
                    float alpha;
                    if (c.w > 0.0f) {
                        const float r2 = mahal * (2.0f / IGS_LOG2E);
                        if (r2 > 9.0f) continue;
                        const float s = max(0.0f, sqrt(max(r2, 0.0f)) - c.w * 3.0f) / max(1.0f - c.w, 1.0e-4f);
                        alpha = min(IGS_MAX_ALPHA, max(0.0f, (exp(-0.5f * s * s) - 0.0111089965f) / 0.9888910035f));
                        if (alpha < (1.0f / IGS_INV_MIN_ALPHA)) continue;
                    } else {
                        const float power = c.w - mahal;
                        if (power < IGS_MIN_ALPHA_LOG2) continue;
                        alpha = min(IGS_MAX_ALPHA, exp2(power));
                    }
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    depth_acc += w * shared_depth[j];
                    weight_acc += w;
                    T *= (1.0f - alpha);
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    if (inside) {
        const float3 color = C + T * float3(u.bg_r, u.bg_g, u.bg_b);
        out_col.write(float4(clamp(color, 0.0f, 1.0f), 1.0f), uint2(pix_x, pix_y));
        float z_ndc = 1.0f;
        float2 motion = float2(0.0f);
        if (weight_acc > 1.0e-4f) {
            const float D = max(depth_acc / weight_acc, u.near_z);
            z_ndc = clamp((u.far_z / max(u.far_z - u.near_z, 1.0e-4f)) * (1.0f - u.near_z / D), 0.0f, 1.0f);
            // Reproject unjittered pixel ray at expected depth D to previous camera.
            const float pcx = ((float(pix_x) - u.cx) / u.focal_x) * D;
            const float pcy = ((float(pix_y) - u.cy) / u.focal_y) * D;
            const float pcz = D;
            const float wx = u.cur_c2w[0] * pcx + u.cur_c2w[1] * pcy + u.cur_c2w[2] * pcz + u.cur_c2w[3];
            const float wy = u.cur_c2w[4] * pcx + u.cur_c2w[5] * pcy + u.cur_c2w[6] * pcz + u.cur_c2w[7];
            const float wz = u.cur_c2w[8] * pcx + u.cur_c2w[9] * pcy + u.cur_c2w[10] * pcz + u.cur_c2w[11];
            const float qx = u.prev_w2c[0] * wx + u.prev_w2c[1] * wy + u.prev_w2c[2] * wz + u.prev_w2c[3];
            const float qy = u.prev_w2c[4] * wx + u.prev_w2c[5] * wy + u.prev_w2c[6] * wz + u.prev_w2c[7];
            const float qz = u.prev_w2c[8] * wx + u.prev_w2c[9] * wy + u.prev_w2c[10] * wz + u.prev_w2c[11];
            if (qz > 1.0e-4f) {
                const float px_prev = u.prev_focal_x * (qx / qz) + u.prev_cx;
                const float py_prev = u.prev_focal_y * (qy / qz) + u.prev_cy;
                motion = float2(px_prev - float(pix_x), py_prev - float(pix_y));
            }
        }
        out_depth.write(float4(z_ndc, 0.0f, 0.0f, 1.0f), uint2(pix_x, pix_y));
        out_mot.write(float4(motion.x, motion.y, 0.0f, 0.0f), uint2(pix_x, pix_y));
    }
}

kernel void fill_temporal_background(
    texture2d<float, access::write> out_col   [[texture(0)]],
    texture2d<float, access::write> out_depth [[texture(1)]],
    texture2d<float, access::write> out_mot   [[texture(2)]],
    constant TemporalRenderUniforms& u        [[buffer(0)]],
    uint2 gid                                 [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    out_col.write(float4(clamp(u.bg_r, 0.0f, 1.0f),
                         clamp(u.bg_g, 0.0f, 1.0f),
                         clamp(u.bg_b, 0.0f, 1.0f), 1.0f), gid);
    out_depth.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
    out_mot.write(float4(0.0f, 0.0f, 0.0f, 0.0f), gid);
}

// Training forward pass with expected view-space depth AND analytical camera-space normals.
kernel void render_forward_training_depth_normal(
    device const TileRange* ranges           [[buffer(0)]],
    device const uint32_t* point_list        [[buffer(1)]],
    device const Mean2DConicOpacity* proj    [[buffer(2)]],
    device const RGBOpacity* rgb_opacity     [[buffer(3)]],
    device const float* proj_normals         [[buffer(4)]],
    device float* out_chw                    [[buffer(5)]],
    device uint32_t* n_contrib               [[buffer(6)]],
    device float* final_T                    [[buffer(7)]],
    device uint32_t* tile_max_contrib        [[buffer(8)]],
    device float* out_depth                  [[buffer(9)]],
    device float* out_normal                 [[buffer(10)]],
    device float2* out_dist_meta             [[buffer(11)]],
    constant RenderUniforms& u               [[buffer(12)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint2 local_xy                           [[thread_position_in_threadgroup]],
    uint local_rank                          [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup float4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup float shared_depth[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_norm[IGS_BLOCK_SIZE];
    threadgroup uint32_t sg_active[4];
    threadgroup uint32_t sg_max[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));

    const TileRange range = ranges[tile_id];
    const uint32_t num_splats = (range.end > range.start) ? (range.end - range.start) : 0u;

    bool done = !inside;
    float T = 1.0f;
    float3 C = float3(0.0f);
    float depth_acc = 0.0f;
    float3 norm_acc = float3(0.0f);
    float W_dist = 0.0f;
    float m_mean = 0.0f;
    float V_dist = 0.0f;
    uint32_t last_contrib = 0u;

    if (num_splats > 0u) {
        const uint32_t rounds = (num_splats + IGS_BLOCK_SIZE - 1u) / IGS_BLOCK_SIZE;
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base_offset = r * IGS_BLOCK_SIZE;
            if (base_offset + local_rank < num_splats) {
                const uint32_t g = point_list[range.start + base_offset + local_rank];
                const Mean2DConicOpacity pg = proj[g];
                const RGBOpacity pc = rgb_opacity[g];
                shared_xy[local_rank] = float2(pg.x, pg.y);
                shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
                shared_rgb[local_rank] = float4(pc.r, pc.g, pc.b, pc.opacity_exp);
                shared_depth[local_rank] = pg.depth;
                const uint64_t nb = uint64_t(g) * 3u;
                shared_norm[local_rank] = packed_float3(proj_normals[nb], proj_normals[nb + 1u], proj_normals[nb + 2u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!done) {
                const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - base_offset);
                for (uint32_t j = 0; j < batch_count; ++j) {
                    const float2 xy = shared_xy[j];
                    const float3 con = float3(shared_conic[j]);
                    const float4 c = shared_rgb[j];
                    const float dx = pixf.x - xy.x;
                    const float dy = pixf.y - xy.y;
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) continue;
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
                    const float w = T * alpha;
                    C.x += w * c.x;
                    C.y += w * c.y;
                    C.z += w * c.z;
                    depth_acc += w * shared_depth[j];
                    norm_acc += w * float3(shared_norm[j]);
                    const float z_cur = max(shared_depth[j], 0.0f);
                    const float m_k = z_cur / (1.0f + z_cur);
                    if (W_dist == 0.0f) {
                        W_dist = w;
                        m_mean = m_k;
                    } else {
                        const float W_new = W_dist + w;
                        const float d_prev = m_k - m_mean;
                        const float r = w / W_new;
                        V_dist += W_dist * r * d_prev * d_prev;
                        m_mean += r * d_prev;
                        W_dist = W_new;
                    }
                    T *= (1.0f - alpha);
                    last_contrib = base_offset + j + 1u;
                    if (!(T > IGS_STOP_TRANSMITTANCE)) {
                        done = true;
                        break;
                    }
                }
            }

            const uint32_t act = simd_any(!done) ? 1u : 0u;
            if (lane == 0u) sg_active[sg_id] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (((sg_active[0] | sg_active[1]) | (sg_active[2] | sg_active[3])) == 0u) break;
        }
    }

    const uint32_t smax = simd_max(inside ? last_contrib : 0u);
    if (lane == 0u) sg_max[sg_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        tile_max_contrib[tile_id] = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    }

    if (inside) {
        const float3 color = C + T * float3(u.bg_r, u.bg_g, u.bg_b);
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);
        out_chw[p] = color.x;
        out_chw[plane + p] = color.y;
        out_chw[2u * plane + p] = color.z;
        n_contrib[p] = last_contrib;
        final_T[p] = T;
        const float W_acc = 1.0f - T;
        out_depth[p] = (W_acc > 1.0e-4f) ? (depth_acc / W_acc) : 0.0f;
        out_normal[p] = norm_acc.x;
        out_normal[plane + p] = norm_acc.y;
        out_normal[2u * plane + p] = norm_acc.z;
        out_dist_meta[p] = float2(m_mean, V_dist);
    }
}
