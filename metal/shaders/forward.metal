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
                    const float power = c.w
                        - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                    if (power < IGS_MIN_ALPHA_LOG2) {
                        continue;
                    }
                    const float alpha = min(IGS_MAX_ALPHA, exp2(power));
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
