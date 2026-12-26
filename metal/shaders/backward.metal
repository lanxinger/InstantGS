#include "shader_types.h"

// Wave 16: Parallel front-to-back backward pass for sliced straggler tiles (> 512 splats).
// Starts from entering (C_front, T_front) stored by join_slices_forward and tracks remaining
// behind = dot(img_color - C_front, dL_dpix) — zero T division-back-out, zero n_contrib reads.
kernel void backward_render_slices(
    device const TileSlice* slices            [[buffer(0)]],
    device const uint32_t* slice_active       [[buffer(1)]],
    device const float4* slice_states         [[buffer(2)]],
    device const uint32_t* point_list         [[buffer(3)]],
    device const Mean2DConicOpacity* proj     [[buffer(4)]],
    device const RGBOpacity* rgb_opacity      [[buffer(5)]],
    device const float* rendered_chw          [[buffer(6)]],
    device const float* dL_dpixels            [[buffer(7)]],
    device atomic<float>* projected_grads     [[buffer(8)]],
    constant BackwardRenderUniforms& u        [[buffer(9)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint32_t slice_idx = tg_id.x;
    if (slice_active[slice_idx] == 0u) return;

    constexpr uint32_t kSubBatch = 32u;

    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t shared_gid[IGS_BLOCK_SIZE];
    threadgroup float red[kSubBatch][4][IGS_PROJ_GRAD_FIELDS];
    threadgroup uint32_t sg_touch_mask[4];
    threadgroup uint32_t sg_geom_mask[4];

    const TileSlice sl = slices[slice_idx];
    const uint32_t num_splats = (sl.end > sl.begin) ? (sl.end - sl.begin) : 0u;
    if (num_splats == 0u) return;

    const uint32_t tx = sl.tile_id % u.grid_x;
    const uint32_t ty = sl.tile_id / u.grid_x;
    const uint32_t pix_x = tx * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = ty * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t pix = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);

    const float3 dL_dpix = inside
        ? float3(dL_dpixels[pix], dL_dpixels[plane + pix], dL_dpixels[2u * plane + pix])
        : float3(0.0f);
    const bool active_pix = inside && (dL_dpix.x != 0.0f || dL_dpix.y != 0.0f || dL_dpix.z != 0.0f);
    const float4 front = active_pix
        ? slice_states[uint64_t(slice_idx) * uint64_t(IGS_BLOCK_SIZE) + uint64_t(local_rank)]
        : float4(0.0f);
    const float3 img_col = active_pix
        ? float3(rendered_chw[pix], rendered_chw[plane + pix], rendered_chw[2u * plane + pix])
        : float3(0.0f);

    float T = active_pix ? front.w : 0.0f;
    float behind = active_pix ? dot(img_col - front.xyz, dL_dpix) : 0.0f;
    const float inv_conic_scale = 2.0f / IGS_LOG2E;

    threadgroup uint32_t sg_alive[4];
    {
        const uint32_t a = simd_any(active_pix && T > IGS_STOP_TRANSMITTANCE) ? 1u : 0u;
        if (lane == 0u) sg_alive[sg_id] = a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (((sg_alive[0] | sg_alive[1]) | (sg_alive[2] | sg_alive[3])) == 0u) return;
    }

    for (uint32_t batch_start = 0u; batch_start < num_splats; batch_start += IGS_BLOCK_SIZE) {
        const uint32_t batch_count = min(IGS_BLOCK_SIZE, num_splats - batch_start);
        if (local_rank < batch_count) {
            const uint32_t gid = point_list[sl.begin + batch_start + local_rank];
            const Mean2DConicOpacity pg = proj[gid];
            const RGBOpacity pc = rgb_opacity[gid];
            shared_gid[local_rank] = gid;
            shared_xy[local_rank] = float2(pg.x, pg.y);
            shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
            shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub_base = 0u; sub_base < batch_count; sub_base += kSubBatch) {
            const uint32_t sub_count = min(kSubBatch, batch_count - sub_base);
            uint32_t my_mask = 0u;
            uint32_t my_geom = 0u;

            if (simd_any(active_pix && T > IGS_STOP_TRANSMITTANCE)) {
                for (uint32_t k = 0u; k < sub_count; ++k) {
                    const uint32_t j = sub_base + k;
                    bool hit = false;
                    bool geom_hit = false;
                    float g_mx = 0.0f, g_my = 0.0f;
                    float g_ca = 0.0f, g_cb = 0.0f, g_cc = 0.0f;
                    float g_cr = 0.0f, g_cg = 0.0f, g_cb_col = 0.0f;
                    float g_opw = 0.0f;
                    float g_amx = 0.0f, g_amy = 0.0f;

                    if (active_pix && T > IGS_STOP_TRANSMITTANCE) {
                        const float2 xy = shared_xy[j];
                        const float3 con = float3(shared_conic[j]);
                        const float4 c = float4(shared_rgb[j]);
                        const float dx = pixf.x - xy.x;
                        const float dy = pixf.y - xy.y;
                        const float power = c.w
                            - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                        if (power >= IGS_MIN_ALPHA_LOG2) {
                            hit = true;
                            const float raw_alpha = exp2(power);
                            const float alpha = min(IGS_MAX_ALPHA, raw_alpha);
                            const float dch_dc = alpha * T;

                            g_cr = dch_dc * dL_dpix.x;
                            g_cg = dch_dc * dL_dpix.y;
                            g_cb_col = dch_dc * dL_dpix.z;

                            const float c_dot_g = dot(c.xyz, dL_dpix);
                            behind -= dch_dc * c_dot_g;
                            if (raw_alpha < IGS_MAX_ALPHA) {
                                geom_hit = true;
                                const float d_G = alpha * (T * c_dot_g - fast::divide(behind, max(1.0f - alpha, 1.0e-6f)));
                                g_mx = d_G * (con.x * dx + con.y * dy);
                                g_my = d_G * (con.y * dx + con.z * dy);
                                g_amx = fabs(g_mx);
                                g_amy = fabs(g_my);
                                g_ca = d_G * dx * dx;
                                g_cb = d_G * dx * dy;
                                g_cc = d_G * dy * dy;
                                g_opw = d_G;
                            }
                            T *= (1.0f - alpha);
                        }
                    }

                    if (!simd_any(hit)) continue;

                    const float s5 = simd_sum(g_cr);
                    const float s6 = simd_sum(g_cg);
                    const float s7 = simd_sum(g_cb_col);
                    const bool any_g = simd_any(geom_hit);
                    if (lane == 0u) {
                        red[k][sg_id][5] = s5;
                        red[k][sg_id][6] = s6;
                        red[k][sg_id][7] = s7;
                        my_mask |= (1u << k);
                    }
                    if (any_g) {
                        const float s0 = simd_sum(g_mx);
                        const float s1 = simd_sum(g_my);
                        const float s2 = simd_sum(g_ca);
                        const float s3 = simd_sum(g_cb);
                        const float s4 = simd_sum(g_cc);
                        const float s8 = simd_sum(g_opw);
                        const float s9 = simd_sum(g_amx);
                        const float s10 = simd_sum(g_amy);
                        if (lane == 0u) {
                            red[k][sg_id][0] = s0;
                            red[k][sg_id][1] = s1;
                            red[k][sg_id][2] = s2;
                            red[k][sg_id][3] = s3;
                            red[k][sg_id][4] = s4;
                            red[k][sg_id][8] = s8;
                            red[k][sg_id][9] = s9;
                            red[k][sg_id][10] = s10;
                            my_geom |= (1u << k);
                        }
                    }
                }
            }

            if (lane == 0u) {
                sg_touch_mask[sg_id] = my_mask;
                sg_geom_mask[sg_id] = my_geom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t m0 = sg_touch_mask[0];
            const uint32_t m1 = sg_touch_mask[1];
            const uint32_t m2 = sg_touch_mask[2];
            const uint32_t m3 = sg_touch_mask[3];
            const uint32_t any_m = (m0 | m1) | (m2 | m3);

            if (any_m != 0u) {
                const uint32_t gm0 = sg_geom_mask[0];
                const uint32_t gm1 = sg_geom_mask[1];
                const uint32_t gm2 = sg_geom_mask[2];
                const uint32_t gm3 = sg_geom_mask[3];
                const uint32_t any_gm = (gm0 | gm1) | (gm2 | gm3);
                const uint32_t total_work = sub_count * IGS_PROJ_GRAD_FIELDS;
                for (uint32_t w = local_rank; w < total_work; w += IGS_BLOCK_SIZE) {
                    const uint32_t k = (w * 5958u) >> 16u;
                    const uint32_t f = w - k * IGS_PROJ_GRAD_FIELDS;
                    const uint32_t bit = 1u << k;
                    if ((any_m & bit) == 0u) continue;
                    const bool is_color = (f == 5u || f == 6u || f == 7u);
                    if (!is_color && (any_gm & bit) == 0u) continue;

                    const uint32_t a0 = is_color ? m0 : gm0;
                    const uint32_t a1 = is_color ? m1 : gm1;
                    const uint32_t a2 = is_color ? m2 : gm2;
                    const uint32_t a3 = is_color ? m3 : gm3;
                    float total = 0.0f;
                    if ((a0 & bit) != 0u) total += red[k][0][f];
                    if ((a1 & bit) != 0u) total += red[k][1][f];
                    if ((a2 & bit) != 0u) total += red[k][2][f];
                    if ((a3 & bit) != 0u) total += red[k][3][f];

                    if (total != 0.0f) {
                        if (f == 0u || f == 1u || f == 9u || f == 10u) {
                            total *= inv_conic_scale;
                        } else if (f == 2u || f == 4u) {
                            total *= -0.5f;
                        } else if (f == 3u) {
                            total = -total;
                        }
                        const uint32_t gid = shared_gid[sub_base + k];
                        atomic_fetch_add_explicit(
                            &projected_grads[uint64_t(gid) * uint64_t(IGS_PROJ_GRAD_FIELDS) + uint64_t(f)],
                            total,
                            memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void clear_float_buffer(
    device float* buf            [[buffer(0)]],
    constant uint32_t& count     [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]])
{
    if (gid >= count) return;
    buf[gid] = 0.0f;
}

kernel void backward_render(
    device const TileRange* ranges            [[buffer(0)]],
    device const uint32_t* point_list         [[buffer(1)]],
    device const Mean2DConicOpacity* proj     [[buffer(2)]],
    device const RGBOpacity* rgb_opacity      [[buffer(3)]],
    device const uint32_t* n_contrib          [[buffer(4)]],
    device const float* final_T               [[buffer(5)]],
    device const uint32_t* tile_max_contrib   [[buffer(6)]],
    device const float* dL_dpixels            [[buffer(7)]],
    device atomic<float>* projected_grads     [[buffer(8)]],
    constant BackwardRenderUniforms& u        [[buffer(9)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kSubBatch = 32u;

    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t shared_gid[IGS_BLOCK_SIZE];
    threadgroup float red[kSubBatch][4][IGS_PROJ_GRAD_FIELDS];  // 32 * 4 * 11 * 4B = 5,632 B
    threadgroup uint32_t sg_touch_mask[4];
    threadgroup uint32_t sg_geom_mask[4];
    threadgroup uint32_t tg_max_c_arr[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange range = ranges[tile_id];
    const uint32_t range_len = (range.end > range.start) ? (range.end - range.start) : 0u;
    uint32_t num_splats = min(range_len, tile_max_contrib[tile_id]);
    if (num_splats == 0u) return;

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t pix = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);

    const float3 dL_dpix = inside
        ? float3(dL_dpixels[pix], dL_dpixels[plane + pix], dL_dpixels[2u * plane + pix])
        : float3(0.0f);
    const bool active_pix = inside && (dL_dpix.x != 0.0f || dL_dpix.y != 0.0f || dL_dpix.z != 0.0f);
    const uint32_t last_c = active_pix ? n_contrib[pix] : 0u;
    const uint32_t sg_max_c = simd_max(last_c);
    if (lane == 0u) tg_max_c_arr[sg_id] = sg_max_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t tile_active_max = max(max(tg_max_c_arr[0], tg_max_c_arr[1]),
                                         max(tg_max_c_arr[2], tg_max_c_arr[3]));
    if (tile_active_max == 0u) return;
    num_splats = min(num_splats, tile_active_max);

    float T = active_pix ? final_T[pix] : 0.0f;
    float accum_rec = dot(float3(u.bg_r, u.bg_g, u.bg_b), dL_dpix);

    const float inv_conic_scale = 2.0f / IGS_LOG2E;  // 2 * ln(2)

    for (int batch_end = int(num_splats); batch_end > 0; batch_end -= int(IGS_BLOCK_SIZE)) {
        const int batch_start = max(0, batch_end - int(IGS_BLOCK_SIZE));
        const uint32_t batch_count = uint32_t(batch_end - batch_start);

        if (local_rank < batch_count) {
            const uint32_t s_idx = range.start + uint32_t(batch_end - 1 - int(local_rank));
            const uint32_t gid = point_list[s_idx];
            const Mean2DConicOpacity pg = proj[gid];
            const RGBOpacity pc = rgb_opacity[gid];
            shared_gid[local_rank] = gid;
            shared_xy[local_rank] = float2(pg.x, pg.y);
            shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
            shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub_base = 0; sub_base < batch_count; sub_base += kSubBatch) {
            const uint32_t sub_count = min(kSubBatch, batch_count - sub_base);
            const uint32_t sub_lo_rank = uint32_t(batch_end - int(sub_base + sub_count));
            uint32_t my_mask = 0u;
            uint32_t my_geom = 0u;

            if (sub_lo_rank < sg_max_c) {
                const uint32_t sub_hi_rank = uint32_t(batch_end - 1) - sub_base;
                const uint32_t k_start = (sub_hi_rank >= sg_max_c) ? (sub_hi_rank - sg_max_c + 1u) : 0u;
                uint32_t splat_rank = sub_hi_rank - k_start;
                for (uint32_t k = k_start; k < sub_count; ++k, --splat_rank) {
                    const uint32_t j = sub_base + k;

                    bool hit = false;
                    bool geom_hit = false;
                    float g_mx = 0.0f, g_my = 0.0f;
                    float g_ca = 0.0f, g_cb = 0.0f, g_cc = 0.0f;
                    float g_cr = 0.0f, g_cg = 0.0f, g_cb_col = 0.0f;
                    float g_opw = 0.0f;
                    float g_amx = 0.0f, g_amy = 0.0f;

                    if (active_pix && splat_rank < last_c) {
                        const float2 xy = shared_xy[j];
                        const float3 con = float3(shared_conic[j]);
                        const float4 c = float4(shared_rgb[j]);
                        const float dx = pixf.x - xy.x;
                        const float dy = pixf.y - xy.y;
                        const float power = c.w
                            - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                        if (power >= IGS_MIN_ALPHA_LOG2) {
                            hit = true;
                            const float raw_alpha = exp2(power);
                            const float alpha = min(IGS_MAX_ALPHA, raw_alpha);
                            const float T_before = min(1.0f, fast::divide(T, max(1.0f - alpha, 1.0e-6f)));
                            const float dch_dc = alpha * T_before;

                            g_cr = dch_dc * dL_dpix.x;
                            g_cg = dch_dc * dL_dpix.y;
                            g_cb_col = dch_dc * dL_dpix.z;

                            const float delta = dot(c.xyz, dL_dpix) - accum_rec;
                            accum_rec += alpha * delta;
                            T = T_before;

                            if (raw_alpha < IGS_MAX_ALPHA) {
                                geom_hit = true;
                                const float d_G = dch_dc * delta;
                                g_mx = d_G * (con.x * dx + con.y * dy);
                                g_my = d_G * (con.y * dx + con.z * dy);
                                g_amx = fabs(g_mx);
                                g_amy = fabs(g_my);
                                g_ca = d_G * dx * dx;
                                g_cb = d_G * dx * dy;
                                g_cc = d_G * dy * dy;
                                g_opw = d_G;
                            }
                        }
                    }

                    if (!simd_any(hit)) continue;

                    const float s5 = simd_sum(g_cr);
                    const float s6 = simd_sum(g_cg);
                    const float s7 = simd_sum(g_cb_col);
                    const bool any_g = simd_any(geom_hit);
                    if (lane == 0u) {
                        red[k][sg_id][5] = s5;
                        red[k][sg_id][6] = s6;
                        red[k][sg_id][7] = s7;
                        my_mask |= (1u << k);
                    }
                    if (any_g) {
                        const float s0 = simd_sum(g_mx);
                        const float s1 = simd_sum(g_my);
                        const float s2 = simd_sum(g_ca);
                        const float s3 = simd_sum(g_cb);
                        const float s4 = simd_sum(g_cc);
                        const float s8 = simd_sum(g_opw);
                        const float s9 = simd_sum(g_amx);
                        const float s10 = simd_sum(g_amy);
                        if (lane == 0u) {
                            red[k][sg_id][0] = s0;
                            red[k][sg_id][1] = s1;
                            red[k][sg_id][2] = s2;
                            red[k][sg_id][3] = s3;
                            red[k][sg_id][4] = s4;
                            red[k][sg_id][8] = s8;
                            red[k][sg_id][9] = s9;
                            red[k][sg_id][10] = s10;
                            my_geom |= (1u << k);
                        }
                    }
                }
            }

            if (lane == 0u) {
                sg_touch_mask[sg_id] = my_mask;
                sg_geom_mask[sg_id] = my_geom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t m0 = sg_touch_mask[0];
            const uint32_t m1 = sg_touch_mask[1];
            const uint32_t m2 = sg_touch_mask[2];
            const uint32_t m3 = sg_touch_mask[3];
            const uint32_t any_m = (m0 | m1) | (m2 | m3);

            if (any_m != 0u) {
                const uint32_t gm0 = sg_geom_mask[0];
                const uint32_t gm1 = sg_geom_mask[1];
                const uint32_t gm2 = sg_geom_mask[2];
                const uint32_t gm3 = sg_geom_mask[3];
                const uint32_t any_gm = (gm0 | gm1) | (gm2 | gm3);
                const uint32_t total_work = sub_count * IGS_PROJ_GRAD_FIELDS;
                for (uint32_t w = local_rank; w < total_work; w += IGS_BLOCK_SIZE) {
                    // Exact integer division by 11 for w <= 352 (32 * 11).
                    const uint32_t k = (w * 5958u) >> 16u;
                    const uint32_t f = w - k * IGS_PROJ_GRAD_FIELDS;
                    const uint32_t bit = 1u << k;
                    if ((any_m & bit) == 0u) continue;
                    const bool is_color = (f == 5u || f == 6u || f == 7u);
                    if (!is_color && (any_gm & bit) == 0u) continue;

                    const uint32_t a0 = is_color ? m0 : gm0;
                    const uint32_t a1 = is_color ? m1 : gm1;
                    const uint32_t a2 = is_color ? m2 : gm2;
                    const uint32_t a3 = is_color ? m3 : gm3;
                    float total = 0.0f;
                    if ((a0 & bit) != 0u) total += red[k][0][f];
                    if ((a1 & bit) != 0u) total += red[k][1][f];
                    if ((a2 & bit) != 0u) total += red[k][2][f];
                    if ((a3 & bit) != 0u) total += red[k][3][f];

                    if (total != 0.0f) {
                        if (f == 0u || f == 1u || f == 9u || f == 10u) {
                            total *= inv_conic_scale;
                        } else if (f == 2u || f == 4u) {
                            total *= -0.5f;
                        } else if (f == 3u) {
                            total = -total;
                        }
                        const uint32_t gid = shared_gid[sub_base + k];
                        atomic_fetch_add_explicit(
                            &projected_grads[uint64_t(gid) * uint64_t(IGS_PROJ_GRAD_FIELDS) + uint64_t(f)],
                            total,
                            memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Backward rasterization with expected depth gradient backpropagation into projected_grads & grad_depth_proj.
kernel void backward_render_depth(
    device const TileRange* ranges            [[buffer(0)]],
    device const uint32_t* point_list         [[buffer(1)]],
    device const Mean2DConicOpacity* proj     [[buffer(2)]],
    device const RGBOpacity* rgb_opacity      [[buffer(3)]],
    device const uint32_t* n_contrib          [[buffer(4)]],
    device const float* final_T               [[buffer(5)]],
    device const uint32_t* tile_max_contrib   [[buffer(6)]],
    device const float* dL_dpixels            [[buffer(7)]],
    device atomic<float>* projected_grads     [[buffer(8)]],
    device const float* dL_ddepth             [[buffer(9)]],
    device const float* rendered_depth        [[buffer(10)]],
    device atomic<float>* grad_depth_proj     [[buffer(11)]],
    constant BackwardRenderUniforms& u        [[buffer(12)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kSubBatch = 32u;

    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup float shared_depth[IGS_BLOCK_SIZE];
    threadgroup uint32_t shared_gid[IGS_BLOCK_SIZE];
    threadgroup float red[kSubBatch][4][IGS_PROJ_GRAD_FIELDS];
    threadgroup float red_d[kSubBatch][4];
    threadgroup uint32_t sg_touch_mask[4];
    threadgroup uint32_t sg_geom_mask[4];
    threadgroup uint32_t tg_max_c_arr[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange range = ranges[tile_id];
    const uint32_t range_len = (range.end > range.start) ? (range.end - range.start) : 0u;
    uint32_t num_splats = min(range_len, tile_max_contrib[tile_id]);
    if (num_splats == 0u) return;

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t pix = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);

    const float3 dL_dpix = inside
        ? float3(dL_dpixels[pix], dL_dpixels[plane + pix], dL_dpixels[2u * plane + pix])
        : float3(0.0f);
    const float W_acc = inside ? (1.0f - final_T[pix]) : 0.0f;
    const float dL_dD = inside ? dL_ddepth[pix] : 0.0f;
    const float g_D = (W_acc > 1.0e-4f) ? (dL_dD / W_acc) : 0.0f;
    const float D_pix = inside ? rendered_depth[pix] : 0.0f;

    const bool active_pix = inside && (dL_dpix.x != 0.0f || dL_dpix.y != 0.0f || dL_dpix.z != 0.0f || g_D != 0.0f);
    const uint32_t last_c = active_pix ? n_contrib[pix] : 0u;
    const uint32_t sg_max_c = simd_max(last_c);
    if (lane == 0u) tg_max_c_arr[sg_id] = sg_max_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t tile_active_max = max(max(tg_max_c_arr[0], tg_max_c_arr[1]),
                                         max(tg_max_c_arr[2], tg_max_c_arr[3]));
    if (tile_active_max == 0u) return;
    num_splats = min(num_splats, tile_active_max);

    float T = active_pix ? final_T[pix] : 0.0f;
    float accum_rec = dot(float3(u.bg_r, u.bg_g, u.bg_b), dL_dpix);

    const float inv_conic_scale = 2.0f / IGS_LOG2E;

    for (int batch_end = int(num_splats); batch_end > 0; batch_end -= int(IGS_BLOCK_SIZE)) {
        const int batch_start = max(0, batch_end - int(IGS_BLOCK_SIZE));
        const uint32_t batch_count = uint32_t(batch_end - batch_start);

        if (local_rank < batch_count) {
            const uint32_t s_idx = range.start + uint32_t(batch_end - 1 - int(local_rank));
            const uint32_t gid = point_list[s_idx];
            const Mean2DConicOpacity pg = proj[gid];
            const RGBOpacity pc = rgb_opacity[gid];
            shared_gid[local_rank] = gid;
            shared_xy[local_rank] = float2(pg.x, pg.y);
            shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
            shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
            shared_depth[local_rank] = pg.depth;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub_base = 0; sub_base < batch_count; sub_base += kSubBatch) {
            const uint32_t sub_count = min(kSubBatch, batch_count - sub_base);
            const uint32_t sub_lo_rank = uint32_t(batch_end - int(sub_base + sub_count));
            uint32_t my_mask = 0u;
            uint32_t my_geom = 0u;

            if (sub_lo_rank < sg_max_c) {
                const uint32_t sub_hi_rank = uint32_t(batch_end - 1) - sub_base;
                const uint32_t k_start = (sub_hi_rank >= sg_max_c) ? (sub_hi_rank - sg_max_c + 1u) : 0u;
                uint32_t splat_rank = sub_hi_rank - k_start;
                for (uint32_t k = k_start; k < sub_count; ++k, --splat_rank) {
                    const uint32_t j = sub_base + k;

                    bool hit = false;
                    bool geom_hit = false;
                    float g_mx = 0.0f, g_my = 0.0f;
                    float g_ca = 0.0f, g_cb = 0.0f, g_cc = 0.0f;
                    float g_cr = 0.0f, g_cg = 0.0f, g_cb_col = 0.0f;
                    float g_opw = 0.0f;
                    float g_amx = 0.0f, g_amy = 0.0f;
                    float g_depth = 0.0f;

                    if (active_pix && splat_rank < last_c) {
                        const float2 xy = shared_xy[j];
                        const float3 con = float3(shared_conic[j]);
                        const float4 c = float4(shared_rgb[j]);
                        const float dx = pixf.x - xy.x;
                        const float dy = pixf.y - xy.y;
                        const float power = c.w
                            - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                        if (power >= IGS_MIN_ALPHA_LOG2) {
                            hit = true;
                            const float raw_alpha = exp2(power);
                            const float alpha = min(IGS_MAX_ALPHA, raw_alpha);
                            const float T_before = min(1.0f, fast::divide(T, max(1.0f - alpha, 1.0e-6f)));
                            const float dch_dc = alpha * T_before;

                            g_cr = dch_dc * dL_dpix.x;
                            g_cg = dch_dc * dL_dpix.y;
                            g_cb_col = dch_dc * dL_dpix.z;
                            g_depth = dch_dc * g_D;

                            const float z_k = shared_depth[j];
                            const float delta = dot(c.xyz, dL_dpix) + (z_k - D_pix) * g_D - accum_rec;
                            accum_rec += alpha * delta;
                            T = T_before;

                            if (raw_alpha < IGS_MAX_ALPHA) {
                                geom_hit = true;
                                const float d_G = dch_dc * delta;
                                g_mx = d_G * (con.x * dx + con.y * dy);
                                g_my = d_G * (con.y * dx + con.z * dy);
                                g_amx = fabs(g_mx);
                                g_amy = fabs(g_my);
                                g_ca = d_G * dx * dx;
                                g_cb = d_G * dx * dy;
                                g_cc = d_G * dy * dy;
                                g_opw = d_G;
                            }
                        }
                    }

                    if (!simd_any(hit)) continue;

                    const float s5 = simd_sum(g_cr);
                    const float s6 = simd_sum(g_cg);
                    const float s7 = simd_sum(g_cb_col);
                    const float sd = simd_sum(g_depth);
                    const bool any_g = simd_any(geom_hit);
                    if (lane == 0u) {
                        red[k][sg_id][5] = s5;
                        red[k][sg_id][6] = s6;
                        red[k][sg_id][7] = s7;
                        red_d[k][sg_id] = sd;
                        my_mask |= (1u << k);
                    }
                    if (any_g) {
                        const float s0 = simd_sum(g_mx);
                        const float s1 = simd_sum(g_my);
                        const float s2 = simd_sum(g_ca);
                        const float s3 = simd_sum(g_cb);
                        const float s4 = simd_sum(g_cc);
                        const float s8 = simd_sum(g_opw);
                        const float s9 = simd_sum(g_amx);
                        const float s10 = simd_sum(g_amy);
                        if (lane == 0u) {
                            red[k][sg_id][0] = s0;
                            red[k][sg_id][1] = s1;
                            red[k][sg_id][2] = s2;
                            red[k][sg_id][3] = s3;
                            red[k][sg_id][4] = s4;
                            red[k][sg_id][8] = s8;
                            red[k][sg_id][9] = s9;
                            red[k][sg_id][10] = s10;
                            my_geom |= (1u << k);
                        }
                    }
                }
            }

            if (lane == 0u) {
                sg_touch_mask[sg_id] = my_mask;
                sg_geom_mask[sg_id] = my_geom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t m0 = sg_touch_mask[0];
            const uint32_t m1 = sg_touch_mask[1];
            const uint32_t m2 = sg_touch_mask[2];
            const uint32_t m3 = sg_touch_mask[3];
            const uint32_t any_m = (m0 | m1) | (m2 | m3);

            if (any_m != 0u) {
                const uint32_t gm0 = sg_geom_mask[0];
                const uint32_t gm1 = sg_geom_mask[1];
                const uint32_t gm2 = sg_geom_mask[2];
                const uint32_t gm3 = sg_geom_mask[3];
                const uint32_t any_gm = (gm0 | gm1) | (gm2 | gm3);
                const uint32_t total_work = sub_count * IGS_PROJ_GRAD_FIELDS;
                for (uint32_t w = local_rank; w < total_work; w += IGS_BLOCK_SIZE) {
                    const uint32_t k = (w * 5958u) >> 16u;
                    const uint32_t f = w - k * IGS_PROJ_GRAD_FIELDS;
                    const uint32_t bit = 1u << k;
                    if ((any_m & bit) == 0u) continue;
                    const bool is_color = (f == 5u || f == 6u || f == 7u);
                    if (!is_color && (any_gm & bit) == 0u) continue;

                    const uint32_t a0 = is_color ? m0 : gm0;
                    const uint32_t a1 = is_color ? m1 : gm1;
                    const uint32_t a2 = is_color ? m2 : gm2;
                    const uint32_t a3 = is_color ? m3 : gm3;
                    float total = 0.0f;
                    if ((a0 & bit) != 0u) total += red[k][0][f];
                    if ((a1 & bit) != 0u) total += red[k][1][f];
                    if ((a2 & bit) != 0u) total += red[k][2][f];
                    if ((a3 & bit) != 0u) total += red[k][3][f];

                    if (total != 0.0f) {
                        if (f == 0u || f == 1u || f == 9u || f == 10u) {
                            total *= inv_conic_scale;
                        } else if (f == 2u || f == 4u) {
                            total *= -0.5f;
                        } else if (f == 3u) {
                            total = -total;
                        }
                        const uint32_t gid = shared_gid[sub_base + k];
                        atomic_fetch_add_explicit(
                            &projected_grads[uint64_t(gid) * uint64_t(IGS_PROJ_GRAD_FIELDS) + uint64_t(f)],
                            total,
                            memory_order_relaxed);
                    }
                }
                if (local_rank < sub_count) {
                    const uint32_t bit = 1u << local_rank;
                    if ((any_m & bit) != 0u) {
                        float td = 0.0f;
                        if ((m0 & bit) != 0u) td += red_d[local_rank][0];
                        if ((m1 & bit) != 0u) td += red_d[local_rank][1];
                        if ((m2 & bit) != 0u) td += red_d[local_rank][2];
                        if ((m3 & bit) != 0u) td += red_d[local_rank][3];
                        if (td != 0.0f) {
                            const uint32_t gid = shared_gid[sub_base + local_rank];
                            atomic_fetch_add_explicit(&grad_depth_proj[gid], td, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Backward rasterization with expected depth AND analytical camera-space normal backpropagation.
kernel void backward_render_depth_normal(
    device const TileRange* ranges            [[buffer(0)]],
    device const uint32_t* point_list         [[buffer(1)]],
    device const Mean2DConicOpacity* proj     [[buffer(2)]],
    device const RGBOpacity* rgb_opacity      [[buffer(3)]],
    device const float* proj_normals          [[buffer(4)]],
    device const uint32_t* n_contrib          [[buffer(5)]],
    device const float* final_T               [[buffer(6)]],
    device const uint32_t* tile_max_contrib   [[buffer(7)]],
    device const float* dL_dpixels            [[buffer(8)]],
    device atomic<float>* projected_grads     [[buffer(9)]],
    device const float* dL_ddepth             [[buffer(10)]],
    device const float* rendered_depth        [[buffer(11)]],
    device atomic<float>* grad_depth_proj     [[buffer(12)]],
    device const float* dL_dnormal            [[buffer(13)]],
    device atomic<float>* grad_normal_proj    [[buffer(14)]],
    device const float2* dist_meta            [[buffer(15)]],
    device const uint8_t* mask_u8             [[buffer(16)]],
    constant BackwardRenderUniforms& u        [[buffer(17)]],
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint2 local_xy                            [[thread_position_in_threadgroup]],
    uint local_rank                           [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kSubBatch = 32u;

    threadgroup float2 shared_xy[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_conic[IGS_BLOCK_SIZE];
    threadgroup half4 shared_rgb[IGS_BLOCK_SIZE];
    threadgroup float shared_depth[IGS_BLOCK_SIZE];
    threadgroup packed_float3 shared_norm[IGS_BLOCK_SIZE];
    threadgroup uint32_t shared_gid[IGS_BLOCK_SIZE];
    threadgroup float red[kSubBatch][4][IGS_PROJ_GRAD_FIELDS];
    threadgroup float red_d[kSubBatch][4];
    threadgroup float red_n[kSubBatch][4][3];
    threadgroup uint32_t sg_touch_mask[4];
    threadgroup uint32_t sg_geom_mask[4];
    threadgroup uint32_t tg_max_c_arr[4];

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange range = ranges[tile_id];
    const uint32_t range_len = (range.end > range.start) ? (range.end - range.start) : 0u;
    uint32_t num_splats = min(range_len, tile_max_contrib[tile_id]);
    if (num_splats == 0u) return;

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t pix = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);

    const float3 dL_dpix = inside
        ? float3(dL_dpixels[pix], dL_dpixels[plane + pix], dL_dpixels[2u * plane + pix])
        : float3(0.0f);
    const float W_acc = inside ? (1.0f - final_T[pix]) : 0.0f;
    const float dL_dD = inside ? dL_ddepth[pix] : 0.0f;
    const float g_D = (W_acc > 1.0e-4f) ? (dL_dD / W_acc) : 0.0f;
    const float D_pix = inside ? rendered_depth[pix] : 0.0f;
    const float3 dL_dN = inside
        ? float3(dL_dnormal[pix], dL_dnormal[plane + pix], dL_dnormal[2u * plane + pix])
        : float3(0.0f);

    const bool unmasked = inside && ((u.has_mask == 0u) || (mask_u8[pix] > 127u));
    const float w_dist = (unmasked && u.distort_weight > 0.0f) ? u.distort_weight : 0.0f;
    const float2 dmeta = (w_dist > 0.0f) ? dist_meta[pix] : float2(0.0f);
    const float m_mean = dmeta.x;
    const float V_dist = dmeta.y;

    const bool active_pix = inside && (dL_dpix.x != 0.0f || dL_dpix.y != 0.0f || dL_dpix.z != 0.0f ||
                                       g_D != 0.0f ||
                                       dL_dN.x != 0.0f || dL_dN.y != 0.0f || dL_dN.z != 0.0f ||
                                       w_dist > 0.0f);
    const uint32_t last_c = active_pix ? n_contrib[pix] : 0u;
    const uint32_t sg_max_c = simd_max(last_c);
    if (lane == 0u) tg_max_c_arr[sg_id] = sg_max_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t tile_active_max = max(max(tg_max_c_arr[0], tg_max_c_arr[1]),
                                         max(tg_max_c_arr[2], tg_max_c_arr[3]));
    if (tile_active_max == 0u) return;
    num_splats = min(num_splats, tile_active_max);

    float T = active_pix ? final_T[pix] : 0.0f;
    float accum_rec = dot(float3(u.bg_r, u.bg_g, u.bg_b), dL_dpix);
    const float inv_conic_scale = 2.0f / IGS_LOG2E;

    for (int batch_end = int(num_splats); batch_end > 0; batch_end -= int(IGS_BLOCK_SIZE)) {
        const int batch_start = max(0, batch_end - int(IGS_BLOCK_SIZE));
        const uint32_t batch_count = uint32_t(batch_end - batch_start);

        if (local_rank < batch_count) {
            const uint32_t s_idx = range.start + uint32_t(batch_end - 1 - int(local_rank));
            const uint32_t gid = point_list[s_idx];
            const Mean2DConicOpacity pg = proj[gid];
            const RGBOpacity pc = rgb_opacity[gid];
            shared_gid[local_rank] = gid;
            shared_xy[local_rank] = float2(pg.x, pg.y);
            shared_conic[local_rank] = packed_float3(pg.conic_a, pg.conic_b, pg.conic_c);
            shared_rgb[local_rank] = half4(pc.r, pc.g, pc.b, pc.opacity_exp);
            shared_depth[local_rank] = pg.depth;
            const uint64_t nb = uint64_t(gid) * 3u;
            shared_norm[local_rank] = packed_float3(proj_normals[nb], proj_normals[nb + 1u], proj_normals[nb + 2u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub_base = 0; sub_base < batch_count; sub_base += kSubBatch) {
            const uint32_t sub_count = min(kSubBatch, batch_count - sub_base);
            const uint32_t sub_lo_rank = uint32_t(batch_end - int(sub_base + sub_count));
            uint32_t my_mask = 0u;
            uint32_t my_geom = 0u;

            if (sub_lo_rank < sg_max_c) {
                const uint32_t sub_hi_rank = uint32_t(batch_end - 1) - sub_base;
                const uint32_t k_start = (sub_hi_rank >= sg_max_c) ? (sub_hi_rank - sg_max_c + 1u) : 0u;
                uint32_t splat_rank = sub_hi_rank - k_start;
                for (uint32_t k = k_start; k < sub_count; ++k, --splat_rank) {
                    const uint32_t j = sub_base + k;

                    bool hit = false;
                    bool geom_hit = false;
                    float g_mx = 0.0f, g_my = 0.0f;
                    float g_ca = 0.0f, g_cb = 0.0f, g_cc = 0.0f;
                    float g_cr = 0.0f, g_cg = 0.0f, g_cb_col = 0.0f;
                    float g_opw = 0.0f;
                    float g_amx = 0.0f, g_amy = 0.0f;
                    float g_depth = 0.0f;
                    float3 g_norm = float3(0.0f);

                    if (active_pix && splat_rank < last_c) {
                        const float2 xy = shared_xy[j];
                        const float3 con = float3(shared_conic[j]);
                        const float4 c = float4(shared_rgb[j]);
                        const float dx = pixf.x - xy.x;
                        const float dy = pixf.y - xy.y;
                        const float power = c.w
                            - (con.x * dx * dx + con.z * dy * dy + 2.0f * con.y * dx * dy);
                        if (power >= IGS_MIN_ALPHA_LOG2) {
                            hit = true;
                            const float raw_alpha = exp2(power);
                            const float alpha = min(IGS_MAX_ALPHA, raw_alpha);
                            const float T_before = min(1.0f, fast::divide(T, max(1.0f - alpha, 1.0e-6f)));
                            const float dch_dc = alpha * T_before;

                            g_cr = dch_dc * dL_dpix.x;
                            g_cg = dch_dc * dL_dpix.y;
                            g_cb_col = dch_dc * dL_dpix.z;
                            g_depth = dch_dc * g_D;
                            g_norm = dch_dc * dL_dN;

                            const float z_k = shared_depth[j];
                            const float3 n_k = float3(shared_norm[j]);
                            float g_w_dist = 0.0f;
                            if (w_dist > 0.0f) {
                                const float z_pos = max(z_k, 0.0f);
                                const float m_k = z_pos / (1.0f + z_pos);
                                const float dm = m_k - m_mean;
                                g_w_dist = w_dist * 2.0f * (W_acc * dm * dm + V_dist);
                                if (z_k > 0.0f) {
                                    const float inv1pz = 1.0f / (1.0f + z_pos);
                                    g_depth += w_dist * 4.0f * dch_dc * W_acc * dm * inv1pz * inv1pz;
                                }
                            }
                            const float delta = dot(c.xyz, dL_dpix) + (z_k - D_pix) * g_D + dot(n_k, dL_dN) + g_w_dist - accum_rec;
                            accum_rec += alpha * delta;
                            T = T_before;

                            if (raw_alpha < IGS_MAX_ALPHA) {
                                geom_hit = true;
                                const float d_G = dch_dc * delta;
                                g_mx = d_G * (con.x * dx + con.y * dy);
                                g_my = d_G * (con.y * dx + con.z * dy);
                                g_amx = fabs(g_mx);
                                g_amy = fabs(g_my);
                                g_ca = d_G * dx * dx;
                                g_cb = d_G * dx * dy;
                                g_cc = d_G * dy * dy;
                                g_opw = d_G;
                            }
                        }
                    }

                    if (!simd_any(hit)) continue;

                    const float s5 = simd_sum(g_cr);
                    const float s6 = simd_sum(g_cg);
                    const float s7 = simd_sum(g_cb_col);
                    const float sd = simd_sum(g_depth);
                    const float sn0 = simd_sum(g_norm.x);
                    const float sn1 = simd_sum(g_norm.y);
                    const float sn2 = simd_sum(g_norm.z);
                    const bool any_g = simd_any(geom_hit);
                    if (lane == 0u) {
                        red[k][sg_id][5] = s5;
                        red[k][sg_id][6] = s6;
                        red[k][sg_id][7] = s7;
                        red_d[k][sg_id] = sd;
                        red_n[k][sg_id][0] = sn0;
                        red_n[k][sg_id][1] = sn1;
                        red_n[k][sg_id][2] = sn2;
                        my_mask |= (1u << k);
                    }
                    if (any_g) {
                        const float s0 = simd_sum(g_mx);
                        const float s1 = simd_sum(g_my);
                        const float s2 = simd_sum(g_ca);
                        const float s3 = simd_sum(g_cb);
                        const float s4 = simd_sum(g_cc);
                        const float s8 = simd_sum(g_opw);
                        const float s9 = simd_sum(g_amx);
                        const float s10 = simd_sum(g_amy);
                        if (lane == 0u) {
                            red[k][sg_id][0] = s0;
                            red[k][sg_id][1] = s1;
                            red[k][sg_id][2] = s2;
                            red[k][sg_id][3] = s3;
                            red[k][sg_id][4] = s4;
                            red[k][sg_id][8] = s8;
                            red[k][sg_id][9] = s9;
                            red[k][sg_id][10] = s10;
                            my_geom |= (1u << k);
                        }
                    }
                }
            }

            if (lane == 0u) {
                sg_touch_mask[sg_id] = my_mask;
                sg_geom_mask[sg_id] = my_geom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t m0 = sg_touch_mask[0];
            const uint32_t m1 = sg_touch_mask[1];
            const uint32_t m2 = sg_touch_mask[2];
            const uint32_t m3 = sg_touch_mask[3];
            const uint32_t any_m = (m0 | m1) | (m2 | m3);

            if (any_m != 0u) {
                const uint32_t gm0 = sg_geom_mask[0];
                const uint32_t gm1 = sg_geom_mask[1];
                const uint32_t gm2 = sg_geom_mask[2];
                const uint32_t gm3 = sg_geom_mask[3];
                const uint32_t any_gm = (gm0 | gm1) | (gm2 | gm3);
                const uint32_t total_work = sub_count * IGS_PROJ_GRAD_FIELDS;
                for (uint32_t w = local_rank; w < total_work; w += IGS_BLOCK_SIZE) {
                    const uint32_t k = (w * 5958u) >> 16u;
                    const uint32_t f = w - k * IGS_PROJ_GRAD_FIELDS;
                    const uint32_t bit = 1u << k;
                    if ((any_m & bit) == 0u) continue;
                    const bool is_color = (f == 5u || f == 6u || f == 7u);
                    if (!is_color && (any_gm & bit) == 0u) continue;

                    const uint32_t a0 = is_color ? m0 : gm0;
                    const uint32_t a1 = is_color ? m1 : gm1;
                    const uint32_t a2 = is_color ? m2 : gm2;
                    const uint32_t a3 = is_color ? m3 : gm3;
                    float total = 0.0f;
                    if ((a0 & bit) != 0u) total += red[k][0][f];
                    if ((a1 & bit) != 0u) total += red[k][1][f];
                    if ((a2 & bit) != 0u) total += red[k][2][f];
                    if ((a3 & bit) != 0u) total += red[k][3][f];

                    if (total != 0.0f) {
                        if (f == 0u || f == 1u || f == 9u || f == 10u) total *= inv_conic_scale;
                        else if (f == 2u || f == 4u) total *= -0.5f;
                        else if (f == 3u) total = -total;
                        const uint32_t gid = shared_gid[sub_base + k];
                        atomic_fetch_add_explicit(
                            &projected_grads[uint64_t(gid) * uint64_t(IGS_PROJ_GRAD_FIELDS) + uint64_t(f)],
                            total, memory_order_relaxed);
                    }
                }
                if (local_rank < sub_count) {
                    const uint32_t bit = 1u << local_rank;
                    if ((any_m & bit) != 0u) {
                        const uint32_t gid = shared_gid[sub_base + local_rank];
                        float td = 0.0f, tn0 = 0.0f, tn1 = 0.0f, tn2 = 0.0f;
                        if ((m0 & bit) != 0u) { td += red_d[local_rank][0]; tn0 += red_n[local_rank][0][0]; tn1 += red_n[local_rank][0][1]; tn2 += red_n[local_rank][0][2]; }
                        if ((m1 & bit) != 0u) { td += red_d[local_rank][1]; tn0 += red_n[local_rank][1][0]; tn1 += red_n[local_rank][1][1]; tn2 += red_n[local_rank][1][2]; }
                        if ((m2 & bit) != 0u) { td += red_d[local_rank][2]; tn0 += red_n[local_rank][2][0]; tn1 += red_n[local_rank][2][1]; tn2 += red_n[local_rank][2][2]; }
                        if ((m3 & bit) != 0u) { td += red_d[local_rank][3]; tn0 += red_n[local_rank][3][0]; tn1 += red_n[local_rank][3][1]; tn2 += red_n[local_rank][3][2]; }
                        if (td != 0.0f) atomic_fetch_add_explicit(&grad_depth_proj[gid], td, memory_order_relaxed);
                        const uint64_t nb = uint64_t(gid) * 3u;
                        if (tn0 != 0.0f) atomic_fetch_add_explicit(&grad_normal_proj[nb + 0u], tn0, memory_order_relaxed);
                        if (tn1 != 0.0f) atomic_fetch_add_explicit(&grad_normal_proj[nb + 1u], tn1, memory_order_relaxed);
                        if (tn2 != 0.0f) atomic_fetch_add_explicit(&grad_normal_proj[nb + 2u], tn2, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
