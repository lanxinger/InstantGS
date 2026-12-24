#include "shader_types.h"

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
    threadgroup Mean2DConicOpacity shared_geom[IGS_BLOCK_SIZE];
    threadgroup RGBOpacity shared_rgb[IGS_BLOCK_SIZE];
    threadgroup uint32_t shared_gid[IGS_BLOCK_SIZE];
    threadgroup float red[IGS_PROJ_GRAD_FIELDS][4];  // 11 * 4 * 4B = 176 bytes

    const uint32_t tile_id = tg_id.y * u.grid_x + tg_id.x;
    const TileRange range = ranges[tile_id];
    const uint32_t range_len = (range.end > range.start) ? (range.end - range.start) : 0u;
    const uint32_t num_splats = min(range_len, tile_max_contrib[tile_id]);
    if (num_splats == 0u) return;

    const uint32_t pix_x = tg_id.x * IGS_BLOCK_X + local_xy.x;
    const uint32_t pix_y = tg_id.y * IGS_BLOCK_Y + local_xy.y;
    const bool inside = (pix_x < u.width && pix_y < u.height);
    const float2 pixf = float2(float(pix_x), float(pix_y));
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t pix = uint64_t(pix_y) * uint64_t(u.width) + uint64_t(pix_x);

    const uint32_t last_c = inside ? n_contrib[pix] : 0u;
    float T = inside ? final_T[pix] : 0.0f;
    const float3 dL_dpix = inside
        ? float3(dL_dpixels[pix], dL_dpixels[plane + pix], dL_dpixels[2u * plane + pix])
        : float3(0.0f);
    float accum_rec = dot(float3(u.bg_r, u.bg_g, u.bg_b), dL_dpix);

    const float inv_conic_scale = 2.0f / IGS_LOG2E;  // 2 * ln(2)
    const uint64_t P = uint64_t(u.num_gaussians);

    for (int batch_end = int(num_splats); batch_end > 0; batch_end -= int(IGS_BLOCK_SIZE)) {
        const int batch_start = max(0, batch_end - int(IGS_BLOCK_SIZE));
        const uint32_t batch_count = uint32_t(batch_end - batch_start);

        if (local_rank < batch_count) {
            const uint32_t s_idx = range.start + uint32_t(batch_end - 1 - int(local_rank));
            const uint32_t gid = point_list[s_idx];
            shared_gid[local_rank] = gid;
            shared_geom[local_rank] = proj[gid];
            shared_rgb[local_rank] = rgb_opacity[gid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t j = 0; j < batch_count; ++j) {
            const uint32_t splat_rank = uint32_t(batch_end - 1 - int(j));
            float g_mx = 0.0f, g_my = 0.0f;
            float g_ca = 0.0f, g_cb = 0.0f, g_cc = 0.0f;
            float g_cr = 0.0f, g_cg = 0.0f, g_cb_col = 0.0f;
            float g_opw = 0.0f;
            float g_amx = 0.0f, g_amy = 0.0f;

            if (inside && splat_rank < last_c) {
                const Mean2DConicOpacity g = shared_geom[j];
                const RGBOpacity c = shared_rgb[j];
                const float dx = pixf.x - g.x;
                const float dy = pixf.y - g.y;
                const float power = c.opacity_exp
                    - (g.conic_a * dx * dx + g.conic_c * dy * dy + 2.0f * g.conic_b * dx * dy);
                if (power >= IGS_MIN_ALPHA_LOG2) {
                    const float raw_alpha = exp2(power);
                    const float alpha = min(IGS_MAX_ALPHA, raw_alpha);
                    const float T_before = min(1.0f, T / max(1.0f - alpha, 1.0e-6f));
                    const float dch_dc = alpha * T_before;

                    g_cr = dch_dc * dL_dpix.x;
                    g_cg = dch_dc * dL_dpix.y;
                    g_cb_col = dch_dc * dL_dpix.z;

                    const float delta = dot(float3(c.r, c.g, c.b), dL_dpix) - accum_rec;
                    accum_rec += alpha * delta;
                    T = T_before;

                    if (raw_alpha < IGS_MAX_ALPHA) {
                        const float d_G = dch_dc * delta;
                        const float A = g.conic_a * inv_conic_scale;
                        const float B = g.conic_b * inv_conic_scale;
                        const float C = g.conic_c * inv_conic_scale;
                        g_mx = d_G * (A * dx + B * dy);
                        g_my = d_G * (B * dx + C * dy);
                        g_amx = fabs(g_mx);
                        g_amy = fabs(g_my);
                        g_ca = -0.5f * d_G * dx * dx;
                        g_cb = -1.0f * d_G * dx * dy;
                        g_cc = -0.5f * d_G * dy * dy;
                        g_opw = d_G;
                    }
                }
            }

            // Reduce all 11 scalar gradients across the 4 SIMD groups into 1 atomic add per field.
            const float s0 = simd_sum(g_mx);
            const float s1 = simd_sum(g_my);
            const float s2 = simd_sum(g_ca);
            const float s3 = simd_sum(g_cb);
            const float s4 = simd_sum(g_cc);
            const float s5 = simd_sum(g_cr);
            const float s6 = simd_sum(g_cg);
            const float s7 = simd_sum(g_cb_col);
            const float s8 = simd_sum(g_opw);
            const float s9 = simd_sum(g_amx);
            const float s10 = simd_sum(g_amy);
            if (lane == 0u) {
                red[0][sg_id] = s0;
                red[1][sg_id] = s1;
                red[2][sg_id] = s2;
                red[3][sg_id] = s3;
                red[4][sg_id] = s4;
                red[5][sg_id] = s5;
                red[6][sg_id] = s6;
                red[7][sg_id] = s7;
                red[8][sg_id] = s8;
                red[9][sg_id] = s9;
                red[10][sg_id] = s10;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (local_rank < IGS_PROJ_GRAD_FIELDS) {
                const float total = (red[local_rank][0] + red[local_rank][1])
                                  + (red[local_rank][2] + red[local_rank][3]);
                if (total != 0.0f) {
                    const uint32_t gid = shared_gid[j];
                    atomic_fetch_add_explicit(
                        &projected_grads[uint64_t(local_rank) * P + uint64_t(gid)],
                        total,
                        memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
