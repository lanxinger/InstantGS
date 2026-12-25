#include "shader_types.h"

constant constexpr float kSqrt12 = 3.4641016151377544f;
constant constexpr uint32_t kSplitKMax = 4u;

inline float d_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float d_logit(float y) {
    const float yc = clamp(y, 1.0e-6f, 1.0f - 1.0e-6f);
    return log(yc / (1.0f - yc));
}

inline float d_child_opacity_logit(float parent_logit, float scale) {
    if (scale == 1.0f) return parent_logit;
    return d_logit(d_sigmoid(parent_logit) * scale);
}

inline float d_mass_conserving_opacity_logit(float parent_logit) {
    const float a = clamp(d_sigmoid(parent_logit), 1.0e-5f, 1.0f - 1.0e-5f);
    return d_logit(1.0f - pow(1.0f - a, 0.7071067811865475f));
}

// World-space local principal axes (columns of R(q), matching preprocess.metal where Sigma = R S^2 R^T).
inline void d_quat_to_local_axes(float4 q_raw, thread float3& a0, thread float3& a1, thread float3& a2) {
    const float inv_n = rsqrt(max(dot(q_raw, q_raw), 1.0e-24f));
    const float4 q = q_raw * inv_n;
    const float r = q.x, x = q.y, y = q.z, z = q.w;
    a0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + r * z), 2.0f * (x * z - r * y));
    a1 = float3(2.0f * (x * y - r * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + r * x));
    a2 = float3(2.0f * (x * z + r * y), 2.0f * (y * z - r * x), 1.0f - 2.0f * (x * x + y * y));
}

inline uint32_t d_pcg_hash(uint32_t v) {
    v = v * 747796405u + 2891336453u;
    const uint32_t word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float d_hash_uniform(uint32_t h) {
    return float(h >> 8u) * 5.9604644775390625e-8f;
}

inline uint32_t pack_split_k(uint32_t kx, uint32_t ky, uint32_t kz) {
    return (kx & 0xFFu) | ((ky & 0xFFu) << 8u) | ((kz & 0xFFu) << 16u);
}

inline uint32_t unpack_split_k(uint32_t packed, int axis) {
    const uint32_t v = (packed >> uint32_t(8 * axis)) & 0xFFu;
    return max(v, 1u);
}

// --- Gradient accumulation / scaling helpers for mini-batch training ---

kernel void accumulate_float_buffer(
    device float* dst            [[buffer(0)]],
    device const float* src      [[buffer(1)]],
    constant uint32_t& count     [[buffer(2)]],
    uint i                       [[thread_position_in_grid]])
{
    if (i >= count) return;
    dst[i] += src[i];
}

kernel void scale_float_buffer(
    device float* buf            [[buffer(0)]],
    constant float& scale        [[buffer(1)]],
    constant uint32_t& count     [[buffer(2)]],
    uint i                       [[thread_position_in_grid]])
{
    if (i >= count) return;
    buf[i] *= scale;
}

// --- Per-step densification & frequency statistics ---

kernel void accumulate_densification_stats(
    device const uint8_t* visible_mask     [[buffer(0)]],
    device const float* projected_grads    [[buffer(1)]],
    device DensificationStats* stats       [[buffer(2)]],
    device const Mean2DConicOpacity* proj  [[buffer(3)]],
    constant DensityStatsUniforms& u       [[buffer(4)]],
    uint idx                               [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    if (visible_mask[idx] == 0u) return;

    const uint64_t gbase = uint64_t(idx) * uint64_t(IGS_PROJ_GRAD_FIELDS);
    // Scale pixel gradients into NDC units so upstream InstantGS thresholds match directly.
    const float sx = 0.5f * float(u.width);
    const float sy = 0.5f * float(u.height);
    const float gx = projected_grads[gbase + IGS_GRAD_MEAN_X] * sx;
    const float gy = projected_grads[gbase + IGS_GRAD_MEAN_Y] * sy;
    const float ax = projected_grads[gbase + IGS_GRAD_ABS_MEAN_X] * sx;
    const float ay = projected_grads[gbase + IGS_GRAD_ABS_MEAN_Y] * sy;

    // Recover 2D covariance major eigenvalue from positive scaled conic (a, b, c).
    const Mean2DConicOpacity pg = proj[idx];
    const float inv_s = 2.0f / IGS_LOG2E;
    const float A = pg.conic_a * inv_s;
    const float B = pg.conic_b * inv_s;
    const float C = pg.conic_c * inv_s;
    const float det_con = max(A * C - B * B, 1.0e-12f);
    const float cov_xx = C / det_con;
    const float cov_xy = -B / det_con;
    const float cov_yy = A / det_con;
    const float mid = 0.5f * (cov_xx + cov_yy);
    const float half_diff = 0.5f * (cov_xx - cov_yy);
    const float lam_max = mid + sqrt(max(0.0f, half_diff * half_diff + cov_xy * cov_xy));
    const float ext_norm = (6.0f * sqrt(max(lam_max, 0.0f))) / float(max(u.width, u.height));

    DensificationStats s = stats[idx];
    s.grad_accum += sqrt(gx * gx + gy * gy);
    s.grad_abs_accum += sqrt(ax * ax + ay * ay);
    s.denom += 1u;
    s.max_screen_extent = max(s.max_screen_extent, ext_norm);
    stats[idx] = s;
}

inline float sample_st_bilinear(device const float* st_map, uint32_t W, uint32_t H, float x, float y) {
    const float fx = floor(x), fy = floor(y);
    const int x0 = int(fx), y0 = int(fy);
    const float wx1 = x - fx, wy1 = y - fy;
    float sum = 0.0f;
    for (int dy = 0; dy <= 1; ++dy) {
        const int yy = y0 + dy;
        if (yy < 0 || yy >= int(H)) continue;
        const float wy = (dy != 0) ? wy1 : (1.0f - wy1);
        for (int dx = 0; dx <= 1; ++dx) {
            const int xx = x0 + dx;
            if (xx < 0 || xx >= int(W)) continue;
            const float wx = (dx != 0) ? wx1 : (1.0f - wx1);
            sum += wy * wx * st_map[uint64_t(yy) * uint64_t(W) + uint32_t(xx)];
        }
    }
    return sum + 1.0e-5f;
}

kernel void accumulate_freq_stats(
    device const uint8_t* visible_mask        [[buffer(0)]],
    device const Mean2DConicOpacity* proj     [[buffer(1)]],
    device const float* scales_raw            [[buffer(2)]],
    device const float* rotations_raw         [[buffer(3)]],
    device const float* projected_grads       [[buffer(4)]],
    device const float* st_map                [[buffer(5)]],
    device FreqStats* freq_stats              [[buffer(6)]],
    device const uchar* mask                  [[buffer(7)]],
    constant FreqStatsUniforms& u             [[buffer(8)]],
    uint idx                                  [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    if (visible_mask[idx] == 0u) return;

    const Mean2DConicOpacity g = proj[idx];
    if (!(g.opacity > u.opacity_threshold)) return;

    const uint64_t gbase = uint64_t(idx) * uint64_t(IGS_PROJ_GRAD_FIELDS);
    const float gx = projected_grads[gbase + IGS_GRAD_MEAN_X] * (0.5f * float(u.width));
    const float gy = projected_grads[gbase + IGS_GRAD_MEAN_Y] * (0.5f * float(u.height));
    if (!(gx * gx + gy * gy > u.grad_threshold * u.grad_threshold)) return;

    // Recover 2D covariance from positive scaled conic (a, b, c) for ellipse jitter sampling.
    const float inv_s = 2.0f / IGS_LOG2E;
    const float A = g.conic_a * inv_s;
    const float B = g.conic_b * inv_s;
    const float C = g.conic_c * inv_s;
    const float det_con = max(A * C - B * B, 1.0e-12f);
    const float cov_xx = C / det_con;
    const float cov_xy = -B / det_con;
    const float cov_yy = A / det_con;

    // Box-Muller sample inside 2D covariance ellipse.
    const uint32_t h1 = d_pcg_hash(idx ^ u.seed);
    const uint32_t h2 = d_pcg_hash(idx ^ (u.seed * 1664525u + 1013904223u));
    const float u1 = max(1.0f - d_hash_uniform(h1), 1.0e-6f);
    const float u2 = d_hash_uniform(h2);
    const float rad = sqrt(-2.0f * log(u1));
    const float ang = 6.2831853071795864f * u2;
    const float ex = rad * cos(ang), ey = rad * sin(ang);
    const float L11 = sqrt(max(cov_xx, 1.0e-6f));
    const float L21 = cov_xy / L11;
    const float L22 = sqrt(max(cov_yy - L21 * L21, 1.0e-6f));
    const float sx = g.x + L11 * ex;
    const float sy = g.y + (L21 * ex + L22 * ey);

    const bool has_mask = ((u.flags & 1u) != 0u);
    const bool is_2dgs = ((u.flags & 2u) != 0u);
    if (has_mask) {
        const int mx = clamp(int(rint(sx)), 0, int(u.width) - 1);
        const int my = clamp(int(rint(sy)), 0, int(u.height) - 1);
        if (mask[uint64_t(my) * uint64_t(u.width) + uint64_t(mx)] == 0u) return;
    }

    const float inv_wl = sample_st_bilinear(st_map, u.width, u.height, sx, sy);

    const float inv_z = 1.0f / max(g.depth, 1.0e-4f);
    const float x_z = clamp((g.x - u.cx) / u.focal_x, -u.limx, u.limx);
    const float y_z = clamp((g.y - u.cy) / u.focal_y, -u.limy, u.limy);
    const float J00 = u.focal_x * inv_z;
    const float J02 = -J00 * x_z;
    const float J11 = u.focal_y * inv_z;
    const float J12 = -J11 * y_z;

    const float3 scale = float3(
        exp(scales_raw[idx * 3u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 1u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 2u]) * u.scale_modifier);
    const float4 q = float4(
        rotations_raw[idx * 4u], rotations_raw[idx * 4u + 1u],
        rotations_raw[idx * 4u + 2u], rotations_raw[idx * 4u + 3u]);
    float3 R0, R1, R2;
    d_quat_to_local_axes(q, R0, R1, R2);

    // Local axes transformed into camera space: R_view * R_local[:, j] * scale[j].
    float3 Rc[3] = {R0, R1, R2};
    float sc[3] = {scale.x, scale.y, scale.z};
    float max_a2 = 0.0f;
    FreqStats fs = freq_stats[idx];
    uint32_t ks[3];
    for (int j = 0; j < 3; ++j) {
        if (is_2dgs && j == 2) {
            ks[2] = 1u;
            continue;
        }
        const float3 lv = Rc[j];
        const float cx_v = u.viewmatrix[0] * lv.x + u.viewmatrix[4] * lv.y + u.viewmatrix[8] * lv.z;
        const float cy_v = u.viewmatrix[1] * lv.x + u.viewmatrix[5] * lv.y + u.viewmatrix[9] * lv.z;
        const float cz_v = u.viewmatrix[2] * lv.x + u.viewmatrix[6] * lv.y + u.viewmatrix[10] * lv.z;
        const float pu = J00 * (cx_v * sc[j]) + J02 * (cz_v * sc[j]);
        const float pv = J11 * (cy_v * sc[j]) + J12 * (cz_v * sc[j]);
        const float a2 = pu * pu + pv * pv + 1.0e-8f;
        max_a2 = max(max_a2, a2);
        const float eta = sqrt(a2) * inv_wl;
        const uint32_t k = uint32_t(clamp(int(ceil(sqrt(max(eta, 1.0f)))), 1, int(kSplitKMax)));
        ks[j] = max(unpack_split_k(fs.split_k_packed, j), k);
    }
    fs.split_k_packed = pack_split_k(ks[0], ks[1], ks[2]);
    fs.accum_view_count += 1u;
    const float eta_max = sqrt(max_a2) * inv_wl;
    if (eta_max > u.eta_high_threshold) {
        fs.eta_high_count += 1u;
    } else if (eta_max <= u.eta_low_threshold) {
        fs.eta_low_count += 1u;
    }
    freq_stats[idx] = fs;
}

// --- Selection kernels ---

kernel void select_long_axis_parents(
    device const DensificationStats* stats [[buffer(0)]],
    device const float* opacities          [[buffer(1)]],
    device uint32_t* parent_flags          [[buffer(2)]],
    constant LongAxisSelectUniforms& u     [[buffer(3)]],
    uint idx                               [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const DensificationStats s = stats[idx];
    const float inv_den = (s.denom != 0u) ? (1.0f / float(s.denom)) : 0.0f;
    const float grads = s.grad_accum * inv_den;
    const float grads_abs = s.grad_abs_accum * inv_den;
    const float r = clamp((grads + u.ratio_eps) / (grads_abs + u.ratio_eps), 0.0f, 1.0f);
    const float x = 1.0f - r;
    const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
    const float w = u.score_base + u.score_weight * ((x8 * x4) * (x2 * x));
    const float score = fabs(grads_abs) * w;
    const bool oversized = (u.screen_extent_threshold > 0.0f && s.max_screen_extent >= u.screen_extent_threshold);
    bool sel = (score >= u.grad_threshold) || oversized;
    if (u.opacity_gate != 0u && sel) {
        const float child_op_logit = (u.mass_conserving != 0u)
            ? d_mass_conserving_opacity_logit(opacities[idx])
            : d_child_opacity_logit(opacities[idx], u.child_opacity_scale);
        sel = d_sigmoid(child_op_logit) >= u.prune_min_opacity;
    }
    parent_flags[idx] = sel ? 1u : 0u;
}

kernel void select_structure_densify(
    device const DensificationStats* stats  [[buffer(0)]],
    device const FreqStats* freq_stats      [[buffer(1)]],
    device const float* scales_raw          [[buffer(2)]],
    device const float* opacities           [[buffer(3)]],
    device uint32_t* clone_flags            [[buffer(4)]],
    device uint32_t* split_counts           [[buffer(5)]],
    device uint32_t* prune_flags            [[buffer(6)]],
    constant StructureSelectUniforms& u     [[buffer(7)]],
    uint idx                                [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const DensificationStats s = stats[idx];
    const float inv_den = (s.denom != 0u) ? (1.0f / float(s.denom)) : 0.0f;
    const float grads = s.grad_accum * inv_den;
    const float grads_abs = s.grad_abs_accum * inv_den;
    const bool clone_grad_high = fabs(grads) >= u.structure_grad_threshold;
    const bool abs_high = fabs(grads_abs) >= u.structure_grad_abs_threshold;
    const bool ratio_grad_high = fabs(grads) >= u.split_ratio_grad_threshold;

    const FreqStats fs = freq_stats[idx];
    const float views = float(fs.accum_view_count);
    const bool valid = (views > 0.0f);
    const float high_ratio = valid ? (float(fs.eta_high_count) / views) : 0.0f;
    const float low_ratio = valid ? (float(fs.eta_low_count) / views) : 0.0f;
    const bool high_ratio_and_grad = (high_ratio > u.split_ratio_threshold) && ratio_grad_high;

    const float max_s = (u.is_2dgs != 0u)
        ? exp(max(scales_raw[idx * 3u], scales_raw[idx * 3u + 1u]))
        : exp(max(max(scales_raw[idx * 3u], scales_raw[idx * 3u + 1u]), scales_raw[idx * 3u + 2u]));
    const bool small = (max_s <= u.dense_extent_threshold);
    const bool large = !small;
    const bool important = (views > u.importance_score_threshold);

    const bool do_clone = important && small && (high_ratio_and_grad || clone_grad_high);
    const bool do_split = important && large && (high_ratio_and_grad || abs_high);

    uint32_t children = 0u;
    if (do_split) {
        const uint32_t kx = unpack_split_k(fs.split_k_packed, 0);
        const uint32_t ky = unpack_split_k(fs.split_k_packed, 1);
        const uint32_t kz = (u.is_2dgs != 0u) ? 1u : unpack_split_k(fs.split_k_packed, 2);
        const uint32_t prod = kx * ky * kz;
        children = (prod > 1u) ? prod : 2u;
    }

    bool prune = ((low_ratio > u.prune_ratio_threshold) && valid) || (s.denom == 0u);
    if (d_sigmoid(opacities[idx]) < u.prune_min_opacity) prune = true;
    if (u.max_scale_gate != 0u && max_s > u.prune_max_scale) prune = true;
    // Note: split parents are marked pruned on the host ONLY if all split children fit under max_gaussians.

    clone_flags[idx] = do_clone ? 1u : 0u;
    split_counts[idx] = children;
    prune_flags[idx] = prune ? 1u : 0u;
}

// --- Long-axis split ---

kernel void apply_long_axis_split(
    device float* means3D                  [[buffer(0)]],
    device float* scales_raw               [[buffer(1)]],
    device float* rotations                [[buffer(2)]],
    device float* opacities                [[buffer(3)]],
    device float* sh_dc                    [[buffer(4)]],
    device float* sh_rest                  [[buffer(5)]],
    device const uint32_t* parent_flags    [[buffer(6)]],
    device const uint32_t* parent_offsets  [[buffer(7)]],
    device uint8_t* reset_moment_mask      [[buffer(8)]],
    constant LongAxisSplitUniforms& u      [[buffer(9)]],
    uint pidx                              [[thread_position_in_grid]])
{
    if (pidx >= u.old_count) return;
    if (parent_flags[pidx] == 0u) return;
    const uint32_t out_idx = parent_offsets[pidx];
    const uint32_t child = u.old_count + out_idx;
    if (child >= u.max_capacity) return;

    const float3 p_xyz = float3(means3D[pidx * 3u], means3D[pidx * 3u + 1u], means3D[pidx * 3u + 2u]);
    const float s0 = scales_raw[pidx * 3u];
    const float s1 = scales_raw[pidx * 3u + 1u];
    const float s2 = scales_raw[pidx * 3u + 2u];
    int axis = 0;
    float max_raw = s0;
    if (s1 > max_raw) { max_raw = s1; axis = 1; }
    if (u.is_2dgs == 0u && s2 > max_raw) { max_raw = s2; axis = 2; }
    const float max_s = exp(max_raw);

    const float ns0 = s0 + (axis == 0 ? u.log_long_axis_scale : u.log_other_axis_scale);
    const float ns1 = s1 + (axis == 1 ? u.log_long_axis_scale : u.log_other_axis_scale);
    const float ns2 = s2 + (axis == 2 ? u.log_long_axis_scale : u.log_other_axis_scale);
    const float new_op = ((u.flags & 1u) != 0u)
        ? d_mass_conserving_opacity_logit(opacities[pidx])
        : d_child_opacity_logit(opacities[pidx], u.child_opacity_scale);

    const float4 q = float4(rotations[pidx * 4u], rotations[pidx * 4u + 1u],
                            rotations[pidx * 4u + 2u], rotations[pidx * 4u + 3u]);
    float3 R0, R1, R2;
    d_quat_to_local_axes(q, R0, R1, R2);
    const float3 dir = (axis == 0) ? R0 : (axis == 1) ? R1 : R2;
    const float3 disp = dir * (max_s * u.child_offset);

    const float3 p_pos = p_xyz + disp;
    const float3 c_pos = p_xyz - disp;
    means3D[pidx * 3u] = p_pos.x; means3D[pidx * 3u + 1u] = p_pos.y; means3D[pidx * 3u + 2u] = p_pos.z;
    means3D[child * 3u] = c_pos.x; means3D[child * 3u + 1u] = c_pos.y; means3D[child * 3u + 2u] = c_pos.z;

    scales_raw[pidx * 3u] = ns0; scales_raw[pidx * 3u + 1u] = ns1; scales_raw[pidx * 3u + 2u] = ns2;
    scales_raw[child * 3u] = ns0; scales_raw[child * 3u + 1u] = ns1; scales_raw[child * 3u + 2u] = ns2;
    opacities[pidx] = new_op;
    opacities[child] = new_op;

    rotations[child * 4u] = q.x; rotations[child * 4u + 1u] = q.y;
    rotations[child * 4u + 2u] = q.z; rotations[child * 4u + 3u] = q.w;
    sh_dc[child * 3u] = sh_dc[pidx * 3u];
    sh_dc[child * 3u + 1u] = sh_dc[pidx * 3u + 1u];
    sh_dc[child * 3u + 2u] = sh_dc[pidx * 3u + 2u];

    const uint64_t sb = uint64_t(pidx) * uint64_t(IGS_SH_REST_VALUES);
    const uint64_t db = uint64_t(child) * uint64_t(IGS_SH_REST_VALUES);
    for (uint64_t k = 0; k < uint64_t(IGS_SH_REST_VALUES); ++k) {
        sh_rest[db + k] = sh_rest[sb + k];
    }

    reset_moment_mask[pidx] = 1u;
    reset_moment_mask[child] = 1u;
}

// --- Structure-tensor clone & analytic grid split ---

kernel void apply_structure_clone_and_split(
    device float* means3D                  [[buffer(0)]],
    device float* scales_raw               [[buffer(1)]],
    device float* rotations                [[buffer(2)]],
    device float* opacities                [[buffer(3)]],
    device float* sh_dc                    [[buffer(4)]],
    device float* sh_rest                  [[buffer(5)]],
    device const FreqStats* freq_stats     [[buffer(6)]],
    device const uint32_t* clone_flags     [[buffer(7)]],
    device const uint32_t* clone_offsets   [[buffer(8)]],
    device const uint32_t* split_counts    [[buffer(9)]],
    device const uint32_t* split_offsets   [[buffer(10)]],
    device uint8_t* reset_moment_mask      [[buffer(11)]],
    constant StructureApplyUniforms& u     [[buffer(12)]],
    uint pidx                              [[thread_position_in_grid]])
{
    if (pidx >= u.old_count) return;

    const float3 p_xyz = float3(means3D[pidx * 3u], means3D[pidx * 3u + 1u], means3D[pidx * 3u + 2u]);
    const float s0 = scales_raw[pidx * 3u];
    const float s1 = scales_raw[pidx * 3u + 1u];
    const float s2 = scales_raw[pidx * 3u + 2u];
    const float4 q = float4(rotations[pidx * 4u], rotations[pidx * 4u + 1u],
                            rotations[pidx * 4u + 2u], rotations[pidx * 4u + 3u]);
    const float op = opacities[pidx];
    const float3 dc = float3(sh_dc[pidx * 3u], sh_dc[pidx * 3u + 1u], sh_dc[pidx * 3u + 2u]);
    const uint64_t sb = uint64_t(pidx) * uint64_t(IGS_SH_REST_VALUES);

    if (clone_flags[pidx] != 0u) {
        const uint32_t dst = u.old_count + clone_offsets[pidx];
        if (dst < u.max_capacity) {
            means3D[dst * 3u] = p_xyz.x; means3D[dst * 3u + 1u] = p_xyz.y; means3D[dst * 3u + 2u] = p_xyz.z;
            scales_raw[dst * 3u] = s0; scales_raw[dst * 3u + 1u] = s1; scales_raw[dst * 3u + 2u] = s2;
            rotations[dst * 4u] = q.x; rotations[dst * 4u + 1u] = q.y;
            rotations[dst * 4u + 2u] = q.z; rotations[dst * 4u + 3u] = q.w;
            opacities[dst] = op;
            sh_dc[dst * 3u] = dc.x; sh_dc[dst * 3u + 1u] = dc.y; sh_dc[dst * 3u + 2u] = dc.z;
            const uint64_t db = uint64_t(dst) * uint64_t(IGS_SH_REST_VALUES);
            for (uint64_t k = 0; k < uint64_t(IGS_SH_REST_VALUES); ++k) sh_rest[db + k] = sh_rest[sb + k];
            reset_moment_mask[dst] = 1u;
        }
    }

    const uint32_t n_children = split_counts[pidx];
    if (n_children > 0u) {
        const uint32_t base_dst = u.old_count + u.clone_count + split_offsets[pidx];
        uint32_t kx = unpack_split_k(freq_stats[pidx].split_k_packed, 0);
        uint32_t ky = unpack_split_k(freq_stats[pidx].split_k_packed, 1);
        uint32_t kz = (u.is_2dgs != 0u) ? 1u : unpack_split_k(freq_stats[pidx].split_k_packed, 2);
        if (kx * ky * kz == 1u) {
            // Fallback split along largest axis when structure map didn't give >1.
            if (s0 >= s1 && (u.is_2dgs != 0u || s0 >= s2)) kx = 2u;
            else if (u.is_2dgs != 0u || s1 >= s2) ky = 2u;
            else kz = 2u;
        }

        const float ns0 = s0 - u.child_scale_power * log(float(kx));
        const float ns1 = s1 - u.child_scale_power * log(float(ky));
        const float ns2 = s2 - u.child_scale_power * log(float(kz));
        const float child_op = d_child_opacity_logit(op, u.child_opacity_scale);
        const float sx_step = kSqrt12 * exp(s0) / float(kx);
        const float sy_step = kSqrt12 * exp(s1) / float(ky);
        const float sz_step = kSqrt12 * exp(s2) / float(kz);

        float3 R0, R1, R2;
        d_quat_to_local_axes(q, R0, R1, R2);

        for (uint32_t r = 0; r < n_children; ++r) {
            const uint32_t dst = base_dst + r;
            if (dst >= u.max_capacity) break;
            const uint32_t iz = r % kz;
            const uint32_t iy = (r / kz) % ky;
            const uint32_t ix = r / (ky * kz);
            const float lx = (float(ix) - float(kx - 1u) * 0.5f) * sx_step;
            const float ly = (float(iy) - float(ky - 1u) * 0.5f) * sy_step;
            const float lz = (float(iz) - float(kz - 1u) * 0.5f) * sz_step;
            const float3 c_xyz = p_xyz + R0 * lx + R1 * ly + R2 * lz;

            means3D[dst * 3u] = c_xyz.x; means3D[dst * 3u + 1u] = c_xyz.y; means3D[dst * 3u + 2u] = c_xyz.z;
            scales_raw[dst * 3u] = ns0; scales_raw[dst * 3u + 1u] = ns1; scales_raw[dst * 3u + 2u] = ns2;
            rotations[dst * 4u] = q.x; rotations[dst * 4u + 1u] = q.y;
            rotations[dst * 4u + 2u] = q.z; rotations[dst * 4u + 3u] = q.w;
            opacities[dst] = child_op;
            sh_dc[dst * 3u] = dc.x; sh_dc[dst * 3u + 1u] = dc.y; sh_dc[dst * 3u + 2u] = dc.z;
            const uint64_t db = uint64_t(dst) * uint64_t(IGS_SH_REST_VALUES);
            for (uint64_t k = 0; k < uint64_t(IGS_SH_REST_VALUES); ++k) sh_rest[db + k] = sh_rest[sb + k];
            reset_moment_mask[dst] = 1u;
        }
    }
}

// --- Opacity decay & pruning mask ---

kernel void apply_opacity_decay(
    device float* opacities      [[buffer(0)]],
    constant float& decay        [[buffer(1)]],
    constant uint32_t& count     [[buffer(2)]],
    uint idx                     [[thread_position_in_grid]])
{
    if (idx >= count) return;
    opacities[idx] = d_logit(d_sigmoid(opacities[idx]) * decay);
}

kernel void build_prune_keep_mask(
    device const float* opacities     [[buffer(0)]],
    device const float* scales_raw    [[buffer(1)]],
    device const uint32_t* custom     [[buffer(2)]],
    device uint32_t* keep_flags       [[buffer(3)]],
    constant float& min_opacity       [[buffer(4)]],
    constant float& max_scale         [[buffer(5)]],
    constant uint32_t& count          [[buffer(6)]],
    constant uint32_t& use_custom     [[buffer(7)]],
    uint idx                          [[thread_position_in_grid]])
{
    if (idx >= count) return;
    const bool use_custom_mask = ((use_custom & 1u) != 0u);
    const bool is_2dgs = ((use_custom & 2u) != 0u);
    bool prune = (d_sigmoid(opacities[idx]) < min_opacity);
    if (max_scale > 0.0f) {
        const float ms = is_2dgs
            ? exp(max(scales_raw[idx * 3u], scales_raw[idx * 3u + 1u]))
            : exp(max(max(scales_raw[idx * 3u], scales_raw[idx * 3u + 1u]), scales_raw[idx * 3u + 2u]));
        if (ms > max_scale) prune = true;
    }
    if (use_custom_mask && custom[idx] != 0u) prune = true;
    keep_flags[idx] = prune ? 0u : 1u;
}

// --- Compaction & Morton gather (copies stride floats per Gaussian; optional zero-out on reset) ---

kernel void compact_group_floats(
    device const float* src            [[buffer(0)]],
    device float* dst                  [[buffer(1)]],
    device const uint32_t* keep_flags  [[buffer(2)]],
    device const uint32_t* keep_offs   [[buffer(3)]],
    device const uint8_t* zero_mask    [[buffer(4)]],
    constant uint32_t& count           [[buffer(5)]],
    constant uint32_t& stride          [[buffer(6)]],
    constant uint32_t& apply_zero      [[buffer(7)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= count) return;
    if (keep_flags[idx] == 0u) return;
    const uint32_t dst_i = keep_offs[idx];
    const uint64_t s_base = uint64_t(idx) * uint64_t(stride);
    const uint64_t d_base = uint64_t(dst_i) * uint64_t(stride);
    const bool z = (apply_zero != 0u && zero_mask[idx] != 0u);
    for (uint32_t k = 0; k < stride; ++k) {
        dst[d_base + k] = z ? 0.0f : src[s_base + k];
    }
}

kernel void compact_densification_stats(
    device const DensificationStats* src [[buffer(0)]],
    device DensificationStats* dst       [[buffer(1)]],
    device const uint32_t* keep_flags    [[buffer(2)]],
    device const uint32_t* keep_offs     [[buffer(3)]],
    constant uint32_t& count             [[buffer(4)]],
    uint idx                             [[thread_position_in_grid]])
{
    if (idx >= count || keep_flags[idx] == 0u) return;
    dst[keep_offs[idx]] = src[idx];
}

// --- 63-bit 3D Morton spatial reordering ---

inline uint64_t prep_morton(uint64_t v) {
    v = (v | (v << 32u)) & 0x001F00000000FFFFull;
    v = (v | (v << 16u)) & 0x001F0000FF0000FFull;
    v = (v | (v << 8u))  & 0x100F00F00F00F00Full;
    v = (v | (v << 4u))  & 0x10C30C30C30C30C3ull;
    v = (v | (v << 2u))  & 0x1249249249249249ull;
    return v;
}

kernel void compute_morton_codes_63(
    device const float* means3D   [[buffer(0)]],
    device uint64_t* codes        [[buffer(1)]],
    device uint32_t* indices      [[buffer(2)]],
    constant MortonUniforms& u    [[buffer(3)]],
    uint idx                      [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const float3 p = float3(means3D[idx * 3u], means3D[idx * 3u + 1u], means3D[idx * 3u + 2u]);
    const float3 mn = float3(u.min_x, u.min_y, u.min_z);
    const float3 mx = float3(u.max_x, u.max_y, u.max_z);
    const float3 span = max(mx - mn, float3(1.0e-12f));
    constexpr float kMax = float((1u << 21u) - 1u);
    const uint64_t x = uint64_t(clamp((p.x - mn.x) / span.x * kMax, 0.0f, kMax));
    const uint64_t y = uint64_t(clamp((p.y - mn.y) / span.y * kMax, 0.0f, kMax));
    const uint64_t z = uint64_t(clamp((p.z - mn.z) / span.z * kMax, 0.0f, kMax));
    codes[idx] = prep_morton(x) | (prep_morton(y) << 1u) | (prep_morton(z) << 2u);
    indices[idx] = idx;
}

kernel void gather_group_floats(
    device const float* src           [[buffer(0)]],
    device float* dst                 [[buffer(1)]],
    device const uint32_t* order      [[buffer(2)]],
    constant uint32_t& count          [[buffer(3)]],
    constant uint32_t& stride         [[buffer(4)]],
    uint idx                          [[thread_position_in_grid]])
{
    if (idx >= count) return;
    const uint32_t src_i = order[idx];
    const uint64_t s_base = uint64_t(src_i) * uint64_t(stride);
    const uint64_t d_base = uint64_t(idx) * uint64_t(stride);
    for (uint32_t k = 0; k < stride; ++k) {
        dst[d_base + k] = src[s_base + k];
    }
}

// --- Phase 4: uint16 compaction & Morton gather for FP16 Adam moment buffers ---

kernel void compact_group_u16(
    device const uint16_t* src         [[buffer(0)]],
    device uint16_t* dst               [[buffer(1)]],
    device const uint32_t* keep_flags  [[buffer(2)]],
    device const uint32_t* keep_offs   [[buffer(3)]],
    device const uint8_t* zero_mask    [[buffer(4)]],
    constant uint32_t& count           [[buffer(5)]],
    constant uint32_t& stride          [[buffer(6)]],
    constant uint32_t& apply_zero      [[buffer(7)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= count || keep_flags[idx] == 0u) return;
    const uint32_t dst_i = keep_offs[idx];
    const uint64_t s_base = uint64_t(idx) * uint64_t(stride);
    const uint64_t d_base = uint64_t(dst_i) * uint64_t(stride);
    const bool z = (apply_zero != 0u && zero_mask[idx] != 0u);
    for (uint32_t k = 0; k < stride; ++k) {
        dst[d_base + k] = z ? uint16_t(0u) : src[s_base + k];
    }
}

kernel void gather_group_u16(
    device const uint16_t* src         [[buffer(0)]],
    device uint16_t* dst               [[buffer(1)]],
    device const uint32_t* order       [[buffer(2)]],
    constant uint32_t& count           [[buffer(3)]],
    constant uint32_t& stride          [[buffer(4)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= count) return;
    const uint32_t src_i = order[idx];
    const uint64_t s_base = uint64_t(src_i) * uint64_t(stride);
    const uint64_t d_base = uint64_t(idx) * uint64_t(stride);
    for (uint32_t k = 0; k < stride; ++k) {
        dst[d_base + k] = src[s_base + k];
    }
}
