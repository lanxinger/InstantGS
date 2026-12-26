#include "shader_types.h"

constant float SH_C0 = 0.28209479177387814f;
constant float SH_C1 = 0.4886025119029199f;
constant float SH_C2[5] = {
    1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
    -1.0925484305920792f, 0.5462742152960396f
};
constant float SH_C3[7] = {
    -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
    0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f
};

inline float3 sh_rest_coeff_quantized_bwd(device const int8_t* sh_rest, uint32_t idx, int c) {
    const uint64_t block_first = (uint64_t(idx) / IGS_SH_BLOCK_GAUSSIANS) * IGS_SH_BLOCK_GAUSSIANS;
    const uint64_t base = block_first * uint64_t(IGS_SH_REST_ROWS);
    const uint64_t exp_base = base + uint64_t(IGS_SH_REST_VALUES) * IGS_SH_BLOCK_GAUSSIANS + uint64_t(c) * 4u;
    const uint64_t coeff_base = base + uint64_t(c * 3) * IGS_SH_BLOCK_GAUSSIANS;
    const uint32_t lane = idx & (IGS_SH_BLOCK_GAUSSIANS - 1u);

    const float sr = as_type<float>((127 + int(sh_rest[exp_base + 0u])) << 23);
    const float sg = as_type<float>((127 + int(sh_rest[exp_base + 1u])) << 23);
    const float sb = as_type<float>((127 + int(sh_rest[exp_base + 2u])) << 23);
    return float3(
        float(sh_rest[coeff_base + lane * 2u]) * sr,
        float(sh_rest[coeff_base + lane * 2u + 1u]) * sg,
        float(sh_rest[coeff_base + uint64_t(IGS_SH_BLUE_OFFSET) + lane]) * sb);
}

inline float3 sh_rest_coeff_float_bwd(device const float* sh_rest_f, uint32_t idx, int c) {
    const uint64_t base = uint64_t(idx) * uint64_t(IGS_SH_REST_VALUES);
    return float3(
        sh_rest_f[base + uint64_t(c)],
        sh_rest_f[base + uint64_t(IGS_SH_REST_COEFFS + c)],
        sh_rest_f[base + uint64_t(2 * IGS_SH_REST_COEFFS + c)]);
}

inline float sh_basis_val(int k, float x, float y, float z, float xx, float yy, float zz, float xy, float yz, float xz) {
    switch (k) {
        case 0: return SH_C1 * (-y);
        case 1: return SH_C1 * z;
        case 2: return SH_C1 * (-x);
        case 3: return SH_C2[0] * xy;
        case 4: return SH_C2[1] * yz;
        case 5: return SH_C2[2] * (2.0f * zz - xx - yy);
        case 6: return SH_C2[3] * xz;
        case 7: return SH_C2[4] * (xx - yy);
        case 8: return SH_C3[0] * y * (3.0f * xx - yy);
        case 9: return SH_C3[1] * xy * z;
        case 10: return SH_C3[2] * y * (4.0f * zz - xx - yy);
        case 11: return SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        case 12: return SH_C3[4] * x * (4.0f * zz - xx - yy);
        case 13: return SH_C3[5] * z * (xx - yy);
        default: return SH_C3[6] * x * (xx - 3.0f * yy);
    }
}

inline float3 sh_basis_deriv(int k, float x, float y, float z, float xx, float yy, float zz, float xy, float yz, float xz) {
    switch (k) {
        case 0: return SH_C1 * float3(0.0f, -1.0f, 0.0f);
        case 1: return SH_C1 * float3(0.0f, 0.0f, 1.0f);
        case 2: return SH_C1 * float3(-1.0f, 0.0f, 0.0f);
        case 3: return SH_C2[0] * float3(y, x, 0.0f);
        case 4: return SH_C2[1] * float3(0.0f, z, y);
        case 5: return SH_C2[2] * float3(-2.0f * x, -2.0f * y, 4.0f * z);
        case 6: return SH_C2[3] * float3(z, 0.0f, x);
        case 7: return SH_C2[4] * float3(2.0f * x, -2.0f * y, 0.0f);
        case 8: return SH_C3[0] * float3(6.0f * xy, 3.0f * (xx - yy), 0.0f);
        case 9: return SH_C3[1] * float3(yz, xz, xy);
        case 10: return SH_C3[2] * float3(-2.0f * xy, 4.0f * zz - xx - 3.0f * yy, 8.0f * yz);
        case 11: return SH_C3[3] * float3(-6.0f * xz, -6.0f * yz, 3.0f * (2.0f * zz - xx - yy));
        case 12: return SH_C3[4] * float3(4.0f * zz - 3.0f * xx - yy, -2.0f * xy, 8.0f * xz);
        case 13: return SH_C3[5] * float3(2.0f * xz, -2.0f * yz, xx - yy);
        default: return SH_C3[6] * float3(3.0f * (xx - yy), -6.0f * xy, 0.0f);
    }
}

kernel void backward_preprocess(
    device const float* means3D              [[buffer(0)]],
    device const float* scales_raw           [[buffer(1)]],
    device const float* rotations_raw        [[buffer(2)]],
    device const float* opacities_raw        [[buffer(3)]],
    device const int8_t* sh_rest_q           [[buffer(4)]],
    device const float* sh_rest_f            [[buffer(5)]],
    device const uint8_t* clamped_mask       [[buffer(6)]],
    device const uint8_t* visible_mask       [[buffer(7)]],
    device const float* projected_grads      [[buffer(8)]],
    device float* grad_means3D               [[buffer(9)]],
    device float* grad_scales_raw            [[buffer(10)]],
    device float* grad_rotations             [[buffer(11)]],
    device float* grad_opacities             [[buffer(12)]],
    device float* grad_sh_dc                 [[buffer(13)]],
    device float* grad_sh_rest               [[buffer(14)]],
    device const float* filter_3d_var        [[buffer(15)]],
    device const float* grad_depth_proj      [[buffer(16)]],
    device atomic<float>* grad_cam_pose      [[buffer(17)]],
    constant BackwardPreprocessUniforms& u   [[buffer(18)]],
    uint idx                                 [[thread_position_in_grid]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const bool opt_pose = ((u.flags & 4u) != 0u);
    float3 pose_gw = float3(0.0f);
    float3 pose_gv = float3(0.0f);
    float2 pose_gpp = float2(0.0f);

    if (idx < u.num_gaussians) {
        const uint64_t i3 = uint64_t(idx) * 3u;
        const uint64_t i4 = uint64_t(idx) * 4u;
        const uint64_t i45 = uint64_t(idx) * uint64_t(IGS_SH_REST_VALUES);

        // Zero all output gradients first.
        grad_means3D[i3] = 0.0f; grad_means3D[i3 + 1u] = 0.0f; grad_means3D[i3 + 2u] = 0.0f;
        grad_scales_raw[i3] = 0.0f; grad_scales_raw[i3 + 1u] = 0.0f; grad_scales_raw[i3 + 2u] = 0.0f;
        grad_rotations[i4] = 0.0f; grad_rotations[i4 + 1u] = 0.0f; grad_rotations[i4 + 2u] = 0.0f; grad_rotations[i4 + 3u] = 0.0f;
        grad_opacities[idx] = 0.0f;
        grad_sh_dc[i3] = 0.0f; grad_sh_dc[i3 + 1u] = 0.0f; grad_sh_dc[i3 + 2u] = 0.0f;
        for (uint64_t k = 0; k < uint64_t(IGS_SH_REST_VALUES); ++k) {
            grad_sh_rest[i45 + k] = 0.0f;
        }

        if (visible_mask[idx] != 0u) {

    const uint64_t gbase = uint64_t(idx) * uint64_t(IGS_PROJ_GRAD_FIELDS);
    const float dL_dmx = projected_grads[gbase + IGS_GRAD_MEAN_X];
    const float dL_dmy = projected_grads[gbase + IGS_GRAD_MEAN_Y];
    const float dA = projected_grads[gbase + IGS_GRAD_CONIC_A];
    const float dB = projected_grads[gbase + IGS_GRAD_CONIC_B];
    const float dC = projected_grads[gbase + IGS_GRAD_CONIC_C];
    float dL_dcr = projected_grads[gbase + IGS_GRAD_COLOR_R];
    float dL_dcg = projected_grads[gbase + IGS_GRAD_COLOR_G];
    float dL_dcb = projected_grads[gbase + IGS_GRAD_COLOR_B];
    const float dL_dopw = projected_grads[gbase + IGS_GRAD_OPACITY_W];

    // SH clamp mask.
    const uint8_t cm = clamped_mask[idx];
    if (cm & 1u) dL_dcr = 0.0f;
    if (cm & 2u) dL_dcg = 0.0f;
    if (cm & 4u) dL_dcb = 0.0f;
    const float3 dL_dRGB = float3(dL_dcr, dL_dcg, dL_dcb);

    // DC gradient.
    grad_sh_dc[i3 + 0u] = SH_C0 * dL_dRGB.x;
    grad_sh_dc[i3 + 1u] = SH_C0 * dL_dRGB.y;
    grad_sh_dc[i3 + 2u] = SH_C0 * dL_dRGB.z;

    const float3 p_orig = float3(means3D[i3], means3D[i3 + 1u], means3D[i3 + 2u]);
    float3 dL_dmean_sh = float3(0.0f);
    if (u.sh_degree > 0u) {
        const float3 campos = float3(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
        const float3 delta = p_orig - campos;
        const float inv_len = rsqrt(max(dot(delta, delta), 1.0e-24f));
        const float3 dir = delta * inv_len;
        const float x = dir.x, y = dir.y, z = dir.z;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;

        const int active_coeffs = (u.sh_degree == 1u) ? 3 : (u.sh_degree == 2u) ? 8 : 15;
        const bool is_float = (u.sh_rest_is_float != 0u);
        float3 dL_ddir = float3(0.0f);
        for (int k = 0; k < active_coeffs; ++k) {
            const float basis = sh_basis_val(k, x, y, z, xx, yy, zz, xy, yz, xz);
            grad_sh_rest[i45 + uint64_t(k)] = basis * dL_dRGB.x;
            grad_sh_rest[i45 + uint64_t(IGS_SH_REST_COEFFS + k)] = basis * dL_dRGB.y;
            grad_sh_rest[i45 + uint64_t(2 * IGS_SH_REST_COEFFS + k)] = basis * dL_dRGB.z;

            const float3 coeff = is_float ? sh_rest_coeff_float_bwd(sh_rest_f, idx, k)
                                          : sh_rest_coeff_quantized_bwd(sh_rest_q, idx, k);
            dL_ddir += sh_basis_deriv(k, x, y, z, xx, yy, zz, xy, yz, xz) * dot(coeff, dL_dRGB);
        }
        dL_dmean_sh = inv_len * (dL_ddir - dot(dir, dL_ddir) * dir);
    }

    // Recompute forward projection terms for exact covariance/scale/rotation/mean gradients.
    const float pz = u.viewmatrix[2] * p_orig.x + u.viewmatrix[6] * p_orig.y + u.viewmatrix[10] * p_orig.z + u.viewmatrix[14];
    const float px = u.viewmatrix[0] * p_orig.x + u.viewmatrix[4] * p_orig.y + u.viewmatrix[8] * p_orig.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p_orig.x + u.viewmatrix[5] * p_orig.y + u.viewmatrix[9] * p_orig.z + u.viewmatrix[13];
    const float inv_z = 1.0f / pz;
    const float rx = px * inv_z;
    const float ry = py * inv_z;
    const float x_grad_mul = (rx < -u.limx || rx > u.limx) ? 0.0f : 1.0f;
    const float y_grad_mul = (ry < -u.limy || ry > u.limy) ? 0.0f : 1.0f;
    const float tx = clamp(rx, -u.limx, u.limx) * pz;
    const float ty = clamp(ry, -u.limy, u.limy) * pz;

    const float3 s_raw = float3(
        exp(scales_raw[i3]) * u.scale_modifier,
        exp(scales_raw[i3 + 1u]) * u.scale_modifier,
        exp(scales_raw[i3 + 2u]) * u.scale_modifier);
    const bool is_2dgs = ((u.flags & 1u) != 0u);
    const float s3d_sq = (u.has_filter_3d != 0u) ? max(filter_3d_var[idx], 0.0f) : 0.0f;
    const float3 s_sq = s_raw * s_raw;
    float3 s_eff = (s3d_sq > 0.0f) ? sqrt(s_sq + s3d_sq) : s_raw;
    float filter_3d_factor = (s3d_sq > 0.0f)
        ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y) * (s_raw.z / s_eff.z))
        : 1.0f;
    if (is_2dgs) {
        s_eff.z = 0.0f;
        filter_3d_factor = (s3d_sq > 0.0f) ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y)) : 1.0f;
    }

    const float4 q_raw = float4(rotations_raw[i4], rotations_raw[i4 + 1u], rotations_raw[i4 + 2u], rotations_raw[i4 + 3u]);
    const float n2 = dot(q_raw, q_raw);
    const bool q_clamped = (n2 < 1.0e-24f);
    const float inv_n = rsqrt(max(n2, 1.0e-24f));
    const float4 q = q_raw * inv_n;
    const float qr = q.x, qx = q.y, qy = q.z, qz = q.w;
    // Column-major R matching preprocess.metal.
    const float3 R0 = float3(1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - qr * qz), 2.0f * (qx * qz + qr * qy));
    const float3 R1 = float3(2.0f * (qx * qy + qr * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - qr * qx));
    const float3 R2 = float3(2.0f * (qx * qz - qr * qy), 2.0f * (qy * qz + qr * qx), 1.0f - 2.0f * (qx * qx + qy * qy));

    const float J00 = u.focal_x * inv_z;
    const float J02 = -(u.focal_x * tx) * (inv_z * inv_z);
    const float J11 = u.focal_y * inv_z;
    const float J12 = -(u.focal_y * ty) * (inv_z * inv_z);
    const float3 T0 = float3(
        u.viewmatrix[0] * J00 + u.viewmatrix[2] * J02,
        u.viewmatrix[4] * J00 + u.viewmatrix[6] * J02,
        u.viewmatrix[8] * J00 + u.viewmatrix[10] * J02);
    const float3 T1 = float3(
        u.viewmatrix[1] * J11 + u.viewmatrix[2] * J12,
        u.viewmatrix[5] * J11 + u.viewmatrix[6] * J12,
        u.viewmatrix[9] * J11 + u.viewmatrix[10] * J12);
    const float3 u0 = s_eff * (R0 * T0.x + R1 * T0.y + R2 * T0.z);
    const float3 u1 = s_eff * (R0 * T1.x + R1 * T1.y + R2 * T1.z);

    const float cov_xx_raw = dot(u0, u0);
    const float cov_xy = dot(u0, u1);
    const float cov_yy_raw = dot(u1, u1);
    const float det_raw_val = cov_xx_raw * cov_yy_raw - cov_xy * cov_xy;
    const float det_raw = max(IGS_DETERMINANT_FLOOR, det_raw_val);
    const bool det_raw_active = (det_raw_val > IGS_DETERMINANT_FLOOR);

    const float f2d = max(u.filter_2d_var, 0.0f);
    const float a = cov_xx_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float b = cov_xy;
    const float c = cov_yy_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float det = a * c - b * b;
    const float det_inv = 1.0f / det;
    const float det2_inv = det_inv * det_inv;

    // Opacity logit gradient: log(sigmoid(op_raw) * filter_3d * filter_2d) -> d/d(op_raw) = 1 - sigmoid(op_raw).
    const float sig = 1.0f / (1.0f + exp(-opacities_raw[idx]));
    const float filter_factor = (f2d > 0.0f) ? sqrt(det_raw * det_inv) : 1.0f;
    const float eff_opacity_grad = (sig * filter_3d_factor * filter_factor < IGS_MAX_ALPHA) ? dL_dopw : 0.0f;
    grad_opacities[idx] = eff_opacity_grad * (1.0f - sig);

    // Conic inverse derivative: A = c/det, B = -b/det, C = a/det.
    float dL_da = det2_inv * (-c * c * dA + b * c * dB - b * b * dC);
    float dL_db = det2_inv * (2.0f * b * c * dA - (det + 2.0f * b * b) * dB + 2.0f * a * b * dC);
    float dL_dc = det2_inv * (-b * b * dA + a * b * dB - a * a * dC);

    // 2D antialiasing filter factor derivative: d(log(sqrt(det_raw / det))) / d(a, b, c).
    if (f2d > 0.0f && eff_opacity_grad != 0.0f) {
        const float r_det_inv = det_raw_active ? (1.0f / det_raw) : 0.0f;
        dL_da += 0.5f * eff_opacity_grad * (cov_yy_raw * r_det_inv - c * det_inv);
        dL_db += eff_opacity_grad * (b * det_inv - cov_xy * r_det_inv);
        dL_dc += 0.5f * eff_opacity_grad * (cov_xx_raw * r_det_inv - a * det_inv);
    }

    // Backprop through u0, u1 -> dL_dM (column-major grad_scaled_rotation).
    const float3 dL_du0 = (2.0f * dL_da) * u0 + dL_db * u1;
    const float3 dL_du1 = (2.0f * dL_dc) * u1 + dL_db * u0;

    // grad_scaled_rotation[k] = dL_du0 * T0[k] + dL_du1 * T1[k] (k = 0..2).
    const float3 gM0 = dL_du0 * T0.x + dL_du1 * T1.x;
    const float3 gM1 = dL_du0 * T0.y + dL_du1 * T1.y;
    const float3 gM2 = dL_du0 * T0.z + dL_du1 * T1.z;

    // Exact gradient w.r.t. s_eff and chained through 3D smoothing filter + opacity compensation.
    const float3 G_r0 = float3(gM0.x, gM1.x, gM2.x) * s_eff.x;  // row 0 of dL/dR
    const float3 G_r1 = float3(gM0.y, gM1.y, gM2.y) * s_eff.y;  // row 1 of dL/dR
    const float3 G_r2 = float3(gM0.z, gM1.z, gM2.z) * s_eff.z;  // row 2 of dL/dR

    const float3 R_row0 = float3(R0.x, R1.x, R2.x);
    const float3 R_row1 = float3(R0.y, R1.y, R2.y);
    const float3 R_row2 = float3(R0.z, R1.z, R2.z);

    const float3 inv_seff_sq = 1.0f / max(s_eff * s_eff, float3(1.0e-24f));
    const float3 ratio_sq = (s3d_sq > 0.0f) ? (s_sq * inv_seff_sq) : float3(1.0f);
    const float3 c3d_grad = (s3d_sq > 0.0f) ? (eff_opacity_grad * (s3d_sq * inv_seff_sq)) : float3(0.0f);

    grad_scales_raw[i3 + 0u] = dot(R_row0, G_r0) * ratio_sq.x + c3d_grad.x;
    grad_scales_raw[i3 + 1u] = dot(R_row1, G_r1) * ratio_sq.y + c3d_grad.y;
    grad_scales_raw[i3 + 2u] = is_2dgs ? 0.0f : (dot(R_row2, G_r2) * ratio_sq.z + c3d_grad.z);

    // Exact quaternion backward matching preprocess.metal quat_to_rot_cols (verified to 1e-10).
    // R[r][c]:
    //   row 0: (1-2(y^2+z^2), 2(xy+rz),    2(xz-ry))
    //   row 1: (2(xy-rz),     1-2(x^2+z^2), 2(yz+rx))
    //   row 2: (2(xz+ry),     2(yz-rx),    1-2(x^2+y^2))
    const float tr = 2.0f * qr;
    const float3 ta = 2.0f * float3(qx, qy, qz);
    const float sym_xy = G_r0.y + G_r1.x;
    const float sym_xz = G_r0.z + G_r2.x;
    const float sym_yz = G_r1.z + G_r2.y;
    const float skw_xy = G_r0.y - G_r1.x;
    const float skw_xz = G_r2.x - G_r0.z;
    const float skw_yz = G_r1.z - G_r2.y;

    const float4 dL_dq = float4(
        ta.z * skw_xy + ta.y * skw_xz + ta.x * skw_yz,
        ta.y * sym_xy + ta.z * sym_xz + tr * skw_yz - 4.0f * qx * (G_r1.y + G_r2.z),
        ta.x * sym_xy + tr * skw_xz + ta.z * sym_yz - 4.0f * qy * (G_r0.x + G_r2.z),
        tr * skw_xy + ta.x * sym_xz + ta.y * sym_yz - 4.0f * qz * (G_r0.x + G_r1.y));

    const float g_dot_q = q_clamped ? 0.0f : dot(dL_dq, q);
    const float4 dL_dq_raw = (dL_dq - q * g_dot_q) * inv_n;
    grad_rotations[i4 + 0u] = dL_dq_raw.x;
    grad_rotations[i4 + 1u] = dL_dq_raw.y;
    grad_rotations[i4 + 2u] = dL_dq_raw.z;
    grad_rotations[i4 + 3u] = dL_dq_raw.w;

    // World position gradient from projection mean + Jacobian J + SH view direction + depth supervision.
    const float3 depth_axis = s_eff * (R0 * u.viewmatrix[2] + R1 * u.viewmatrix[6] + R2 * u.viewmatrix[10]);
    const float dL_dJ02 = dot(depth_axis, dL_du0);
    const float dL_dJ12 = dot(depth_axis, dL_du1);
    const float inv_z2 = inv_z * inv_z;

    const float gx = dL_dmx * u.focal_x;
    const float gy = dL_dmy * u.focal_y;
    const float dL_dtx = x_grad_mul * (-u.focal_x * inv_z2 * dL_dJ02) + gx * inv_z;
    const float dL_dty = y_grad_mul * (-u.focal_y * inv_z2 * dL_dJ12) + gy * inv_z;
    const float radial = cov_xx_raw * dL_da + cov_xy * dL_db + cov_yy_raw * dL_dc;
    float dL_dtz = -2.0f * inv_z * radial - (rx * dL_dtx + ry * dL_dty);
    if (u.has_depth_grad != 0u) dL_dtz += grad_depth_proj[idx];

    const float3 dL_dp_cam = float3(dL_dtx, dL_dty, dL_dtz);
    const float3 dL_dp_world = float3(
        u.viewmatrix[0] * dL_dp_cam.x + u.viewmatrix[1] * dL_dp_cam.y + u.viewmatrix[2] * dL_dp_cam.z,
        u.viewmatrix[4] * dL_dp_cam.x + u.viewmatrix[5] * dL_dp_cam.y + u.viewmatrix[6] * dL_dp_cam.z,
        u.viewmatrix[8] * dL_dp_cam.x + u.viewmatrix[9] * dL_dp_cam.y + u.viewmatrix[10] * dL_dp_cam.z);

    const float3 total_mean_grad = dL_dp_world + dL_dmean_sh;
    grad_means3D[i3 + 0u] = total_mean_grad.x;
    grad_means3D[i3 + 1u] = total_mean_grad.y;
    grad_means3D[i3 + 2u] = total_mean_grad.z;

    if (opt_pose) {
        // Exact left-multiplicative camera-frame SE(3) tangent gradients (w, v):
        //   R_v' = exp([w]_x) R_v,  t_v' = exp([w]_x) t_v + v.
        // 1) Position p_c' = exp([w]_x) p_c + v  =>  g_v += dL_dp_cam, g_w += cross(p_c, dL_dp_cam)
        // 2) Covariance m_k = s_eff[k] * (R_v * R_row_k), u0.k = dot(m_k, J_row0), u1.k = dot(m_k, J_row1)
        //    => g_w += sum_k cross(m_k, dL_dm_k)
        // 3) SH view dir c_w' = -R_v'^T t_v' = c_w - R_v^T v  =>  g_v += R_v * dL_dmean_sh
        const float3 Rv_r0 = float3(u.viewmatrix[0], u.viewmatrix[4], u.viewmatrix[8]);
        const float3 Rv_r1 = float3(u.viewmatrix[1], u.viewmatrix[5], u.viewmatrix[9]);
        const float3 Rv_r2 = float3(u.viewmatrix[2], u.viewmatrix[6], u.viewmatrix[10]);
        const float3 p_cam = float3(px, py, pz);
        const float3 m0 = s_eff.x * float3(dot(Rv_r0, R_row0), dot(Rv_r1, R_row0), dot(Rv_r2, R_row0));
        const float3 m1 = s_eff.y * float3(dot(Rv_r0, R_row1), dot(Rv_r1, R_row1), dot(Rv_r2, R_row1));
        const float3 m2 = s_eff.z * float3(dot(Rv_r0, R_row2), dot(Rv_r1, R_row2), dot(Rv_r2, R_row2));
        const float3 gm0 = float3(dL_du0.x * J00, dL_du1.x * J11, dL_du0.x * J02 + dL_du1.x * J12);
        const float3 gm1 = float3(dL_du0.y * J00, dL_du1.y * J11, dL_du0.y * J02 + dL_du1.y * J12);
        const float3 gm2 = float3(dL_du0.z * J00, dL_du1.z * J11, dL_du0.z * J02 + dL_du1.z * J12);
        const float3 g_w_cov = cross(m0, gm0) + cross(m1, gm1) + cross(m2, gm2);
        const float3 g_v_sh = float3(dot(Rv_r0, dL_dmean_sh), dot(Rv_r1, dL_dmean_sh), dot(Rv_r2, dL_dmean_sh));
        pose_gw = cross(p_cam, dL_dp_cam) + g_w_cov;
        pose_gv = dL_dp_cam + g_v_sh;
        pose_gpp = float2(dL_dmx, dL_dmy);
    }
        }
    }

    if (opt_pose) {
        const float swx = simd_sum(pose_gw.x);
        const float swy = simd_sum(pose_gw.y);
        const float swz = simd_sum(pose_gw.z);
        const float svx = simd_sum(pose_gv.x);
        const float svy = simd_sum(pose_gv.y);
        const float svz = simd_sum(pose_gv.z);
        const float scx = simd_sum(pose_gpp.x);
        const float scy = simd_sum(pose_gpp.y);
        if (lane == 0u) {
            if (swx != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[0], swx, memory_order_relaxed);
            if (swy != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[1], swy, memory_order_relaxed);
            if (swz != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[2], swz, memory_order_relaxed);
            if (svx != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[3], svx, memory_order_relaxed);
            if (svy != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[4], svy, memory_order_relaxed);
            if (svz != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[5], svz, memory_order_relaxed);
            if (scx != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[6], scx, memory_order_relaxed);
            if (scy != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[7], scy, memory_order_relaxed);
        }
    }
}

// Adds analytical normal-consistency rotation gradients from grad_normal_proj into grad_rotations
// (and optional camera SE(3) rotation gradient into grad_cam_pose[0..2]).
kernel void backward_add_normal_grad(
    device const float* rotations_raw        [[buffer(0)]],
    device const uint8_t* visible_mask       [[buffer(1)]],
    device const uint8_t* normal_meta        [[buffer(2)]],
    device const float* grad_normal_proj     [[buffer(3)]],
    device float* grad_rotations             [[buffer(4)]],
    device atomic<float>* grad_cam_pose      [[buffer(5)]],
    constant BackwardPreprocessUniforms& u   [[buffer(6)]],
    uint idx                                 [[thread_position_in_grid]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const bool opt_pose = ((u.flags & 4u) != 0u);
    float3 pose_gw = float3(0.0f);

    if (idx < u.num_gaussians && visible_mask[idx] != 0u) {
        const uint64_t n3 = uint64_t(idx) * 3u;
        const uint64_t i4 = uint64_t(idx) * 4u;
        const float3 g_ncam = float3(grad_normal_proj[n3], grad_normal_proj[n3 + 1u], grad_normal_proj[n3 + 2u]);
        if (g_ncam.x != 0.0f || g_ncam.y != 0.0f || g_ncam.z != 0.0f) {
            const uint8_t meta = normal_meta[idx];
            const uint32_t axis = meta & 3u;
            const float s_flip = (meta & 4u) ? -1.0f : 1.0f;

            // Backprop through W2C_rot (viewmatrix is W2C^T row-major).
            const float3 g_nw = s_flip * float3(
                u.viewmatrix[0] * g_ncam.x + u.viewmatrix[1] * g_ncam.y + u.viewmatrix[2] * g_ncam.z,
                u.viewmatrix[4] * g_ncam.x + u.viewmatrix[5] * g_ncam.y + u.viewmatrix[6] * g_ncam.z,
                u.viewmatrix[8] * g_ncam.x + u.viewmatrix[9] * g_ncam.y + u.viewmatrix[10] * g_ncam.z);

            float3 G_r0 = float3(0.0f), G_r1 = float3(0.0f), G_r2 = float3(0.0f);
            if (axis == 0u)      { G_r0 = g_nw; }
            else if (axis == 1u) { G_r1 = g_nw; }
            else                 { G_r2 = g_nw; }

            const float4 q_raw = float4(rotations_raw[i4], rotations_raw[i4 + 1u], rotations_raw[i4 + 2u], rotations_raw[i4 + 3u]);
            const float n2 = dot(q_raw, q_raw);
            const bool q_clamped = (n2 < 1.0e-24f);
            const float inv_n = rsqrt(max(n2, 1.0e-24f));
            const float4 q = q_raw * inv_n;
            const float qr = q.x, qx = q.y, qy = q.z, qz = q.w;
            const float tr = 2.0f * qr;
            const float3 ta = 2.0f * float3(qx, qy, qz);
            const float sym_xy = G_r0.y + G_r1.x;
            const float sym_xz = G_r0.z + G_r2.x;
            const float sym_yz = G_r1.z + G_r2.y;
            const float skw_xy = G_r0.y - G_r1.x;
            const float skw_xz = G_r2.x - G_r0.z;
            const float skw_yz = G_r1.z - G_r2.y;

            const float4 dL_dq = float4(
                ta.z * skw_xy + ta.y * skw_xz + ta.x * skw_yz,
                ta.y * sym_xy + ta.z * sym_xz + tr * skw_yz - 4.0f * qx * (G_r1.y + G_r2.z),
                ta.x * sym_xy + tr * skw_xz + ta.z * sym_yz - 4.0f * qy * (G_r0.x + G_r2.z),
                tr * skw_xy + ta.x * sym_xz + ta.y * sym_yz - 4.0f * qz * (G_r0.x + G_r1.y));
            const float g_dot_q = q_clamped ? 0.0f : dot(dL_dq, q);
            const float4 dL_dq_raw = (dL_dq - q * g_dot_q) * inv_n;
            grad_rotations[i4 + 0u] += dL_dq_raw.x;
            grad_rotations[i4 + 1u] += dL_dq_raw.y;
            grad_rotations[i4 + 2u] += dL_dq_raw.z;
            grad_rotations[i4 + 3u] += dL_dq_raw.w;

            if (opt_pose) {
                const float3 R0 = float3(1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - qr * qz), 2.0f * (qx * qz + qr * qy));
                const float3 R1 = float3(2.0f * (qx * qy + qr * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - qr * qx));
                const float3 R2 = float3(2.0f * (qx * qz - qr * qy), 2.0f * (qy * qz + qr * qx), 1.0f - 2.0f * (qx * qx + qy * qy));
                const float3 n_world = s_flip * ((axis == 0u) ? float3(R0.x, R1.x, R2.x)
                                               : ((axis == 1u) ? float3(R0.y, R1.y, R2.y)
                                                               : float3(R0.z, R1.z, R2.z)));
                const float3 n_cam = float3(
                    u.viewmatrix[0] * n_world.x + u.viewmatrix[4] * n_world.y + u.viewmatrix[8] * n_world.z,
                    u.viewmatrix[1] * n_world.x + u.viewmatrix[5] * n_world.y + u.viewmatrix[9] * n_world.z,
                    u.viewmatrix[2] * n_world.x + u.viewmatrix[6] * n_world.y + u.viewmatrix[10] * n_world.z);
                pose_gw = cross(n_cam, g_ncam);
            }
        }
    }

    if (opt_pose) {
        const float swx = simd_sum(pose_gw.x);
        const float swy = simd_sum(pose_gw.y);
        const float swz = simd_sum(pose_gw.z);
        if (lane == 0u) {
            if (swx != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[0], swx, memory_order_relaxed);
            if (swy != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[1], swy, memory_order_relaxed);
            if (swz != 0.0f) atomic_fetch_add_explicit(&grad_cam_pose[2], swz, memory_order_relaxed);
        }
    }
}
