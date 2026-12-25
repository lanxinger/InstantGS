#include "shader_types.h"
#include "tile_walk.metal.h"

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

inline float3 sh_rest_coeff_quantized(device const int8_t* sh_rest, uint32_t idx, int c)
{
    const uint64_t block_first = (uint64_t(idx) / IGS_SH_BLOCK_GAUSSIANS) * IGS_SH_BLOCK_GAUSSIANS;
    const uint64_t base = block_first * uint64_t(IGS_SH_REST_ROWS);
    const uint64_t exp_base = base + uint64_t(IGS_SH_REST_VALUES) * IGS_SH_BLOCK_GAUSSIANS + uint64_t(c) * 4u;
    const uint64_t coeff_base = base + uint64_t(c * 3) * IGS_SH_BLOCK_GAUSSIANS;
    const uint32_t lane = idx & (IGS_SH_BLOCK_GAUSSIANS - 1u);

    const int er = int(sh_rest[exp_base + 0u]);
    const int eg = int(sh_rest[exp_base + 1u]);
    const int eb = int(sh_rest[exp_base + 2u]);

    const float sr = as_type<float>((127 + er) << 23);
    const float sg = as_type<float>((127 + eg) << 23);
    const float sb = as_type<float>((127 + eb) << 23);

    const float vr = float(sh_rest[coeff_base + lane * 2u]);
    const float vg = float(sh_rest[coeff_base + lane * 2u + 1u]);
    const float vb = float(sh_rest[coeff_base + uint64_t(IGS_SH_BLUE_OFFSET) + lane]);
    return float3(vr * sr, vg * sg, vb * sb);
}

inline float3 sh_rest_coeff_float(device const float* sh_rest_f, uint32_t idx, int c)
{
    // Layout [P, 3, 15] matching PLY f_rest_0..44.
    const uint64_t base = uint64_t(idx) * uint64_t(IGS_SH_REST_VALUES);
    return float3(
        sh_rest_f[base + uint64_t(c)],
        sh_rest_f[base + uint64_t(IGS_SH_REST_COEFFS + c)],
        sh_rest_f[base + uint64_t(2 * IGS_SH_REST_COEFFS + c)]);
}

inline float3 load_sh_rest(
    device const int8_t* sh_rest_q,
    device const float* sh_rest_f,
    bool is_float,
    uint32_t idx,
    int c)
{
    return is_float ? sh_rest_coeff_float(sh_rest_f, idx, c)
                    : sh_rest_coeff_quantized(sh_rest_q, idx, c);
}

inline float3 compute_sh_color_dc(
    float3 dc0, uint32_t idx, uint32_t deg, float3 pos, float3 campos,
    device const int8_t* sh_rest_q,
    device const float* sh_rest_f,
    bool is_float)
{
    float3 result = SH_C0 * dc0;
    if (deg > 0u) {
        const float3 d = normalize(pos - campos);
        const float x = d.x, y = d.y, z = d.z;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;

        result += SH_C1 * (
            -y * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 0)
            + z * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 1)
            - x * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 2));
        if (deg > 1u) {
            result += SH_C2[0] * xy * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 3)
                    + SH_C2[1] * yz * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 4)
                    + SH_C2[2] * (2.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 5)
                    + SH_C2[3] * xz * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 6)
                    + SH_C2[4] * (xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 7);
            if (deg > 2u) {
                result += SH_C3[0] * y * (3.0f * xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 8)
                        + SH_C3[1] * xy * z * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 9)
                        + SH_C3[2] * y * (4.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 10)
                        + SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 11)
                        + SH_C3[4] * x * (4.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 12)
                        + SH_C3[5] * z * (xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 13)
                        + SH_C3[6] * x * (xx - 3.0f * yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 14);
            }
        }
    }
    return max(result + 0.5f, 0.0f);
}

inline float3 compute_sh_color(
    uint32_t idx, uint32_t deg, float3 pos, float3 campos,
    device const float* dc,
    device const int8_t* sh_rest_q,
    device const float* sh_rest_f,
    bool is_float)
{
    return compute_sh_color_dc(
        float3(dc[idx * 3u], dc[idx * 3u + 1u], dc[idx * 3u + 2u]),
        idx, deg, pos, campos, sh_rest_q, sh_rest_f, is_float);
}

inline void quat_to_rot_cols(float4 q, thread float3& c0, thread float3& c1, thread float3& c2)
{
    const float n2 = dot(q, q);
    const float inv_n = rsqrt(max(n2, 1.0e-24f));
    q *= inv_n;
    const float r = q.x, x = q.y, y = q.z, z = q.w;
    // Matches instantgs/common/gaussian.cuh quatToRotation (column-major mat3).
    c0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - r * z), 2.0f * (x * z + r * y));
    c1 = float3(2.0f * (x * y + r * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - r * x));
    c2 = float3(2.0f * (x * z - r * y), 2.0f * (y * z + r * x), 1.0f - 2.0f * (x * x + y * y));
}

kernel void compute_3d_smoothing_filter(
    device const float* means3D              [[buffer(0)]],
    device const MipCameraInfo* cameras      [[buffer(1)]],
    device float* filter_3d_var              [[buffer(2)]],
    constant MipFilter3DUniforms& u          [[buffer(3)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    const float3 p_orig = float3(means3D[idx * 3u], means3D[idx * 3u + 1u], means3D[idx * 3u + 2u]);

    bool visible = false;
    float min_pixel_size = 1.0e30f;
    float min_fallback = 1.0e30f;
    for (uint32_t k = 0; k < u.num_cameras; ++k) {
        const MipCameraInfo cam = cameras[k];
        const float pz = cam.viewmatrix[2] * p_orig.x + cam.viewmatrix[6] * p_orig.y + cam.viewmatrix[10] * p_orig.z + cam.viewmatrix[14];
        const float max_f = max(cam.focal_x, cam.focal_y);
        const float3 cp = float3(cam.cam_pos[0], cam.cam_pos[1], cam.cam_pos[2]);
        const float fallback_d = max(length(p_orig - cp), IGS_NEAR_PLANE);
        min_fallback = min(min_fallback, fallback_d / max(max_f, 1.0e-5f));
        if (!(pz > IGS_NEAR_PLANE)) continue;
        const float px = cam.viewmatrix[0] * p_orig.x + cam.viewmatrix[4] * p_orig.y + cam.viewmatrix[8] * p_orig.z + cam.viewmatrix[12];
        const float py = cam.viewmatrix[1] * p_orig.x + cam.viewmatrix[5] * p_orig.y + cam.viewmatrix[9] * p_orig.z + cam.viewmatrix[13];
        const float inv_z = 1.0f / pz;
        if (fabs(px * inv_z) <= 1.15f * cam.tan_fovx && fabs(py * inv_z) <= 1.15f * cam.tan_fovy) {
            min_pixel_size = min(min_pixel_size, pz / max(max_f, 1.0e-5f));
            visible = true;
        }
    }
    const float pix_sz = visible ? min_pixel_size : (u.num_cameras > 0u ? min_fallback : 0.0f);
    filter_3d_var[idx] = u.filter_size * pix_sz * pix_sz;
}

kernel void preprocess_gaussians(
    device const float* means3D              [[buffer(0)]],
    device const float* scales_raw           [[buffer(1)]],
    device const float* rotations_raw        [[buffer(2)]],
    device const float* opacities_raw        [[buffer(3)]],
    device const float* sh_dc                [[buffer(4)]],
    device const int8_t* sh_rest_q           [[buffer(5)]],
    device const float* sh_rest_f            [[buffer(6)]],
    device Mean2DConicOpacity* projected     [[buffer(7)]],
    device RGBOpacity* rgb_opacity           [[buffer(8)]],
    device uint32_t* tiles_touched           [[buffer(9)]],
    device const float* filter_3d_var        [[buffer(10)]],
    device const float* opacity_linear       [[buffer(11)]],
    constant PreprocessUniforms& u           [[buffer(12)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    tiles_touched[idx] = 0u;

    const float3 p_orig = float3(means3D[idx * 3u], means3D[idx * 3u + 1u], means3D[idx * 3u + 2u]);

    // world_view_transform is W2C^T stored row-major (same convention as InstantGS math.cuh).
    const float pz = u.viewmatrix[2] * p_orig.x + u.viewmatrix[6] * p_orig.y + u.viewmatrix[10] * p_orig.z + u.viewmatrix[14];
    if (!(pz > IGS_NEAR_PLANE)) return;
    const float px = u.viewmatrix[0] * p_orig.x + u.viewmatrix[4] * p_orig.y + u.viewmatrix[8] * p_orig.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p_orig.x + u.viewmatrix[5] * p_orig.y + u.viewmatrix[9] * p_orig.z + u.viewmatrix[13];

    const float inv_z = 1.0f / pz;
    const float2 point_image = float2(
        fma(u.focal_x * px, inv_z, u.image_centre_x + u.jitter_x),
        fma(u.focal_y * py, inv_z, u.image_centre_y + u.jitter_y));

    const float3 s_raw = float3(
        exp(scales_raw[idx * 3u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 1u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 2u]) * u.scale_modifier);
    const float s3d_sq = (u.has_filter_3d != 0u) ? max(filter_3d_var[idx], 0.0f) : 0.0f;
    float3 s_eff = (s3d_sq > 0.0f) ? sqrt(s_raw * s_raw + s3d_sq) : s_raw;
    float filter_3d_factor = (s3d_sq > 0.0f)
        ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y) * (s_raw.z / s_eff.z))
        : 1.0f;
    if ((u.is_2dgs & 1u) != 0u) {
        s_eff.z = 0.0f;
        filter_3d_factor = (s3d_sq > 0.0f) ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y)) : 1.0f;
    }

    const float4 q = float4(
        rotations_raw[idx * 4u],
        rotations_raw[idx * 4u + 1u],
        rotations_raw[idx * 4u + 2u],
        rotations_raw[idx * 4u + 3u]);
    float3 R0, R1, R2;
    quat_to_rot_cols(q, R0, R1, R2);

    // Clamp perspective ratios for Jacobian stability (kFrustumGuard = 1.3f).
    const float rx = clamp(px * inv_z, -u.limx, u.limx);
    const float ry = clamp(py * inv_z, -u.limy, u.limy);
    const float tx = rx * pz;
    const float ty = ry * pz;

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
    const float det_unfiltered = max(IGS_DETERMINANT_FLOOR, cov_xx_raw * cov_yy_raw - cov_xy * cov_xy);

    const float f2d = max(u.filter_2d_var, 0.0f);
    const float cov_xx = cov_xx_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float cov_yy = cov_yy_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > 0.0f) || !isfinite(det)) return;

    const float det_inv = 1.0f / det;
    const float conic_scale = -IGS_CONIC_LOG2_SCALE;  // positive: +0.5 * log2(e)
    const float3 con = float3(
        conic_scale * (cov_yy * det_inv),
        conic_scale * (-cov_xy * det_inv),
        conic_scale * (cov_xx * det_inv));

    const bool has_over_unity = ((u.is_2dgs & 2u) != 0u);
    const float base_op = has_over_unity ? opacity_linear[idx] : (1.0f / (1.0f + exp(-opacities_raw[idx])));
    if (u.min_opacity_cutoff > 0.0f && base_op < u.min_opacity_cutoff) return;
    if (u.max_scale_cutoff > 0.0f && max(s_eff.x, max(s_eff.y, s_eff.z)) > u.max_scale_cutoff) return;
    const float filter_factor = (f2d > 0.0f) ? sqrt(det_unfiltered * det_inv) : 1.0f;
    const float opacity = base_op * filter_3d_factor * filter_factor;
    if (!(opacity >= (1.0f / IGS_INV_MIN_ALPHA))) return;

    const float2 last_pixel = float2(u.last_pixel_x, u.last_pixel_y);
    const TileWalkGeometry geom = igs_prepare_tile_walk(
        point_image, con, min(opacity, IGS_MAX_ALPHA), u.grid_x, u.grid_y, u.compact_box_mult, last_pixel);
    if (!geom.valid) return;

    const uint32_t touched = igs_count_tiles(geom, con, point_image);
    if (touched == 0u) return;

    Mean2DConicOpacity out_geom;
    out_geom.x = point_image.x;
    out_geom.y = point_image.y;
    out_geom.conic_a = con.x;
    out_geom.conic_b = con.y;
    out_geom.conic_c = con.z;
    out_geom.opacity = opacity;
    out_geom.depth = pz;
    out_geom.filter_factor = filter_factor;
    projected[idx] = out_geom;

    const float3 campos = float3(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
    const float3 color = compute_sh_color(
        idx, u.sh_degree, p_orig, campos, sh_dc, sh_rest_q, sh_rest_f, u.sh_rest_is_float != 0u);

    RGBOpacity out_rgb;
    out_rgb.r = color.x;
    out_rgb.g = color.y;
    out_rgb.b = color.z;
    if (has_over_unity && opacity > 1.0f) {
        // SOG v3 §3.6 opaque-core radius u0 for cutoff c = 3.0 (encoded positive; normal splats have log2 < 0).
        const float t = clamp(opacity - 1.0f, 0.0f, 0.5625f);
        const float u0 = max(1.0e-4f, sqrt(0.5094726f * 0.5094726f + 0.5398832f * t) - 0.5094726f);
        out_rgb.opacity_exp = u0;
    } else {
        out_rgb.opacity_exp = log2(min(opacity, IGS_MAX_ALPHA));
    }
    rgb_opacity[idx] = out_rgb;

    tiles_touched[idx] = touched;
}

// Wave 10: Compact FP16 inference preprocess kernel (FP32 means3D + 24 B CompactGaussianHalf).
kernel void preprocess_gaussians_compact(
    device const float* means3D               [[buffer(0)]],
    device const CompactGaussianHalf* compact [[buffer(1)]],
    device const int8_t* sh_rest_q            [[buffer(2)]],
    device const float* sh_rest_f             [[buffer(3)]],
    device Mean2DConicOpacity* projected      [[buffer(4)]],
    device RGBOpacity* rgb_opacity            [[buffer(5)]],
    device uint32_t* tiles_touched            [[buffer(6)]],
    device const float* filter_3d_var         [[buffer(7)]],
    constant PreprocessUniforms& u            [[buffer(8)]],
    uint idx                                  [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    tiles_touched[idx] = 0u;

    const float3 p_orig = float3(means3D[idx * 3u], means3D[idx * 3u + 1u], means3D[idx * 3u + 2u]);
    const float pz = u.viewmatrix[2] * p_orig.x + u.viewmatrix[6] * p_orig.y + u.viewmatrix[10] * p_orig.z + u.viewmatrix[14];
    if (!(pz > IGS_NEAR_PLANE)) return;
    const float px = u.viewmatrix[0] * p_orig.x + u.viewmatrix[4] * p_orig.y + u.viewmatrix[8] * p_orig.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p_orig.x + u.viewmatrix[5] * p_orig.y + u.viewmatrix[9] * p_orig.z + u.viewmatrix[13];

    const float inv_z = 1.0f / pz;
    const float2 point_image = float2(
        fma(u.focal_x * px, inv_z, u.image_centre_x + u.jitter_x),
        fma(u.focal_y * py, inv_z, u.image_centre_y + u.jitter_y));

    const CompactGaussianHalf cg = compact[idx];
    const float3 s_raw = float3(
        exp(float(cg.scale_x)) * u.scale_modifier,
        exp(float(cg.scale_y)) * u.scale_modifier,
        exp(float(cg.scale_z)) * u.scale_modifier);
    const float s3d_sq = (u.has_filter_3d != 0u) ? max(filter_3d_var[idx], 0.0f) : 0.0f;
    float3 s_eff = (s3d_sq > 0.0f) ? sqrt(s_raw * s_raw + s3d_sq) : s_raw;
    float filter_3d_factor = (s3d_sq > 0.0f)
        ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y) * (s_raw.z / s_eff.z))
        : 1.0f;
    if ((u.is_2dgs & 1u) != 0u) {
        s_eff.z = 0.0f;
        filter_3d_factor = (s3d_sq > 0.0f) ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y)) : 1.0f;
    }

    const float4 q = float4(float(cg.rot_w), float(cg.rot_x), float(cg.rot_y), float(cg.rot_z));
    float3 R0, R1, R2;
    quat_to_rot_cols(q, R0, R1, R2);

    const float rx = clamp(px * inv_z, -u.limx, u.limx);
    const float ry = clamp(py * inv_z, -u.limy, u.limy);
    const float tx = rx * pz;
    const float ty = ry * pz;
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
    const float det_unfiltered = max(IGS_DETERMINANT_FLOOR, cov_xx_raw * cov_yy_raw - cov_xy * cov_xy);

    const float f2d = max(u.filter_2d_var, 0.0f);
    const float cov_xx = cov_xx_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float cov_yy = cov_yy_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > 0.0f) || !isfinite(det)) return;

    const float det_inv = 1.0f / det;
    const float conic_scale = -IGS_CONIC_LOG2_SCALE;
    const float3 con = float3(
        conic_scale * (cov_yy * det_inv),
        conic_scale * (-cov_xy * det_inv),
        conic_scale * (cov_xx * det_inv));

    const bool has_over_unity = ((u.is_2dgs & 2u) != 0u);
    const float base_op = float(cg.opacity_lin);
    if (u.min_opacity_cutoff > 0.0f && base_op < u.min_opacity_cutoff) return;
    if (u.max_scale_cutoff > 0.0f && max(s_eff.x, max(s_eff.y, s_eff.z)) > u.max_scale_cutoff) return;
    const float filter_factor = (f2d > 0.0f) ? sqrt(det_unfiltered * det_inv) : 1.0f;
    const float opacity = base_op * filter_3d_factor * filter_factor;
    if (!(opacity >= (1.0f / IGS_INV_MIN_ALPHA))) return;

    const float2 last_pixel = float2(u.last_pixel_x, u.last_pixel_y);
    const TileWalkGeometry geom = igs_prepare_tile_walk(
        point_image, con, min(opacity, IGS_MAX_ALPHA), u.grid_x, u.grid_y, u.compact_box_mult, last_pixel);
    if (!geom.valid) return;
    const uint32_t touched = igs_count_tiles(geom, con, point_image);
    if (touched == 0u) return;

    Mean2DConicOpacity out_geom;
    out_geom.x = point_image.x;
    out_geom.y = point_image.y;
    out_geom.conic_a = con.x;
    out_geom.conic_b = con.y;
    out_geom.conic_c = con.z;
    out_geom.opacity = opacity;
    out_geom.depth = pz;
    out_geom.filter_factor = filter_factor;
    projected[idx] = out_geom;

    const float3 campos = float3(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
    const float3 color = compute_sh_color_dc(
        float3(float(cg.dc_r), float(cg.dc_g), float(cg.dc_b)),
        idx, u.sh_degree, p_orig, campos, sh_rest_q, sh_rest_f, u.sh_rest_is_float != 0u);

    RGBOpacity out_rgb;
    out_rgb.r = color.x;
    out_rgb.g = color.y;
    out_rgb.b = color.z;
    if (has_over_unity && opacity > 1.0f) {
        const float t = clamp(opacity - 1.0f, 0.0f, 0.5625f);
        const float u0 = max(1.0e-4f, sqrt(0.5094726f * 0.5094726f + 0.5398832f * t) - 0.5094726f);
        out_rgb.opacity_exp = u0;
    } else {
        out_rgb.opacity_exp = log2(min(opacity, IGS_MAX_ALPHA));
    }
    rgb_opacity[idx] = out_rgb;
    tiles_touched[idx] = touched;
}

// Training-mode preprocess kernel: additionally records per-Gaussian visibility and SH clamp flags.
kernel void preprocess_gaussians_training(
    device const float* means3D              [[buffer(0)]],
    device const float* scales_raw           [[buffer(1)]],
    device const float* rotations_raw        [[buffer(2)]],
    device const float* opacities_raw        [[buffer(3)]],
    device const float* sh_dc                [[buffer(4)]],
    device const int8_t* sh_rest_q           [[buffer(5)]],
    device const float* sh_rest_f            [[buffer(6)]],
    device Mean2DConicOpacity* projected     [[buffer(7)]],
    device RGBOpacity* rgb_opacity           [[buffer(8)]],
    device uint32_t* tiles_touched           [[buffer(9)]],
    device uint8_t* clamped_mask             [[buffer(10)]],
    device uint8_t* visible_mask             [[buffer(11)]],
    device const float* filter_3d_var        [[buffer(12)]],
    constant PreprocessUniforms& u           [[buffer(13)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    tiles_touched[idx] = 0u;
    clamped_mask[idx] = 0u;
    visible_mask[idx] = 0u;

    const float3 p_orig = float3(means3D[idx * 3u], means3D[idx * 3u + 1u], means3D[idx * 3u + 2u]);
    const float pz = u.viewmatrix[2] * p_orig.x + u.viewmatrix[6] * p_orig.y + u.viewmatrix[10] * p_orig.z + u.viewmatrix[14];
    if (!(pz > IGS_NEAR_PLANE)) return;
    const float px = u.viewmatrix[0] * p_orig.x + u.viewmatrix[4] * p_orig.y + u.viewmatrix[8] * p_orig.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p_orig.x + u.viewmatrix[5] * p_orig.y + u.viewmatrix[9] * p_orig.z + u.viewmatrix[13];

    const float inv_z = 1.0f / pz;
    const float2 point_image = float2(
        fma(u.focal_x * px, inv_z, u.image_centre_x + u.jitter_x),
        fma(u.focal_y * py, inv_z, u.image_centre_y + u.jitter_y));

    const float3 s_raw = float3(
        exp(scales_raw[idx * 3u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 1u]) * u.scale_modifier,
        exp(scales_raw[idx * 3u + 2u]) * u.scale_modifier);
    const float s3d_sq = (u.has_filter_3d != 0u) ? max(filter_3d_var[idx], 0.0f) : 0.0f;
    float3 s_eff = (s3d_sq > 0.0f) ? sqrt(s_raw * s_raw + s3d_sq) : s_raw;
    float filter_3d_factor = (s3d_sq > 0.0f)
        ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y) * (s_raw.z / s_eff.z))
        : 1.0f;
    if ((u.is_2dgs & 1u) != 0u) {
        s_eff.z = 0.0f;
        filter_3d_factor = (s3d_sq > 0.0f) ? ((s_raw.x / s_eff.x) * (s_raw.y / s_eff.y)) : 1.0f;
    }

    const float4 q = float4(
        rotations_raw[idx * 4u],
        rotations_raw[idx * 4u + 1u],
        rotations_raw[idx * 4u + 2u],
        rotations_raw[idx * 4u + 3u]);
    float3 R0, R1, R2;
    quat_to_rot_cols(q, R0, R1, R2);

    const float rx = clamp(px * inv_z, -u.limx, u.limx);
    const float ry = clamp(py * inv_z, -u.limy, u.limy);
    const float tx = rx * pz;
    const float ty = ry * pz;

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
    const float det_unfiltered = max(IGS_DETERMINANT_FLOOR, cov_xx_raw * cov_yy_raw - cov_xy * cov_xy);

    const float f2d = max(u.filter_2d_var, 0.0f);
    const float cov_xx = cov_xx_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float cov_yy = cov_yy_raw + (f2d > 0.0f ? f2d : 1.0e-6f);
    const float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (!(det > 0.0f) || !isfinite(det)) return;

    const float det_inv = 1.0f / det;
    const float conic_scale = -IGS_CONIC_LOG2_SCALE;
    const float3 con = float3(
        conic_scale * (cov_yy * det_inv),
        conic_scale * (-cov_xy * det_inv),
        conic_scale * (cov_xx * det_inv));

    const float sigmoid_op = 1.0f / (1.0f + exp(-opacities_raw[idx]));
    const float filter_factor = (f2d > 0.0f) ? sqrt(det_unfiltered * det_inv) : 1.0f;
    const float opacity = sigmoid_op * filter_3d_factor * filter_factor;
    if (!(opacity >= (1.0f / IGS_INV_MIN_ALPHA))) return;

    const float2 last_pixel = float2(u.last_pixel_x, u.last_pixel_y);
    const TileWalkGeometry geom = igs_prepare_tile_walk(
        point_image, con, opacity, u.grid_x, u.grid_y, u.compact_box_mult, last_pixel);
    if (!geom.valid) return;

    const uint32_t touched = igs_count_tiles(geom, con, point_image);
    if (touched == 0u) return;

    Mean2DConicOpacity out_geom;
    out_geom.x = point_image.x;
    out_geom.y = point_image.y;
    out_geom.conic_a = con.x;
    out_geom.conic_b = con.y;
    out_geom.conic_c = con.z;
    out_geom.opacity = opacity;
    out_geom.depth = pz;
    out_geom.filter_factor = filter_factor;
    projected[idx] = out_geom;

    const float3 campos = float3(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
    const bool is_float = u.sh_rest_is_float != 0u;
    float3 raw_color = SH_C0 * float3(sh_dc[idx * 3u], sh_dc[idx * 3u + 1u], sh_dc[idx * 3u + 2u]);
    if (u.sh_degree > 0u) {
        const float3 d = normalize(p_orig - campos);
        const float x = d.x, y = d.y, z = d.z;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;
        raw_color += SH_C1 * (
            -y * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 0)
            + z * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 1)
            - x * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 2));
        if (u.sh_degree > 1u) {
            raw_color += SH_C2[0] * xy * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 3)
                       + SH_C2[1] * yz * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 4)
                       + SH_C2[2] * (2.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 5)
                       + SH_C2[3] * xz * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 6)
                       + SH_C2[4] * (xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 7);
            if (u.sh_degree > 2u) {
                raw_color += SH_C3[0] * y * (3.0f * xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 8)
                           + SH_C3[1] * xy * z * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 9)
                           + SH_C3[2] * y * (4.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 10)
                           + SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 11)
                           + SH_C3[4] * x * (4.0f * zz - xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 12)
                           + SH_C3[5] * z * (xx - yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 13)
                           + SH_C3[6] * x * (xx - 3.0f * yy) * load_sh_rest(sh_rest_q, sh_rest_f, is_float, idx, 14);
            }
        }
    }
    raw_color += 0.5f;
    const uint8_t cm = (raw_color.x < 0.0f ? 1u : 0u)
                     | (raw_color.y < 0.0f ? 2u : 0u)
                     | (raw_color.z < 0.0f ? 4u : 0u);
    clamped_mask[idx] = cm;
    const float3 color = max(raw_color, 0.0f);

    RGBOpacity out_rgb;
    out_rgb.r = color.x;
    out_rgb.g = color.y;
    out_rgb.b = color.z;
    out_rgb.opacity_exp = log2(min(opacity, IGS_MAX_ALPHA));
    rgb_opacity[idx] = out_rgb;

    tiles_touched[idx] = touched;
    visible_mask[idx] = 1u;
}

// Analytical camera-space unit normals for visible Gaussians (row axis of R matching covariance projection).
kernel void compute_projected_normals(
    device const float* means3D              [[buffer(0)]],
    device const float* scales_raw           [[buffer(1)]],
    device const float* rotations_raw        [[buffer(2)]],
    device const uint8_t* visible_mask       [[buffer(3)]],
    device float* proj_normals               [[buffer(4)]],
    device uint8_t* normal_meta              [[buffer(5)]],
    constant PreprocessUniforms& u           [[buffer(6)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (idx >= u.num_gaussians) return;
    const uint64_t n3 = uint64_t(idx) * 3u;
    if (visible_mask[idx] == 0u) {
        proj_normals[n3] = 0.0f; proj_normals[n3 + 1u] = 0.0f; proj_normals[n3 + 2u] = -1.0f;
        normal_meta[idx] = 2u;
        return;
    }

    uint32_t axis = 2u;
    if ((u.is_2dgs & 1u) == 0u) {
        const float sx = scales_raw[n3 + 0u];
        const float sy = scales_raw[n3 + 1u];
        const float sz = scales_raw[n3 + 2u];
        axis = (sx <= sy && sx <= sz) ? 0u : ((sy <= sz) ? 1u : 2u);
    }

    const uint64_t i4 = uint64_t(idx) * 4u;
    const float4 q = float4(rotations_raw[i4], rotations_raw[i4 + 1u], rotations_raw[i4 + 2u], rotations_raw[i4 + 3u]);
    float3 R0, R1, R2;
    quat_to_rot_cols(q, R0, R1, R2);
    const float3 n_world = (axis == 0u) ? float3(R0.x, R1.x, R2.x)
                         : ((axis == 1u) ? float3(R0.y, R1.y, R2.y)
                                         : float3(R0.z, R1.z, R2.z));

    // Camera-space normal: W2C_rot * n_world (viewmatrix is W2C^T row-major).
    float3 n_cam = float3(
        u.viewmatrix[0] * n_world.x + u.viewmatrix[4] * n_world.y + u.viewmatrix[8] * n_world.z,
        u.viewmatrix[1] * n_world.x + u.viewmatrix[5] * n_world.y + u.viewmatrix[9] * n_world.z,
        u.viewmatrix[2] * n_world.x + u.viewmatrix[6] * n_world.y + u.viewmatrix[10] * n_world.z);

    // Camera-space position to flip normal so it always faces the camera (dot(n_cam, p_cam) <= 0).
    const float3 p_orig = float3(means3D[n3], means3D[n3 + 1u], means3D[n3 + 2u]);
    const float3 p_cam = float3(
        u.viewmatrix[0] * p_orig.x + u.viewmatrix[4] * p_orig.y + u.viewmatrix[8] * p_orig.z + u.viewmatrix[12],
        u.viewmatrix[1] * p_orig.x + u.viewmatrix[5] * p_orig.y + u.viewmatrix[9] * p_orig.z + u.viewmatrix[13],
        u.viewmatrix[2] * p_orig.x + u.viewmatrix[6] * p_orig.y + u.viewmatrix[10] * p_orig.z + u.viewmatrix[14]);
    const bool flip = (dot(n_cam, p_cam) > 0.0f);
    if (flip) n_cam = -n_cam;

    proj_normals[n3 + 0u] = n_cam.x;
    proj_normals[n3 + 1u] = n_cam.y;
    proj_normals[n3 + 2u] = n_cam.z;
    normal_meta[idx] = uint8_t(axis | (flip ? 4u : 0u));
}

// Standalone helper kernel for verifying quantized sh_rest decoding on GPU vs CPU.
kernel void decode_sh_rest_test(
    device const int8_t* sh_rest_q           [[buffer(0)]],
    device float* out_rgb                    [[buffer(1)]],
    constant uint32_t& num_gaussians         [[buffer(2)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (idx >= num_gaussians) return;
    for (int c = 0; c < IGS_SH_REST_COEFFS; ++c) {
        const float3 v = sh_rest_coeff_quantized(sh_rest_q, idx, c);
        const uint64_t o = (uint64_t(idx) * uint64_t(IGS_SH_REST_COEFFS) + uint64_t(c)) * 3u;
        out_rgb[o + 0u] = v.x;
        out_rgb[o + 1u] = v.y;
        out_rgb[o + 2u] = v.z;
    }
}
