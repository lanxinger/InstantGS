#include "shader_types.h"

kernel void adam_step_fp32(
    device float* param         [[buffer(0)]],
    device const float* grad    [[buffer(1)]],
    device float* m             [[buffer(2)]],
    device float* v             [[buffer(3)]],
    constant AdamUniforms& u    [[buffer(4)]],
    uint i                      [[thread_position_in_grid]])
{
    if (i >= u.count) return;
    const float g = grad[i];
    if (!isfinite(g)) return;
    const float p = param[i];

    const float m_new = u.beta1 * m[i] + (1.0f - u.beta1) * g;
    const float v_new = u.beta2 * v[i] + (1.0f - u.beta2) * (g * g);
    m[i] = m_new;
    v[i] = v_new;

    const float m_hat = m_new * u.inv_bc1;
    const float denom = sqrt(v_new) * u.inv_bc2_sqrt + u.eps;
    float p_new = p - u.lr * (m_hat / denom);

    if (u.scale_reg != 0.0f) {
        const float pen = clamp((u.scale_reg * exp(p)) / denom, -10.0f, 10.0f);
        p_new -= u.lr * pen;
    }
    param[i] = p_new;
}

// Wave 17: EMA moving average over log-scales (xyz) and opacity logit (w) during final quarter.
kernel void ema_update_scales_opacity(
    device const float* scales_raw  [[buffer(0)]],
    device const float* opacities   [[buffer(1)]],
    device float4* ema_buf          [[buffer(2)]],
    constant EmaUniforms& u         [[buffer(3)]],
    uint idx                        [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const uint64_t i3 = uint64_t(idx) * 3u;
    const float4 cur = float4(scales_raw[i3], scales_raw[i3 + 1u], scales_raw[i3 + 2u], opacities[idx]);
    ema_buf[idx] = (u.init_mode != 0u) ? cur : mix(cur, ema_buf[idx], u.decay);
}

kernel void ema_apply_scales_opacity(
    device float* scales_raw        [[buffer(0)]],
    device float* opacities         [[buffer(1)]],
    device const float4* ema_buf    [[buffer(2)]],
    constant uint32_t& count        [[buffer(3)]],
    uint idx                        [[thread_position_in_grid]])
{
    if (idx >= count) return;
    const float4 avg = ema_buf[idx];
    const uint64_t i3 = uint64_t(idx) * 3u;
    scales_raw[i3 + 0u] = avg.x;
    scales_raw[i3 + 1u] = avg.y;
    scales_raw[i3 + 2u] = avg.z;
    opacities[idx] = avg.w;
}

// Phase 4: Fused Geometry + DC Adam update (1 thread per Gaussian updates 5 groups in 1 dispatch).
inline void adam_update_elem(
    device float& param,
    float grad,
    device float& m,
    device float& v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float inv_bc1,
    float inv_bc2_sqrt,
    float scale_reg)
{
    if (lr == 0.0f || !isfinite(grad)) return;
    const float m_new = beta1 * m + (1.0f - beta1) * grad;
    const float v_new = beta2 * v + (1.0f - beta2) * (grad * grad);
    m = m_new;
    v = v_new;
    const float m_hat = m_new * inv_bc1;
    const float denom = sqrt(v_new) * inv_bc2_sqrt + eps;
    float p_new = param - lr * (m_hat / denom);
    if (scale_reg != 0.0f) {
        const float pen = clamp((scale_reg * exp(param)) / denom, -10.0f, 10.0f);
        p_new -= lr * pen;
    }
    param = p_new;
}

kernel void adam_step_geometry_dc(
    device float* means3D               [[buffer(0)]],
    device const float* grad_means3D    [[buffer(1)]],
    device float* m_means3D             [[buffer(2)]],
    device float* v_means3D             [[buffer(3)]],
    device float* scales                [[buffer(4)]],
    device const float* grad_scales     [[buffer(5)]],
    device float* m_scales              [[buffer(6)]],
    device float* v_scales              [[buffer(7)]],
    device float* rotations             [[buffer(8)]],
    device const float* grad_rotations  [[buffer(9)]],
    device float* m_rotations           [[buffer(10)]],
    device float* v_rotations           [[buffer(11)]],
    device float* opacities             [[buffer(12)]],
    device const float* grad_opacities  [[buffer(13)]],
    device float* m_opacities           [[buffer(14)]],
    device float* v_opacities           [[buffer(15)]],
    device float* sh_dc                 [[buffer(16)]],
    device const float* grad_sh_dc      [[buffer(17)]],
    device float* m_sh_dc               [[buffer(18)]],
    device float* v_sh_dc               [[buffer(19)]],
    constant FusedAdamGeomUniforms& u   [[buffer(20)]],
    uint idx                            [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const uint64_t i3 = uint64_t(idx) * 3u;
    const uint64_t i4 = uint64_t(idx) * 4u;

    for (uint32_t k = 0; k < 3u; ++k) {
        adam_update_elem(means3D[i3 + k], grad_means3D[i3 + k], m_means3D[i3 + k], v_means3D[i3 + k],
                         u.lr_xyz, u.beta1, u.beta2, u.eps, u.inv_bc1, u.inv_bc2_sqrt, 0.0f);
        adam_update_elem(scales[i3 + k], grad_scales[i3 + k], m_scales[i3 + k], v_scales[i3 + k],
                         u.lr_scales, u.beta1, u.beta2, u.eps, u.inv_bc1, u.inv_bc2_sqrt, u.scale_reg);
        adam_update_elem(sh_dc[i3 + k], grad_sh_dc[i3 + k], m_sh_dc[i3 + k], v_sh_dc[i3 + k],
                         u.lr_sh_dc, u.beta1, u.beta2, u.eps, u.inv_bc1, u.inv_bc2_sqrt, 0.0f);
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        adam_update_elem(rotations[i4 + k], grad_rotations[i4 + k], m_rotations[i4 + k], v_rotations[i4 + k],
                         u.lr_rotations, u.beta1, u.beta2, u.eps, u.inv_bc1, u.inv_bc2_sqrt, 0.0f);
    }
    adam_update_elem(opacities[idx], grad_opacities[idx], m_opacities[idx], v_opacities[idx],
                     u.lr_opacities, u.beta1, u.beta2, u.eps, u.inv_bc1, u.inv_bc2_sqrt, 0.0f);
    if (u.opacity_reg != 0.0f && u.lr_opacities != 0.0f) {
        const float sig = 1.0f / (1.0f + exp(-opacities[idx]));
        opacities[idx] -= u.lr_opacities * u.opacity_reg * sig * (1.0f - sig);
    }
}

// Phase 4: FP16 scaled sh_rest Adam moments (stores m and sqrt(v) scaled by 1024).
kernel void adam_step_sh_rest_fp16(
    device float* param         [[buffer(0)]],
    device const float* grad    [[buffer(1)]],
    device half* m_h            [[buffer(2)]],
    device half* rms_h          [[buffer(3)]],
    constant AdamUniforms& u    [[buffer(4)]],
    uint i                      [[thread_position_in_grid]])
{
    if (i >= u.count) return;
    constexpr float kMomentScale = 1024.0f;
    constexpr float kInvMomentScale = 1.0f / 1024.0f;

    const float g = grad[i];
    if (!isfinite(g)) return;
    const float p = param[i];
    const float m_old = float(m_h[i]) * kInvMomentScale;
    const float rms_old = float(rms_h[i]) * kInvMomentScale;
    const float v_old = rms_old * rms_old;

    const float m_new = u.beta1 * m_old + (1.0f - u.beta1) * g;
    const float v_new = u.beta2 * v_old + (1.0f - u.beta2) * (g * g);
    const float rms_new = sqrt(v_new);

    m_h[i] = half(clamp(m_new * kMomentScale, -65000.0f, 65000.0f));
    rms_h[i] = half(clamp(rms_new * kMomentScale, 0.0f, 65000.0f));

    const float m_hat = m_new * u.inv_bc1;
    const float safe_eps = max(u.eps, 1.0e-6f);
    const float denom = rms_new * u.inv_bc2_sqrt + safe_eps;
    const float step_val = clamp(m_hat / denom, -100.0f, 100.0f);
    param[i] = p - u.lr * step_val;
}

inline uint32_t mcmc_pcg(uint32_t v) {
    v = v * 747796405u + 2891336453u;
    const uint32_t word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float mcmc_u01(uint32_t h) {
    return clamp(float(h >> 8u) * 5.9604644775390625e-8f, 1.0e-6f, 1.0f - 1.0e-6f);
}

// 3DGS-MCMC opacity-gated anisotropic position noise injection (matches R row convention of preprocess.metal).
kernel void mcmc_inject_noise(
    device float* means3D              [[buffer(0)]],
    device const float* scales_raw     [[buffer(1)]],
    device const float* rotations      [[buffer(2)]],
    device const float* opacities      [[buffer(3)]],
    constant McmcNoiseUniforms& u      [[buffer(4)]],
    uint idx                           [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const float alpha = 1.0f / (1.0f + exp(-opacities[idx]));
    const float gate = 1.0f / (1.0f + exp(u.sharpness * (alpha - u.opacity_thresh)));
    if (gate < 1.0e-5f) return;

    const uint32_t h0 = mcmc_pcg(idx ^ u.seed);
    const uint32_t h1 = mcmc_pcg(h0 ^ 0x9E3779B9u);
    const uint32_t h2 = mcmc_pcg(h1 ^ 0x85EBCA6Bu);
    const uint32_t h3 = mcmc_pcg(h2 ^ 0xC2B2AE35u);
    const float r01 = sqrt(-2.0f * log(mcmc_u01(h0)));
    const float a01 = 6.2831853071795864f * mcmc_u01(h1);
    const float r23 = sqrt(-2.0f * log(mcmc_u01(h2)));
    const float a23 = 6.2831853071795864f * mcmc_u01(h3);
    const float3 e = float3(r01 * cos(a01), r01 * sin(a01), r23 * cos(a23));

    const uint64_t i3 = uint64_t(idx) * 3u;
    const uint64_t i4 = uint64_t(idx) * 4u;
    const float sx = exp(scales_raw[i3 + 0u]);
    const float sy = exp(scales_raw[i3 + 1u]);
    const float sz = (u.is_2dgs != 0u) ? 0.0f : exp(scales_raw[i3 + 2u]);

    const float4 q_raw = float4(rotations[i4], rotations[i4 + 1u], rotations[i4 + 2u], rotations[i4 + 3u]);
    const float4 q = q_raw * rsqrt(max(dot(q_raw, q_raw), 1.0e-24f));
    const float qr = q.x, qx = q.y, qy = q.z, qz = q.w;
    // Rows of R matching preprocess.metal covariance convention.
    const float3 row0 = float3(1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy + qr * qz), 2.0f * (qx * qz - qr * qy));
    const float3 row1 = float3(2.0f * (qx * qy - qr * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz + qr * qx));
    const float3 row2 = float3(2.0f * (qx * qz + qr * qy), 2.0f * (qy * qz - qr * qx), 1.0f - 2.0f * (qx * qx + qy * qy));

    const float step_scale = min(u.noise_lr * u.lr_xyz * gate, 0.5f);
    const float3 delta = (row0 * (sx * e.x) + row1 * (sy * e.y) + row2 * (sz * e.z)) * step_scale;
    means3D[i3 + 0u] += delta.x;
    means3D[i3 + 1u] += delta.y;
    means3D[i3 + 2u] += delta.z;
}

// Phase 4: GPU packer matching igs_metal::quantize_sh_rest() byte-for-byte.
// 1 threadgroup = 32 threads (1 SIMD group) per 32-Gaussian exponent block.
kernel void pack_sh_rest_quantized(
    device const float* sh_rest_f   [[buffer(0)]],
    device int8_t* sh_rest_q        [[buffer(1)]],
    constant uint32_t& count        [[buffer(2)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint32_t row0 = tg_id * uint32_t(IGS_SH_BLOCK_GAUSSIANS);
    const uint32_t p = row0 + lane;
    const bool valid = (p < count);
    const uint64_t block_base = uint64_t(row0) * uint64_t(IGS_SH_REST_ROWS);
    const uint64_t exp_row_base = block_base + uint64_t(IGS_SH_REST_VALUES) * uint64_t(IGS_SH_BLOCK_GAUSSIANS);

    for (uint32_t j = 0; j < uint32_t(IGS_SH_REST_COEFFS); ++j) {
        const uint64_t coeff_base = block_base + uint64_t(j * 3u) * uint64_t(IGS_SH_BLOCK_GAUSSIANS);
        for (uint32_t k = 0; k < 3u; ++k) {
            const float val = valid
                ? sh_rest_f[uint64_t(p) * uint64_t(IGS_SH_REST_VALUES) + uint64_t(k * IGS_SH_REST_COEFFS + j)]
                : 0.0f;
            const float amax = simd_max(fabs(val));
            const uint32_t bits = as_type<uint32_t>(amax);
            const int s = max(-126,
                int(bits >> 23u) - ((bits & 0x7FFFFFu) <= 0x7E0000u ? 133 : 132));
            const float scale = as_type<float>(uint32_t(127 - s) << 23u);
            const float q_f = clamp(rint(val * scale), -127.0f, 127.0f);
            const int8_t q = int8_t(q_f);

            if (valid) {
                if (k < 2u) {
                    sh_rest_q[coeff_base + uint64_t(lane) * 2u + uint64_t(k)] = q;
                } else {
                    sh_rest_q[coeff_base + uint64_t(IGS_SH_BLUE_OFFSET) + uint64_t(lane)] = q;
                }
            } else {
                if (k < 2u) {
                    sh_rest_q[coeff_base + uint64_t(lane) * 2u + uint64_t(k)] = 0;
                } else {
                    sh_rest_q[coeff_base + uint64_t(IGS_SH_BLUE_OFFSET) + uint64_t(lane)] = 0;
                }
            }

            if (lane == 0u) {
                sh_rest_q[exp_row_base + uint64_t(j * 4u + k)] = int8_t(s);
                if (k == 2u) {
                    sh_rest_q[exp_row_base + uint64_t(j * 4u + 3u)] = 0;
                }
            }
        }
    }
}
