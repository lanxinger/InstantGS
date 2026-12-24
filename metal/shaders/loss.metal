#include "shader_types.h"

// Exact 3x3 separable Gaussian weights matching instantgs/training/loss.cu.
// w0 + 2 * w1 = 0.384397341753 + 2 * 0.307801329123 = 1.0
constant float kLossW0 = 0.384397341753f;
constant float kLossW1 = 0.307801329123f;

inline float ssim_weight_1d(int d) {
    return (d == 0) ? kLossW0 : kLossW1;
}

kernel void loss_ssim_moments(
    device const float* pred        [[buffer(0)]],
    device const float* target      [[buffer(1)]],
    device float* dm_mu1            [[buffer(2)]],
    device float* dm_s11            [[buffer(3)]],
    device float* dm_s12            [[buffer(4)]],
    device atomic<float>* loss_out  [[buffer(5)]],
    constant LossUniforms& u        [[buffer(6)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint local_rank                 [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sum[4];
    const bool inside = (gid.x < u.width && gid.y < u.height && gid.z < u.channels);
    float pix_loss = 0.0f;

    if (inside) {
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t c_base = uint64_t(gid.z) * plane;
        const int W = int(u.width);
        const int H = int(u.height);
        const int cx = int(gid.x);
        const int cy = int(gid.y);

        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = cy + dy;
            if (ny < 0 || ny >= H) continue;
            const float wy = ssim_weight_1d(dy);
            const uint64_t row_off = c_base + uint64_t(ny) * uint64_t(W);
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = cx + dx;
                if (nx < 0 || nx >= W) continue;
                const float w = wy * ssim_weight_1d(dx);
                const uint64_t idx = row_off + uint64_t(nx);
                const float p = pred[idx];
                const float t = target[idx];
                mu1 += w * p;
                mu2 += w * t;
                s11 += w * p * p;
                s22 += w * t * t;
                s12 += w * p * t;
            }
        }

        const float sigma1_sq = s11 - mu1 * mu1;
        const float sigma2_sq = s22 - mu2 * mu2;
        const float sigma12 = s12 - mu1 * mu2;

        const float C = 2.0f * mu1 * mu2 + u.C1;
        const float D = 2.0f * sigma12 + u.C2;
        const float A = mu1 * mu1 + mu2 * mu2 + u.C1;
        const float B = sigma1_sq + sigma2_sq + u.C2;
        const float inv_ab = 1.0f / (A * B);
        const float cd_ab2 = (C * D) * inv_ab * inv_ab;
        const float ssim = (C * D) * inv_ab;

        const float d_s11 = -cd_ab2 * A;
        const float d_s12 = 2.0f * C * inv_ab;
        const float d_mu1 = 2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2;

        const uint64_t out_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        dm_mu1[out_idx] = d_mu1;
        dm_s11[out_idx] = d_s11;
        dm_s12[out_idx] = d_s12;

        const float diff = pred[out_idx] - target[out_idx];
        pix_loss = u.lambda_l1 * fabs(diff)
                 + u.lambda_dssim * (1.0f - ssim)
                 + u.lambda_l2 * (diff * diff);
    }

    const float s = simd_sum(pix_loss);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        if (total != 0.0f) {
            atomic_fetch_add_explicit(loss_out, total * u.inv_count, memory_order_relaxed);
        }
    }
}

kernel void loss_combine_grad(
    device const float* pred        [[buffer(0)]],
    device const float* target      [[buffer(1)]],
    device const float* dm_mu1      [[buffer(2)]],
    device const float* dm_s11      [[buffer(3)]],
    device const float* dm_s12      [[buffer(4)]],
    device float* dL_dpixels        [[buffer(5)]],
    constant LossUniforms& u        [[buffer(6)]],
    uint3 gid                       [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height || gid.z >= u.channels) return;

    const int W = int(u.width);
    const int H = int(u.height);
    const int cx = int(gid.x);
    const int cy = int(gid.y);
    const uint64_t plane = uint64_t(W) * uint64_t(H);
    const uint64_t c_base = uint64_t(gid.z) * plane;

    float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        const int ny = cy + dy;
        if (ny < 0 || ny >= H) continue;
        const float wy = ssim_weight_1d(dy);
        const uint64_t row_off = c_base + uint64_t(ny) * uint64_t(W);
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = cx + dx;
            if (nx < 0 || nx >= W) continue;
            const float w = wy * ssim_weight_1d(dx);
            const uint64_t idx = row_off + uint64_t(nx);
            f_mu1 += w * dm_mu1[idx];
            f_s11 += w * dm_s11[idx];
            f_s12 += w * dm_s12[idx];
        }
    }

    const uint64_t p_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
    const float p = pred[p_idx];
    const float t = target[p_idx];
    const float diff = p - t;
    const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
    const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;

    dL_dpixels[p_idx] = u.inv_count * (
        u.lambda_l1 * sign_diff
        - u.lambda_dssim * d_ssim_dp
        + 2.0f * u.lambda_l2 * diff);
}
