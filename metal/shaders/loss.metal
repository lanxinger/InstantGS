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

// Single-pass threadgroup-tiled fused L1 + 3x3 D-SSIM + L2 loss + MSE + dL/dpixels.
// Eliminates intermediate global dm_mu1/dm_s11/dm_s12 buffers and second pass launch.
kernel void loss_fused_l1_ssim(
    device const float* pred           [[buffer(0)]],
    device const float* target         [[buffer(1)]],
    device float* dL_dpixels           [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    constant LossUniforms& u           [[buffer(4)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[12][20];
    threadgroup float s_targ[12][20];
    threadgroup float s_mu1[10][18];
    threadgroup float s_s11[10][18];
    threadgroup float s_s12[10][18];
    threadgroup float s_ssim[8][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    // Stage 1: load 20x12 halo+2 patch of pred and target (out-of-bounds = 0).
    for (uint32_t i = local_rank; i < 240u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 20u);
        const int lx = int(i - uint32_t(ly) * 20u);
        const int gx = tile_x + lx - 2;
        const int gy = tile_y + ly - 2;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = target[idx];
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: compute 18x10 halo+1 SSIM moments.
    for (uint32_t i = local_rank; i < 180u; i += IGS_BLOCK_SIZE) {
        const int my = int(i / 18u);
        const int mx = int(i - uint32_t(my) * 18u);
        const int gx = tile_x + mx - 1;
        const int gy = tile_y + my - 1;
        if (!valid_ch || gx < 0 || gx >= W || gy < 0 || gy >= H) {
            s_mu1[my][mx] = 0.0f;
            s_s11[my][mx] = 0.0f;
            s_s12[my][mx] = 0.0f;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) {
                s_ssim[my - 1][mx - 1] = 0.0f;
            }
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int sy = my + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int sx = mx + 1 + dx;
                    const float p = s_pred[sy][sx];
                    const float t = s_targ[sy][sx];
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

            s_s11[my][mx] = -cd_ab2 * A;
            s_s12[my][mx] = 2.0f * C * inv_ab;
            s_mu1[my][mx] = 2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) {
                s_ssim[my - 1][mx - 1] = (C * D) * inv_ab;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: interior 16x8 gradient + scalar loss + MSE (reuses cached s_ssim).
    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const float wy = ssim_weight_1d(dy);
            const int my = int(local_xy.y) + 1 + dy;
            for (int dx = -1; dx <= 1; ++dx) {
                const float w = wy * ssim_weight_1d(dx);
                const int mx = int(local_xy.x) + 1 + dx;
                f_mu1 += w * s_mu1[my][mx];
                f_s11 += w * s_s11[my][mx];
                f_s12 += w * s_s12[my][mx];
            }
        }
        const float ssim = s_ssim[local_xy.y][local_xy.x];

        const float p = s_pred[local_xy.y + 2u][local_xy.x + 2u];
        const float t = s_targ[local_xy.y + 2u][local_xy.x + 2u];
        const float diff = p - t;
        const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
        const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;

        const uint64_t p_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        dL_dpixels[p_idx] = u.inv_count * (
            u.lambda_l1 * sign_diff
            - u.lambda_dssim * d_ssim_dp
            + 2.0f * u.lambda_l2 * diff);

        pix_loss = u.lambda_l1 * fabs(diff)
                 + u.lambda_dssim * (1.0f - ssim)
                 + u.lambda_l2 * (diff * diff);
        pix_mse = diff * diff;
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) {
        sg_loss[sg_id] = sl;
        sg_mse[sg_id] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_loss = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_loss != 0.0f) {
            atomic_fetch_add_explicit(&loss_mse_out[0], total_loss * u.inv_count, memory_order_relaxed);
        }
        if (total_mse != 0.0f) {
            atomic_fetch_add_explicit(&loss_mse_out[1], total_mse * u.inv_count, memory_order_relaxed);
        }
    }
}

// Standard 3DGS evaluation 11x11 separable Gaussian window (sigma = 1.5, normalized sum = 1.0).
constant float kSsim11W[11] = {
    0.001028380084f,
    0.007598758135f,
    0.036000772128f,
    0.109360689510f,
    0.213005537711f,
    0.266011724862f,
    0.213005537711f,
    0.109360689510f,
    0.036000772128f,
    0.007598758135f,
    0.001028380084f,
};

// Evaluation-only 11x11 Gaussian SSIM + MSE (zero-padded boundary matching PyTorch F.conv2d padding=5).
// out_accum[0] = mean SSIM, out_accum[1] = mean MSE.
kernel void eval_ssim_11x11(
    device const float* pred        [[buffer(0)]],
    device const float* target      [[buffer(1)]],
    device atomic<float>* out_accum [[buffer(2)]],
    constant LossUniforms& u        [[buffer(3)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    // 16x8 tile + radius 5 halo -> 26x18 patch per channel.
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup float sg_ssim[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = target[idx];
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_ssim = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
        for (int dy = 0; dy < 11; ++dy) {
            const float wy = kSsim11W[dy];
            const int sy = int(local_xy.y) + dy;
            for (int dx = 0; dx < 11; ++dx) {
                const float w = wy * kSsim11W[dx];
                const int sx = int(local_xy.x) + dx;
                const float p = s_pred[sy][sx];
                const float t = s_targ[sy][sx];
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
        const float num = (2.0f * mu1 * mu2 + u.C1) * (2.0f * sigma12 + u.C2);
        const float den = (mu1 * mu1 + mu2 * mu2 + u.C1) * (sigma1_sq + sigma2_sq + u.C2);
        pix_ssim = num / den;

        const float d = s_pred[local_xy.y + 5u][local_xy.x + 5u] - s_targ[local_xy.y + 5u][local_xy.x + 5u];
        pix_mse = d * d;
    }

    const float ss = simd_sum(pix_ssim);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) {
        sg_ssim[sg_id] = ss;
        sg_mse[sg_id] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_ssim = (sg_ssim[0] + sg_ssim[1]) + (sg_ssim[2] + sg_ssim[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_ssim != 0.0f) {
            atomic_fetch_add_explicit(&out_accum[0], total_ssim * u.inv_count, memory_order_relaxed);
        }
        if (total_mse != 0.0f) {
            atomic_fetch_add_explicit(&out_accum[1], total_mse * u.inv_count, memory_order_relaxed);
        }
    }
}

// --- uint8_t target variants (4x smaller unified-memory footprint for training images) ---

kernel void loss_fused_l1_ssim_u8(
    device const float* pred           [[buffer(0)]],
    device const uchar* target         [[buffer(1)]],
    device float* dL_dpixels           [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    constant LossUniforms& u           [[buffer(4)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[12][20];
    threadgroup float s_targ[12][20];
    threadgroup float s_mu1[10][18];
    threadgroup float s_s11[10][18];
    threadgroup float s_s12[10][18];
    threadgroup float s_ssim[8][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 240u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 20u);
        const int lx = int(i - uint32_t(ly) * 20u);
        const int gx = tile_x + lx - 2;
        const int gy = tile_y + ly - 2;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = float(target[idx]) * kInv255;
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 180u; i += IGS_BLOCK_SIZE) {
        const int my = int(i / 18u);
        const int mx = int(i - uint32_t(my) * 18u);
        const int gx = tile_x + mx - 1;
        const int gy = tile_y + my - 1;
        if (!valid_ch || gx < 0 || gx >= W || gy < 0 || gy >= H) {
            s_mu1[my][mx] = 0.0f;
            s_s11[my][mx] = 0.0f;
            s_s12[my][mx] = 0.0f;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = 0.0f;
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int sy = my + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int sx = mx + 1 + dx;
                    const float p = s_pred[sy][sx];
                    const float t = s_targ[sy][sx];
                    mu1 += w * p; mu2 += w * t;
                    s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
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
            s_s11[my][mx] = -cd_ab2 * A;
            s_s12[my][mx] = 2.0f * C * inv_ab;
            s_mu1[my][mx] = 2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = (C * D) * inv_ab;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const float wy = ssim_weight_1d(dy);
            const int my = int(local_xy.y) + 1 + dy;
            for (int dx = -1; dx <= 1; ++dx) {
                const float w = wy * ssim_weight_1d(dx);
                const int mx = int(local_xy.x) + 1 + dx;
                f_mu1 += w * s_mu1[my][mx];
                f_s11 += w * s_s11[my][mx];
                f_s12 += w * s_s12[my][mx];
            }
        }
        const float ssim = s_ssim[local_xy.y][local_xy.x];
        const float p = s_pred[local_xy.y + 2u][local_xy.x + 2u];
        const float t = s_targ[local_xy.y + 2u][local_xy.x + 2u];
        const float diff = p - t;
        const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
        const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;
        const uint64_t p_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        dL_dpixels[p_idx] = u.inv_count * (
            u.lambda_l1 * sign_diff - u.lambda_dssim * d_ssim_dp + 2.0f * u.lambda_l2 * diff);
        pix_loss = u.lambda_l1 * fabs(diff) + u.lambda_dssim * (1.0f - ssim) + u.lambda_l2 * (diff * diff);
        pix_mse = diff * diff;
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_loss = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_loss != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], total_loss * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

kernel void eval_ssim_11x11_u8(
    device const float* pred        [[buffer(0)]],
    device const uchar* target      [[buffer(1)]],
    device atomic<float>* out_accum [[buffer(2)]],
    constant LossUniforms& u        [[buffer(3)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup float sg_ssim[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = float(target[idx]) * kInv255;
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_ssim = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
        for (int dy = 0; dy < 11; ++dy) {
            const float wy = kSsim11W[dy];
            const int sy = int(local_xy.y) + dy;
            for (int dx = 0; dx < 11; ++dx) {
                const float w = wy * kSsim11W[dx];
                const int sx = int(local_xy.x) + dx;
                const float p = s_pred[sy][sx];
                const float t = s_targ[sy][sx];
                mu1 += w * p; mu2 += w * t;
                s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
            }
        }
        const float sigma1_sq = s11 - mu1 * mu1;
        const float sigma2_sq = s22 - mu2 * mu2;
        const float sigma12 = s12 - mu1 * mu2;
        const float num = (2.0f * mu1 * mu2 + u.C1) * (2.0f * sigma12 + u.C2);
        const float den = (mu1 * mu1 + mu2 * mu2 + u.C1) * (sigma1_sq + sigma2_sq + u.C2);
        pix_ssim = num / den;
        const float d = s_pred[local_xy.y + 5u][local_xy.x + 5u] - s_targ[local_xy.y + 5u][local_xy.x + 5u];
        pix_mse = d * d;
    }

    const float ss = simd_sum(pix_ssim);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_ssim[sg_id] = ss; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_ssim = (sg_ssim[0] + sg_ssim[1]) + (sg_ssim[2] + sg_ssim[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_ssim != 0.0f) atomic_fetch_add_explicit(&out_accum[0], total_ssim * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&out_accum[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

// --- Wave 5: Masked fused L1 + 3x3 D-SSIM + L2 loss & masked 11x11 SSIM/PSNR ---
// s_mask state: 0 = masked-out pixel, 1 = valid in-bounds pixel, 2 = out-of-bounds zero-pad.

kernel void loss_fused_l1_ssim_masked(
    device const float* pred           [[buffer(0)]],
    device const float* target         [[buffer(1)]],
    device float* dL_dpixels           [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    device const uchar* mask           [[buffer(4)]],
    constant LossUniforms& u           [[buffer(5)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[12][20];
    threadgroup float s_targ[12][20];
    threadgroup uchar s_mask[12][20];
    threadgroup float s_mu1[10][18];
    threadgroup float s_s11[10][18];
    threadgroup float s_s12[10][18];
    threadgroup float s_ssim[8][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 240u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 20u);
        const int lx = int(i - uint32_t(ly) * 20u);
        const int gx = tile_x + lx - 2;
        const int gy = tile_y + ly - 2;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 2u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            const uchar m = mask[p_local];
            mv = (m != 0u) ? 1u : 0u;
            if (mv == 1u) {
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = target[idx];
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 180u; i += IGS_BLOCK_SIZE) {
        const int my = int(i / 18u);
        const int mx = int(i - uint32_t(my) * 18u);
        const int gx = tile_x + mx - 1;
        const int gy = tile_y + my - 1;
        bool win_valid = (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H && s_mask[my + 1][mx + 1] == 1u);
        if (win_valid) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (s_mask[my + 1 + dy][mx + 1 + dx] == 0u) win_valid = false;
                }
            }
        }
        if (!win_valid) {
            s_mu1[my][mx] = 0.0f;
            s_s11[my][mx] = 0.0f;
            s_s12[my][mx] = 0.0f;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = 1.0f;
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int sy = my + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int sx = mx + 1 + dx;
                    const float p = s_pred[sy][sx];
                    const float t = s_targ[sy][sx];
                    mu1 += w * p; mu2 += w * t;
                    s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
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
            s_s11[my][mx] = -cd_ab2 * A;
            s_s12[my][mx] = 2.0f * C * inv_ab;
            s_mu1[my][mx] = 2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = (C * D) * inv_ab;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        const uint64_t p_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        if (s_mask[local_xy.y + 2u][local_xy.x + 2u] != 1u) {
            dL_dpixels[p_idx] = 0.0f;
        } else {
            float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int my = int(local_xy.y) + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int mx = int(local_xy.x) + 1 + dx;
                    f_mu1 += w * s_mu1[my][mx];
                    f_s11 += w * s_s11[my][mx];
                    f_s12 += w * s_s12[my][mx];
                }
            }
            const float ssim = s_ssim[local_xy.y][local_xy.x];
            const float p = s_pred[local_xy.y + 2u][local_xy.x + 2u];
            const float t = s_targ[local_xy.y + 2u][local_xy.x + 2u];
            const float diff = p - t;
            const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
            const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;
            dL_dpixels[p_idx] = u.inv_count * (
                u.lambda_l1 * sign_diff - u.lambda_dssim * d_ssim_dp + 2.0f * u.lambda_l2 * diff);
            pix_loss = u.lambda_l1 * fabs(diff) + u.lambda_dssim * (1.0f - ssim) + u.lambda_l2 * (diff * diff);
            pix_mse = diff * diff;
        }
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_loss = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_loss != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], total_loss * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

kernel void loss_fused_l1_ssim_u8_masked(
    device const float* pred           [[buffer(0)]],
    device const uchar* target         [[buffer(1)]],
    device float* dL_dpixels           [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    device const uchar* mask           [[buffer(4)]],
    constant LossUniforms& u           [[buffer(5)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[12][20];
    threadgroup float s_targ[12][20];
    threadgroup uchar s_mask[12][20];
    threadgroup float s_mu1[10][18];
    threadgroup float s_s11[10][18];
    threadgroup float s_s12[10][18];
    threadgroup float s_ssim[8][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 240u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 20u);
        const int lx = int(i - uint32_t(ly) * 20u);
        const int gx = tile_x + lx - 2;
        const int gy = tile_y + ly - 2;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 2u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            const uchar m = mask[p_local];
            mv = (m != 0u) ? 1u : 0u;
            if (mv == 1u) {
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = float(target[idx]) * kInv255;
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 180u; i += IGS_BLOCK_SIZE) {
        const int my = int(i / 18u);
        const int mx = int(i - uint32_t(my) * 18u);
        const int gx = tile_x + mx - 1;
        const int gy = tile_y + my - 1;
        bool win_valid = (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H && s_mask[my + 1][mx + 1] == 1u);
        if (win_valid) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (s_mask[my + 1 + dy][mx + 1 + dx] == 0u) win_valid = false;
                }
            }
        }
        if (!win_valid) {
            s_mu1[my][mx] = 0.0f;
            s_s11[my][mx] = 0.0f;
            s_s12[my][mx] = 0.0f;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = 1.0f;
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int sy = my + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int sx = mx + 1 + dx;
                    const float p = s_pred[sy][sx];
                    const float t = s_targ[sy][sx];
                    mu1 += w * p; mu2 += w * t;
                    s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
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
            s_s11[my][mx] = -cd_ab2 * A;
            s_s12[my][mx] = 2.0f * C * inv_ab;
            s_mu1[my][mx] = 2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2;
            if (mx >= 1 && mx <= 16 && my >= 1 && my <= 8) s_ssim[my - 1][mx - 1] = (C * D) * inv_ab;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        const uint64_t p_idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        if (s_mask[local_xy.y + 2u][local_xy.x + 2u] != 1u) {
            dL_dpixels[p_idx] = 0.0f;
        } else {
            float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const float wy = ssim_weight_1d(dy);
                const int my = int(local_xy.y) + 1 + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = wy * ssim_weight_1d(dx);
                    const int mx = int(local_xy.x) + 1 + dx;
                    f_mu1 += w * s_mu1[my][mx];
                    f_s11 += w * s_s11[my][mx];
                    f_s12 += w * s_s12[my][mx];
                }
            }
            const float ssim = s_ssim[local_xy.y][local_xy.x];
            const float p = s_pred[local_xy.y + 2u][local_xy.x + 2u];
            const float t = s_targ[local_xy.y + 2u][local_xy.x + 2u];
            const float diff = p - t;
            const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
            const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;
            dL_dpixels[p_idx] = u.inv_count * (
                u.lambda_l1 * sign_diff - u.lambda_dssim * d_ssim_dp + 2.0f * u.lambda_l2 * diff);
            pix_loss = u.lambda_l1 * fabs(diff) + u.lambda_dssim * (1.0f - ssim) + u.lambda_l2 * (diff * diff);
            pix_mse = diff * diff;
        }
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_loss = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_loss != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], total_loss * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

kernel void eval_ssim_11x11_masked(
    device const float* pred        [[buffer(0)]],
    device const float* target      [[buffer(1)]],
    device atomic<float>* out_accum [[buffer(2)]],
    device const uchar* mask        [[buffer(3)]],
    constant LossUniforms& u        [[buffer(4)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup uchar s_mask[18][26];
    threadgroup float sg_ssim[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 0u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            if (mask[p_local] != 0u) {
                mv = 1u;
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = target[idx];
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_ssim = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H && s_mask[local_xy.y + 5u][local_xy.x + 5u] == 1u) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f, sum_w = 0.0f;
        for (int dy = 0; dy < 11; ++dy) {
            const float wy = kSsim11W[dy];
            const int sy = int(local_xy.y) + dy;
            for (int dx = 0; dx < 11; ++dx) {
                const int sx = int(local_xy.x) + dx;
                if (s_mask[sy][sx] == 0u) continue;
                const float w = wy * kSsim11W[dx];
                const float p = s_pred[sy][sx];
                const float t = s_targ[sy][sx];
                sum_w += w;
                mu1 += w * p; mu2 += w * t;
                s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
            }
        }
        const float inv_w = 1.0f / max(sum_w, 1.0e-8f);
        mu1 *= inv_w; mu2 *= inv_w;
        s11 *= inv_w; s22 *= inv_w; s12 *= inv_w;
        const float sigma1_sq = s11 - mu1 * mu1;
        const float sigma2_sq = s22 - mu2 * mu2;
        const float sigma12 = s12 - mu1 * mu2;
        const float num = (2.0f * mu1 * mu2 + u.C1) * (2.0f * sigma12 + u.C2);
        const float den = (mu1 * mu1 + mu2 * mu2 + u.C1) * (sigma1_sq + sigma2_sq + u.C2);
        pix_ssim = num / den;
        const float d = s_pred[local_xy.y + 5u][local_xy.x + 5u] - s_targ[local_xy.y + 5u][local_xy.x + 5u];
        pix_mse = d * d;
    }

    const float ss = simd_sum(pix_ssim);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_ssim[sg_id] = ss; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_ssim = (sg_ssim[0] + sg_ssim[1]) + (sg_ssim[2] + sg_ssim[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_ssim != 0.0f) atomic_fetch_add_explicit(&out_accum[0], total_ssim * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&out_accum[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

kernel void eval_ssim_11x11_u8_masked(
    device const float* pred        [[buffer(0)]],
    device const uchar* target      [[buffer(1)]],
    device atomic<float>* out_accum [[buffer(2)]],
    device const uchar* mask        [[buffer(3)]],
    constant LossUniforms& u        [[buffer(4)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup uchar s_mask[18][26];
    threadgroup float sg_ssim[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 0u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            if (mask[p_local] != 0u) {
                mv = 1u;
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = float(target[idx]) * kInv255;
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_ssim = 0.0f, pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H && s_mask[local_xy.y + 5u][local_xy.x + 5u] == 1u) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f, sum_w = 0.0f;
        for (int dy = 0; dy < 11; ++dy) {
            const float wy = kSsim11W[dy];
            const int sy = int(local_xy.y) + dy;
            for (int dx = 0; dx < 11; ++dx) {
                const int sx = int(local_xy.x) + dx;
                if (s_mask[sy][sx] == 0u) continue;
                const float w = wy * kSsim11W[dx];
                const float p = s_pred[sy][sx];
                const float t = s_targ[sy][sx];
                sum_w += w;
                mu1 += w * p; mu2 += w * t;
                s11 += w * p * p; s22 += w * t * t; s12 += w * p * t;
            }
        }
        const float inv_w = 1.0f / max(sum_w, 1.0e-8f);
        mu1 *= inv_w; mu2 *= inv_w;
        s11 *= inv_w; s22 *= inv_w; s12 *= inv_w;
        const float sigma1_sq = s11 - mu1 * mu1;
        const float sigma2_sq = s22 - mu2 * mu2;
        const float sigma12 = s12 - mu1 * mu2;
        const float num = (2.0f * mu1 * mu2 + u.C1) * (2.0f * sigma12 + u.C2);
        const float den = (mu1 * mu1 + mu2 * mu2 + u.C1) * (sigma1_sq + sigma2_sq + u.C2);
        pix_ssim = num / den;
        const float d = s_pred[local_xy.y + 5u][local_xy.x + 5u] - s_targ[local_xy.y + 5u][local_xy.x + 5u];
        pix_mse = d * d;
    }

    const float ss = simd_sum(pix_ssim);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_ssim[sg_id] = ss; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float total_ssim = (sg_ssim[0] + sg_ssim[1]) + (sg_ssim[2] + sg_ssim[3]);
        const float total_mse = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (total_ssim != 0.0f) atomic_fetch_add_explicit(&out_accum[0], total_ssim * u.inv_count, memory_order_relaxed);
        if (total_mse != 0.0f) atomic_fetch_add_explicit(&out_accum[1], total_mse * u.inv_count, memory_order_relaxed);
    }
}

// --- Wave 5: Per-camera 3x4 affine appearance compensation ---

kernel void appearance_forward_affine(
    device const float* pred_raw      [[buffer(0)]],
    device const float* app_params    [[buffer(1)]],
    device float* pred_app            [[buffer(2)]],
    constant AppearanceUniforms& u    [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    device const float* m = app_params + uint64_t(u.view_idx) * 12u;

    const float r = pred_raw[p];
    const float g = pred_raw[plane + p];
    const float b = pred_raw[2u * plane + p];

    pred_app[p]              = m[0] * r + m[1] * g + m[2] * b + m[3];
    pred_app[plane + p]      = m[4] * r + m[5] * g + m[6] * b + m[7];
    pred_app[2u * plane + p] = m[8] * r + m[9] * g + m[10] * b + m[11];
}

kernel void appearance_backward_affine(
    device const float* pred_raw      [[buffer(0)]],
    device const float* dL_dapp       [[buffer(1)]],
    device const float* app_params    [[buffer(2)]],
    device float* dL_draw             [[buffer(3)]],
    device atomic<float>* grad_params [[buffer(4)]],
    constant AppearanceUniforms& u    [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]],
    uint local_rank                   [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float sg_g[4][12];
    device const float* m = app_params + uint64_t(u.view_idx) * 12u;
    const bool inside = (gid.x < u.width && gid.y < u.height);

    float g_local[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (inside) {
        const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
        const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
        const float r = pred_raw[p];
        const float g = pred_raw[plane + p];
        const float b = pred_raw[2u * plane + p];
        const float gr = dL_dapp[p];
        const float gg = dL_dapp[plane + p];
        const float gb = dL_dapp[2u * plane + p];

        dL_draw[p]              = m[0] * gr + m[4] * gg + m[8] * gb;
        dL_draw[plane + p]      = m[1] * gr + m[5] * gg + m[9] * gb;
        dL_draw[2u * plane + p] = m[2] * gr + m[6] * gg + m[10] * gb;

        g_local[0] = gr * r; g_local[1] = gr * g; g_local[2]  = gr * b; g_local[3]  = gr;
        g_local[4] = gg * r; g_local[5] = gg * g; g_local[6]  = gg * b; g_local[7]  = gg;
        g_local[8] = gb * r; g_local[9] = gb * g; g_local[10] = gb * b; g_local[11] = gb;
    }

    for (uint32_t k = 0; k < 12u; ++k) {
        const float s = simd_sum(g_local[k]);
        if (lane == 0u) sg_g[sg_id][k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank < 12u) {
        const float total = (sg_g[0][local_rank] + sg_g[1][local_rank])
                          + (sg_g[2][local_rank] + sg_g[3][local_rank]);
        if (total != 0.0f) {
            atomic_fetch_add_explicit(&grad_params[local_rank], total, memory_order_relaxed);
        }
    }
}

kernel void adam_step_appearance(
    device float* app_params             [[buffer(0)]],
    device const float* grad_params      [[buffer(1)]],
    device float* m_buf                  [[buffer(2)]],
    device float* v_buf                  [[buffer(3)]],
    constant AppearanceAdamUniforms& u   [[buffer(4)]],
    uint k                               [[thread_position_in_grid]])
{
    if (k >= 12u) return;
    const uint64_t idx = uint64_t(u.view_idx) * 12u + uint64_t(k);
    const float id_val = (k == 0u || k == 5u || k == 10u) ? 1.0f : 0.0f;
    const float p = app_params[idx];
    const float g = grad_params[k] + 2.0f * u.lambda_prior * (p - id_val);

    const float m_new = u.beta1 * m_buf[idx] + (1.0f - u.beta1) * g;
    const float v_new = u.beta2 * v_buf[idx] + (1.0f - u.beta2) * (g * g);
    m_buf[idx] = m_new;
    v_buf[idx] = v_new;

    const float m_hat = m_new * u.inv_bc1;
    const float denom = sqrt(v_new) * u.inv_bc2_sqrt + u.eps;
    app_params[idx] = p - u.lr * (m_hat / denom);
}

// --- Wave 6: Depth Supervision Losses (inv, metric, pearson, pearson_disp) ---

inline bool depth_pixel_valid(
    uint64_t p,
    device const float* gt_depth,
    device const float* final_T,
    device const uint8_t* mask_u8,
    constant DepthLossUniforms& u)
{
    const float gt = gt_depth[p];
    if (!(gt > 0.0f) || !isfinite(gt)) return false;
    if ((1.0f - final_T[p]) <= 1.0e-4f) return false;
    if (u.has_mask != 0u && mask_u8[p] == 0u) return false;
    return true;
}

kernel void depth_count_valid(
    device const float* pred_depth       [[buffer(0)]],
    device const float* gt_depth         [[buffer(1)]],
    device const float* final_T          [[buffer(2)]],
    device const uint8_t* mask_u8        [[buffer(3)]],
    device atomic<float>* stats_out      [[buffer(4)]],
    constant DepthLossUniforms& u        [[buffer(5)]],
    uint2 gid                            [[thread_position_in_grid]],
    uint local_rank                      [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float sg_c[4];
    threadgroup float sg_x[4];
    threadgroup float sg_y[4];

    const bool inside = (gid.x < u.width && gid.y < u.height);
    float c = 0.0f, sx = 0.0f, sy = 0.0f;
    if (inside) {
        const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
        if (depth_pixel_valid(p, gt_depth, final_T, mask_u8, u)) {
            c = 1.0f;
            if (u.mode >= 2u) {
                const float d = pred_depth[p];
                sx = (u.mode == 3u) ? (1.0f / max(d, u.min_depth)) : d;
                sy = gt_depth[p];
            }
        }
    }

    const float sc = simd_sum(c);
    const float ssx = simd_sum(sx);
    const float ssy = simd_sum(sy);
    if (lane == 0u) {
        sg_c[sg_id] = sc;
        sg_x[sg_id] = ssx;
        sg_y[sg_id] = ssy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tc = (sg_c[0] + sg_c[1]) + (sg_c[2] + sg_c[3]);
        if (tc > 0.0f) {
            atomic_fetch_add_explicit(&stats_out[0], tc, memory_order_relaxed);
            if (u.mode >= 2u) {
                const float tx = (sg_x[0] + sg_x[1]) + (sg_x[2] + sg_x[3]);
                const float ty = (sg_y[0] + sg_y[1]) + (sg_y[2] + sg_y[3]);
                if (tx != 0.0f) atomic_fetch_add_explicit(&stats_out[1], tx, memory_order_relaxed);
                if (ty != 0.0f) atomic_fetch_add_explicit(&stats_out[2], ty, memory_order_relaxed);
            }
        }
    }
}

kernel void loss_depth_l1_pointwise(
    device const float* pred_depth       [[buffer(0)]],
    device const float* gt_depth         [[buffer(1)]],
    device const float* final_T          [[buffer(2)]],
    device const uint8_t* mask_u8        [[buffer(3)]],
    device const DepthPearsonStats* st   [[buffer(4)]],
    device float* dL_ddepth              [[buffer(5)]],
    device atomic<float>* loss_accum     [[buffer(6)]],
    constant DepthLossUniforms& u        [[buffer(7)]],
    uint2 gid                            [[thread_position_in_grid]],
    uint local_rank                      [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float sg_loss[4];
    const bool inside = (gid.x < u.width && gid.y < u.height);
    const float valid_cnt = st[0].count;
    float pix_loss = 0.0f;

    if (inside) {
        const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
        float grad = 0.0f;
        if (valid_cnt >= 1.0f && u.lambda_depth > 0.0f &&
            depth_pixel_valid(p, gt_depth, final_T, mask_u8, u)) {
            const float w = u.lambda_depth / valid_cnt;
            const float D = pred_depth[p];
            const float G = gt_depth[p];
            if (u.mode == 0u) {
                const float Dc = max(D, u.min_depth);
                const float Gc = max(G, u.min_depth);
                const float diff = (1.0f / Dc) - (1.0f / Gc);
                pix_loss = w * fabs(diff);
                if (D > u.min_depth && diff != 0.0f) {
                    const float sgn = (diff > 0.0f) ? 1.0f : -1.0f;
                    grad = w * sgn * (-1.0f / (Dc * Dc));
                }
            } else {
                const float diff = D - G;
                pix_loss = w * fabs(diff);
                if (diff != 0.0f) {
                    const float sgn = (diff > 0.0f) ? 1.0f : -1.0f;
                    grad = w * sgn;
                }
            }
        }
        dL_ddepth[p] = grad;
    }

    const float sl = simd_sum(pix_loss);
    if (lane == 0u) sg_loss[sg_id] = sl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tl = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        if (tl != 0.0f) {
            atomic_fetch_add_explicit(&loss_accum[0], tl, memory_order_relaxed);
        }
    }
}

kernel void depth_pearson_cov(
    device const float* pred_depth       [[buffer(0)]],
    device const float* gt_depth         [[buffer(1)]],
    device const float* final_T          [[buffer(2)]],
    device const uint8_t* mask_u8        [[buffer(3)]],
    device atomic<float>* stats_inout    [[buffer(4)]],
    constant DepthLossUniforms& u        [[buffer(5)]],
    uint2 gid                            [[thread_position_in_grid]],
    uint local_rank                      [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float sg_xx[4];
    threadgroup float sg_yy[4];
    threadgroup float sg_xy[4];

    const float cnt = atomic_load_explicit(&stats_inout[0], memory_order_relaxed);
    if (cnt < 2.0f) return;
    const float inv_n = 1.0f / cnt;
    const float mean_x = atomic_load_explicit(&stats_inout[1], memory_order_relaxed) * inv_n;
    const float mean_y = atomic_load_explicit(&stats_inout[2], memory_order_relaxed) * inv_n;

    float dxx = 0.0f, dyy = 0.0f, dxy = 0.0f;
    if (gid.x < u.width && gid.y < u.height) {
        const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
        if (depth_pixel_valid(p, gt_depth, final_T, mask_u8, u)) {
            const float d = pred_depth[p];
            const float x = (u.mode == 3u) ? (1.0f / max(d, u.min_depth)) : d;
            const float y = gt_depth[p];
            const float dx = x - mean_x;
            const float dy = y - mean_y;
            dxx = dx * dx;
            dyy = dy * dy;
            dxy = dx * dy;
        }
    }

    const float sxx = simd_sum(dxx);
    const float syy = simd_sum(dyy);
    const float sxy = simd_sum(dxy);
    if (lane == 0u) {
        sg_xx[sg_id] = sxx;
        sg_yy[sg_id] = syy;
        sg_xy[sg_id] = sxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float txx = (sg_xx[0] + sg_xx[1]) + (sg_xx[2] + sg_xx[3]);
        const float tyy = (sg_yy[0] + sg_yy[1]) + (sg_yy[2] + sg_yy[3]);
        const float txy = (sg_xy[0] + sg_xy[1]) + (sg_xy[2] + sg_xy[3]);
        if (txx != 0.0f) atomic_fetch_add_explicit(&stats_inout[3], txx, memory_order_relaxed);
        if (tyy != 0.0f) atomic_fetch_add_explicit(&stats_inout[4], tyy, memory_order_relaxed);
        if (txy != 0.0f) atomic_fetch_add_explicit(&stats_inout[5], txy, memory_order_relaxed);
    }
}

kernel void depth_pearson_grad(
    device const float* pred_depth       [[buffer(0)]],
    device const float* gt_depth         [[buffer(1)]],
    device const float* final_T          [[buffer(2)]],
    device const uint8_t* mask_u8        [[buffer(3)]],
    device const DepthPearsonStats* st   [[buffer(4)]],
    device float* dL_ddepth              [[buffer(5)]],
    device atomic<float>* loss_accum     [[buffer(6)]],
    constant DepthLossUniforms& u        [[buffer(7)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);

    const DepthPearsonStats s = st[0];
    const bool valid_stats = (s.count >= 2.0f && s.sum_dx2 >= 1.0e-12f && s.sum_dy2 >= 1.0e-12f && u.lambda_depth > 0.0f);
    if (!valid_stats) {
        dL_ddepth[p] = 0.0f;
        return;
    }

    const float eps = 1.0e-8f;
    const float vx = s.sum_dx2 + eps;
    const float vy = s.sum_dy2 + eps;
    const float denom = sqrt(vx * vy);
    const float r = clamp(s.sum_dxdy / denom, -1.0f, 1.0f);

    if (gid.x == 0u && gid.y == 0u) {
        const float loss_val = u.lambda_depth * (1.0f - r);
        atomic_fetch_add_explicit(&loss_accum[0], loss_val, memory_order_relaxed);
    }

    if (!depth_pixel_valid(p, gt_depth, final_T, mask_u8, u)) {
        dL_ddepth[p] = 0.0f;
        return;
    }

    const float inv_n = 1.0f / s.count;
    const float mean_x = s.sum_x * inv_n;
    const float mean_y = s.sum_y * inv_n;
    const float D = pred_depth[p];
    const float x = (u.mode == 3u) ? (1.0f / max(D, u.min_depth)) : D;
    const float y = gt_depth[p];
    const float dx = x - mean_x;
    const float dy = y - mean_y;
    const float dL_dx = -u.lambda_depth * ((dy * vx - dx * s.sum_dxdy) / (vx * denom));
    if (u.mode == 3u) {
        dL_ddepth[p] = (D > u.min_depth) ? (-dL_dx / (D * D)) : 0.0f;
    } else {
        dL_ddepth[p] = dL_dx;
    }
}

// --- Wave 8: Depth-Normal Consistency Loss (2DGS / surface regularization) ---

inline bool nc_pix_valid(uint32_t x, uint32_t y, uint32_t W, uint32_t H,
                         device const float* depth, device const float* final_T,
                         device const uchar* mask_u8, uint32_t has_mask) {
    if (x >= W || y >= H) return false;
    const uint64_t p = uint64_t(y) * uint64_t(W) + uint64_t(x);
    if (has_mask != 0u && mask_u8[p] == 0u) return false;
    return (1.0f - final_T[p] > 0.5f) && (depth[p] > IGS_NEAR_PLANE);
}

kernel void normal_count_valid(
    device const float* depth          [[buffer(0)]],
    device const float* final_T        [[buffer(1)]],
    device const uchar* mask_u8        [[buffer(2)]],
    device atomic<uint>* valid_count   [[buffer(3)]],
    constant NormalLossUniforms& u     [[buffer(4)]],
    uint2 gid                          [[thread_position_in_grid]])
{
    if (gid.x == 0u || gid.y == 0u || gid.x + 1u >= u.width || gid.y + 1u >= u.height) return;
    if (nc_pix_valid(gid.x, gid.y, u.width, u.height, depth, final_T, mask_u8, u.has_mask) &&
        nc_pix_valid(gid.x - 1u, gid.y, u.width, u.height, depth, final_T, mask_u8, u.has_mask) &&
        nc_pix_valid(gid.x + 1u, gid.y, u.width, u.height, depth, final_T, mask_u8, u.has_mask) &&
        nc_pix_valid(gid.x, gid.y - 1u, u.width, u.height, depth, final_T, mask_u8, u.has_mask) &&
        nc_pix_valid(gid.x, gid.y + 1u, u.width, u.height, depth, final_T, mask_u8, u.has_mask)) {
        atomic_fetch_add_explicit(valid_count, 1u, memory_order_relaxed);
    }
}

kernel void loss_normal_consistency(
    device const float* rendered_normal [[buffer(0)]],
    device const float* rendered_depth  [[buffer(1)]],
    device const float* final_T         [[buffer(2)]],
    device const uchar* mask_u8         [[buffer(3)]],
    device const uint* valid_count_buf  [[buffer(4)]],
    device float* dL_dnormal            [[buffer(5)]],
    device atomic<float>* dL_ddepth     [[buffer(6)]],
    device atomic<float>* loss_accum    [[buffer(7)]],
    constant NormalLossUniforms& u      [[buffer(8)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    dL_dnormal[p] = 0.0f;
    dL_dnormal[plane + p] = 0.0f;
    dL_dnormal[2u * plane + p] = 0.0f;

    const uint32_t vc = valid_count_buf[0];
    if (vc == 0u || u.lambda_normal <= 0.0f) return;
    if (gid.x == 0u || gid.y == 0u || gid.x + 1u >= u.width || gid.y + 1u >= u.height) return;
    if (!nc_pix_valid(gid.x, gid.y, u.width, u.height, rendered_depth, final_T, mask_u8, u.has_mask) ||
        !nc_pix_valid(gid.x - 1u, gid.y, u.width, u.height, rendered_depth, final_T, mask_u8, u.has_mask) ||
        !nc_pix_valid(gid.x + 1u, gid.y, u.width, u.height, rendered_depth, final_T, mask_u8, u.has_mask) ||
        !nc_pix_valid(gid.x, gid.y - 1u, u.width, u.height, rendered_depth, final_T, mask_u8, u.has_mask) ||
        !nc_pix_valid(gid.x, gid.y + 1u, u.width, u.height, rendered_depth, final_T, mask_u8, u.has_mask)) {
        return;
    }

    const float3 n_raw = float3(rendered_normal[p], rendered_normal[plane + p], rendered_normal[2u * plane + p]);
    const float n_len2 = dot(n_raw, n_raw);
    if (n_len2 < 1.0e-10f) return;
    const float inv_nlen = rsqrt(n_len2);
    const float3 n_pix = n_raw * inv_nlen;

    const float inv_fx = 1.0f / u.focal_x;
    const float inv_fy = 1.0f / u.focal_y;
    const float3 ray_l = float3((float(gid.x - 1u) - u.cx) * inv_fx, (float(gid.y) - u.cy) * inv_fy, 1.0f);
    const float3 ray_r = float3((float(gid.x + 1u) - u.cx) * inv_fx, (float(gid.y) - u.cy) * inv_fy, 1.0f);
    const float3 ray_u = float3((float(gid.x) - u.cx) * inv_fx, (float(gid.y - 1u) - u.cy) * inv_fy, 1.0f);
    const float3 ray_d = float3((float(gid.x) - u.cx) * inv_fx, (float(gid.y + 1u) - u.cy) * inv_fy, 1.0f);

    const uint64_t pl = p - 1u;
    const uint64_t pr = p + 1u;
    const uint64_t pu = p - uint64_t(u.width);
    const uint64_t pd = p + uint64_t(u.width);

    const float3 P_l = ray_l * rendered_depth[pl];
    const float3 P_r = ray_r * rendered_depth[pr];
    const float3 P_u = ray_u * rendered_depth[pu];
    const float3 P_d = ray_d * rendered_depth[pd];

    // OpenCV (+x right, +y down, +z forward): cross(dP/dy, dP/dx) points toward camera (-z).
    const float3 v = P_d - P_u;
    const float3 h = P_r - P_l;
    const float3 c = cross(v, h);
    const float c_len2 = dot(c, c);
    if (c_len2 < 1.0e-12f) return;
    const float inv_clen = rsqrt(c_len2);
    const float3 n_depth = c * inv_clen;

    const float w = u.lambda_normal / float(vc);
    const float loss_val = w * (1.0f - dot(n_pix, n_depth));
    if (loss_val != 0.0f) {
        atomic_fetch_add_explicit(&loss_accum[0], loss_val, memory_order_relaxed);
    }

    // dL/dn_raw = (I - n_pix * n_pix^T) / ||n_raw|| * (-w * n_depth)
    const float3 g_npix = -w * n_depth;
    const float3 g_nraw = (g_npix - n_pix * dot(g_npix, n_pix)) * inv_nlen;
    dL_dnormal[p] = g_nraw.x;
    dL_dnormal[plane + p] = g_nraw.y;
    dL_dnormal[2u * plane + p] = g_nraw.z;

    // dL/dc = (I - n_depth * n_depth^T) / ||c|| * (-w * n_pix)
    const float3 g_ndepth = -w * n_pix;
    const float3 g_c = (g_ndepth - n_depth * dot(g_ndepth, n_depth)) * inv_clen;
    const float3 g_v = cross(h, g_c);
    const float3 g_h = cross(g_c, v);

    const float gd_d = dot(g_v, ray_d);
    const float gd_u = -dot(g_v, ray_u);
    const float gd_r = dot(g_h, ray_r);
    const float gd_l = -dot(g_h, ray_l);
    if (gd_d != 0.0f) atomic_fetch_add_explicit(&dL_ddepth[pd], gd_d, memory_order_relaxed);
    if (gd_u != 0.0f) atomic_fetch_add_explicit(&dL_ddepth[pu], gd_u, memory_order_relaxed);
    if (gd_r != 0.0f) atomic_fetch_add_explicit(&dL_ddepth[pr], gd_r, memory_order_relaxed);
    if (gd_l != 0.0f) atomic_fetch_add_explicit(&dL_ddepth[pl], gd_l, memory_order_relaxed);
}

// --- Wave 13: Separable 11x11 Gaussian D-SSIM (sigma = 1.5, matching 3DGS / gsplat / Brush) ---
// Pass 1 computes 11x11 separable moments + SSIM + local adjoints (dm_mu1, dm_s11, dm_s12) and reduces loss/MSE.
// Pass 2 applies the symmetric 11x11 separable blur to the adjoints and combines L1 + D-SSIM + L2 into dL_dpixels.
// Layout of dm_buf: 3 contiguous [C, H, W] planes of size total_elems = W * H * C.

inline void ssim11_fwd_core(
    float mu1, float mu2, float s11, float s22, float s12,
    float inv_w, float C1, float C2,
    thread float& out_ssim, thread float& out_dmu1, thread float& out_ds11, thread float& out_ds12)
{
    const float sigma1_sq = s11 - mu1 * mu1;
    const float sigma2_sq = s22 - mu2 * mu2;
    const float sigma12 = s12 - mu1 * mu2;
    const float C = 2.0f * mu1 * mu2 + C1;
    const float D = 2.0f * sigma12 + C2;
    const float A = mu1 * mu1 + mu2 * mu2 + C1;
    const float B = sigma1_sq + sigma2_sq + C2;
    const float inv_ab = 1.0f / (A * B);
    const float cd_ab2 = (C * D) * inv_ab * inv_ab;
    out_ssim = (C * D) * inv_ab;
    out_ds11 = (-cd_ab2 * A) * inv_w;
    out_ds12 = (2.0f * C * inv_ab) * inv_w;
    out_dmu1 = (2.0f * mu2 * (D - C) * inv_ab + 2.0f * mu1 * (A - B) * cd_ab2) * inv_w;
}

kernel void loss_ssim11_forward_fp32(
    device const float* pred           [[buffer(0)]],
    device const float* target         [[buffer(1)]],
    device half* dm_buf                [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    constant LossUniforms& u           [[buffer(4)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup float h_p[18][16];
    threadgroup float h_t[18][16];
    threadgroup float h_pp[18][16];
    threadgroup float h_tt[18][16];
    threadgroup float h_pt[18][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = target[idx];
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float sp = 0.0f, st = 0.0f, spp = 0.0f, stt = 0.0f, spt = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            const float p = s_pred[hy][hx + dx];
            const float t = s_targ[hy][hx + dx];
            sp += w * p;
            st += w * t;
            spp += w * p * p;
            stt += w * t * t;
            spt += w * p * t;
        }
        h_p[hy][hx] = sp;
        h_t[hy][hx] = st;
        h_pp[hy][hx] = spp;
        h_tt[hy][hx] = stt;
        h_pt[hy][hx] = spt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
        const int lx = int(local_xy.x);
        const int ly = int(local_xy.y);
        for (int dy = 0; dy < 11; ++dy) {
            const float w = kSsim11W[dy];
            const int sy = ly + dy;
            mu1 += w * h_p[sy][lx];
            mu2 += w * h_t[sy][lx];
            s11 += w * h_pp[sy][lx];
            s22 += w * h_tt[sy][lx];
            s12 += w * h_pt[sy][lx];
        }
        float ssim, d_mu1, d_s11, d_s12;
        ssim11_fwd_core(mu1, mu2, s11, s22, s12, 1.0f, u.C1, u.C2, ssim, d_mu1, d_s11, d_s12);
        const uint64_t idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        dm_buf[idx] = half(clamp(d_mu1, -65000.0f, 65000.0f));
        dm_buf[total_elems + idx] = half(clamp(d_s11, -65000.0f, 65000.0f));
        dm_buf[2u * total_elems + idx] = half(clamp(d_s12, -65000.0f, 65000.0f));

        const float diff = s_pred[ly + 5][lx + 5] - s_targ[ly + 5][lx + 5];
        pix_loss = u.lambda_l1 * fabs(diff)
                 + u.lambda_dssim * (1.0f - ssim)
                 + u.lambda_l2 * (diff * diff);
        pix_mse = diff * diff;
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tl = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float tm = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (tl != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], tl * u.inv_count, memory_order_relaxed);
        if (tm != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], tm * u.inv_count, memory_order_relaxed);
    }
}

kernel void loss_ssim11_forward_u8(
    device const float* pred           [[buffer(0)]],
    device const uchar* target         [[buffer(1)]],
    device half* dm_buf                [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    constant LossUniforms& u           [[buffer(4)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup float h_p[18][16];
    threadgroup float h_t[18][16];
    threadgroup float h_pp[18][16];
    threadgroup float h_tt[18][16];
    threadgroup float h_pt[18][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            pv = pred[idx];
            tv = float(target[idx]) * kInv255;
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float sp = 0.0f, st = 0.0f, spp = 0.0f, stt = 0.0f, spt = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            const float p = s_pred[hy][hx + dx];
            const float t = s_targ[hy][hx + dx];
            sp += w * p;
            st += w * t;
            spp += w * p * p;
            stt += w * t * t;
            spt += w * p * t;
        }
        h_p[hy][hx] = sp;
        h_t[hy][hx] = st;
        h_pp[hy][hx] = spp;
        h_tt[hy][hx] = stt;
        h_pt[hy][hx] = spt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
        const int lx = int(local_xy.x);
        const int ly = int(local_xy.y);
        for (int dy = 0; dy < 11; ++dy) {
            const float w = kSsim11W[dy];
            const int sy = ly + dy;
            mu1 += w * h_p[sy][lx];
            mu2 += w * h_t[sy][lx];
            s11 += w * h_pp[sy][lx];
            s22 += w * h_tt[sy][lx];
            s12 += w * h_pt[sy][lx];
        }
        float ssim, d_mu1, d_s11, d_s12;
        ssim11_fwd_core(mu1, mu2, s11, s22, s12, 1.0f, u.C1, u.C2, ssim, d_mu1, d_s11, d_s12);
        const uint64_t idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        dm_buf[idx] = half(clamp(d_mu1, -65000.0f, 65000.0f));
        dm_buf[total_elems + idx] = half(clamp(d_s11, -65000.0f, 65000.0f));
        dm_buf[2u * total_elems + idx] = half(clamp(d_s12, -65000.0f, 65000.0f));

        const float diff = s_pred[ly + 5][lx + 5] - s_targ[ly + 5][lx + 5];
        pix_loss = u.lambda_l1 * fabs(diff)
                 + u.lambda_dssim * (1.0f - ssim)
                 + u.lambda_l2 * (diff * diff);
        pix_mse = diff * diff;
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tl = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float tm = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (tl != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], tl * u.inv_count, memory_order_relaxed);
        if (tm != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], tm * u.inv_count, memory_order_relaxed);
    }
}

kernel void loss_ssim11_forward_masked_fp32(
    device const float* pred           [[buffer(0)]],
    device const float* target         [[buffer(1)]],
    device half* dm_buf                [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    device const uchar* mask           [[buffer(4)]],
    constant LossUniforms& u           [[buffer(5)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup uchar s_mask[18][26];
    threadgroup float h_p[18][16];
    threadgroup float h_t[18][16];
    threadgroup float h_pp[18][16];
    threadgroup float h_tt[18][16];
    threadgroup float h_pt[18][16];
    threadgroup float h_m[18][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 0u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            if (mask[p_local] != 0u) {
                mv = 1u;
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = target[idx];
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float sp = 0.0f, st = 0.0f, spp = 0.0f, stt = 0.0f, spt = 0.0f, sm = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            const float m = float(s_mask[hy][hx + dx]);
            const float wm = w * m;
            const float p = s_pred[hy][hx + dx];
            const float t = s_targ[hy][hx + dx];
            sm += wm;
            sp += wm * p;
            st += wm * t;
            spp += wm * p * p;
            stt += wm * t * t;
            spt += wm * p * t;
        }
        h_p[hy][hx] = sp;
        h_t[hy][hx] = st;
        h_pp[hy][hx] = spp;
        h_tt[hy][hx] = stt;
        h_pt[hy][hx] = spt;
        h_m[hy][hx] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        const uint64_t idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        const int lx = int(local_xy.x);
        const int ly = int(local_xy.y);
        if (s_mask[ly + 5][lx + 5] == 0u) {
            dm_buf[idx] = half(0.0f);
            dm_buf[total_elems + idx] = half(0.0f);
            dm_buf[2u * total_elems + idx] = half(0.0f);
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f, sum_w = 0.0f;
            for (int dy = 0; dy < 11; ++dy) {
                const float w = kSsim11W[dy];
                const int sy = ly + dy;
                sum_w += w * h_m[sy][lx];
                mu1 += w * h_p[sy][lx];
                mu2 += w * h_t[sy][lx];
                s11 += w * h_pp[sy][lx];
                s22 += w * h_tt[sy][lx];
                s12 += w * h_pt[sy][lx];
            }
            const float inv_w = 1.0f / max(sum_w, 1.0e-8f);
            mu1 *= inv_w; mu2 *= inv_w;
            s11 *= inv_w; s22 *= inv_w; s12 *= inv_w;
            float ssim, d_mu1, d_s11, d_s12;
            ssim11_fwd_core(mu1, mu2, s11, s22, s12, inv_w, u.C1, u.C2, ssim, d_mu1, d_s11, d_s12);
            dm_buf[idx] = half(clamp(d_mu1, -65000.0f, 65000.0f));
            dm_buf[total_elems + idx] = half(clamp(d_s11, -65000.0f, 65000.0f));
            dm_buf[2u * total_elems + idx] = half(clamp(d_s12, -65000.0f, 65000.0f));

            const float diff = s_pred[ly + 5][lx + 5] - s_targ[ly + 5][lx + 5];
            pix_loss = u.lambda_l1 * fabs(diff)
                     + u.lambda_dssim * (1.0f - ssim)
                     + u.lambda_l2 * (diff * diff);
            pix_mse = diff * diff;
        }
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tl = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float tm = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (tl != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], tl * u.inv_count, memory_order_relaxed);
        if (tm != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], tm * u.inv_count, memory_order_relaxed);
    }
}

kernel void loss_ssim11_forward_masked_u8(
    device const float* pred           [[buffer(0)]],
    device const uchar* target         [[buffer(1)]],
    device half* dm_buf                [[buffer(2)]],
    device atomic<float>* loss_mse_out [[buffer(3)]],
    device const uchar* mask           [[buffer(4)]],
    constant LossUniforms& u           [[buffer(5)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint3 local_xy                     [[thread_position_in_threadgroup]],
    uint local_rank                    [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float s_pred[18][26];
    threadgroup float s_targ[18][26];
    threadgroup uchar s_mask[18][26];
    threadgroup float h_p[18][16];
    threadgroup float h_t[18][16];
    threadgroup float h_pp[18][16];
    threadgroup float h_tt[18][16];
    threadgroup float h_pt[18][16];
    threadgroup float h_m[18][16];
    threadgroup float sg_loss[4];
    threadgroup float sg_mse[4];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float pv = 0.0f, tv = 0.0f;
        uchar mv = 0u;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t p_local = uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            if (mask[p_local] != 0u) {
                mv = 1u;
                const uint64_t idx = c_base + p_local;
                pv = pred[idx];
                tv = float(target[idx]) * kInv255;
            }
        }
        s_pred[ly][lx] = pv;
        s_targ[ly][lx] = tv;
        s_mask[ly][lx] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float sp = 0.0f, st = 0.0f, spp = 0.0f, stt = 0.0f, spt = 0.0f, sm = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            const float m = float(s_mask[hy][hx + dx]);
            const float wm = w * m;
            const float p = s_pred[hy][hx + dx];
            const float t = s_targ[hy][hx + dx];
            sm += wm;
            sp += wm * p;
            st += wm * t;
            spp += wm * p * p;
            stt += wm * t * t;
            spt += wm * p * t;
        }
        h_p[hy][hx] = sp;
        h_t[hy][hx] = st;
        h_pp[hy][hx] = spp;
        h_tt[hy][hx] = stt;
        h_pt[hy][hx] = spt;
        h_m[hy][hx] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    float pix_loss = 0.0f;
    float pix_mse = 0.0f;

    if (valid_ch && cx < W && cy < H) {
        const uint64_t idx = c_base + uint64_t(cy) * uint64_t(W) + uint64_t(cx);
        const int lx = int(local_xy.x);
        const int ly = int(local_xy.y);
        if (s_mask[ly + 5][lx + 5] == 0u) {
            dm_buf[idx] = half(0.0f);
            dm_buf[total_elems + idx] = half(0.0f);
            dm_buf[2u * total_elems + idx] = half(0.0f);
        } else {
            float mu1 = 0.0f, mu2 = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f, sum_w = 0.0f;
            for (int dy = 0; dy < 11; ++dy) {
                const float w = kSsim11W[dy];
                const int sy = ly + dy;
                sum_w += w * h_m[sy][lx];
                mu1 += w * h_p[sy][lx];
                mu2 += w * h_t[sy][lx];
                s11 += w * h_pp[sy][lx];
                s22 += w * h_tt[sy][lx];
                s12 += w * h_pt[sy][lx];
            }
            const float inv_w = 1.0f / max(sum_w, 1.0e-8f);
            mu1 *= inv_w; mu2 *= inv_w;
            s11 *= inv_w; s22 *= inv_w; s12 *= inv_w;
            float ssim, d_mu1, d_s11, d_s12;
            ssim11_fwd_core(mu1, mu2, s11, s22, s12, inv_w, u.C1, u.C2, ssim, d_mu1, d_s11, d_s12);
            dm_buf[idx] = half(clamp(d_mu1, -65000.0f, 65000.0f));
            dm_buf[total_elems + idx] = half(clamp(d_s11, -65000.0f, 65000.0f));
            dm_buf[2u * total_elems + idx] = half(clamp(d_s12, -65000.0f, 65000.0f));

            const float diff = s_pred[ly + 5][lx + 5] - s_targ[ly + 5][lx + 5];
            pix_loss = u.lambda_l1 * fabs(diff)
                     + u.lambda_dssim * (1.0f - ssim)
                     + u.lambda_l2 * (diff * diff);
            pix_mse = diff * diff;
        }
    }

    const float sl = simd_sum(pix_loss);
    const float sm = simd_sum(pix_mse);
    if (lane == 0u) { sg_loss[sg_id] = sl; sg_mse[sg_id] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_rank == 0u) {
        const float tl = (sg_loss[0] + sg_loss[1]) + (sg_loss[2] + sg_loss[3]);
        const float tm = (sg_mse[0] + sg_mse[1]) + (sg_mse[2] + sg_mse[3]);
        if (tl != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[0], tl * u.inv_count, memory_order_relaxed);
        if (tm != 0.0f) atomic_fetch_add_explicit(&loss_mse_out[1], tm * u.inv_count, memory_order_relaxed);
    }
}

kernel void loss_ssim11_backward_fp32(
    device const float* pred        [[buffer(0)]],
    device const float* target      [[buffer(1)]],
    device const half* dm_buf       [[buffer(2)]],
    device float* dL_dpixels        [[buffer(3)]],
    device const uchar* mask        [[buffer(4)]],
    constant LossUniforms& u        [[buffer(5)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]])
{
    threadgroup float s_mu1[18][26];
    threadgroup float s_s11[18][26];
    threadgroup float s_s12[18][26];
    threadgroup float h_mu1[18][16];
    threadgroup float h_s11[18][16];
    threadgroup float h_s12[18][16];

    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            v0 = float(dm_buf[idx]);
            v1 = float(dm_buf[total_elems + idx]);
            v2 = float(dm_buf[2u * total_elems + idx]);
        }
        s_mu1[ly][lx] = v0;
        s_s11[ly][lx] = v1;
        s_s12[ly][lx] = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            a0 += w * s_mu1[hy][hx + dx];
            a1 += w * s_s11[hy][hx + dx];
            a2 += w * s_s12[hy][hx + dx];
        }
        h_mu1[hy][hx] = a0;
        h_s11[hy][hx] = a1;
        h_s12[hy][hx] = a2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    if (!valid_ch || cx >= W || cy >= H) return;
    const uint64_t p_local = uint64_t(cy) * uint64_t(W) + uint64_t(cx);
    const uint64_t p_idx = c_base + p_local;
    if (u.pad != 0u && mask[p_local] == 0u) {
        dL_dpixels[p_idx] = 0.0f;
        return;
    }

    float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
    const int lx = int(local_xy.x);
    const int ly = int(local_xy.y);
    for (int dy = 0; dy < 11; ++dy) {
        const float w = kSsim11W[dy];
        const int sy = ly + dy;
        f_mu1 += w * h_mu1[sy][lx];
        f_s11 += w * h_s11[sy][lx];
        f_s12 += w * h_s12[sy][lx];
    }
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

kernel void loss_ssim11_backward_u8(
    device const float* pred        [[buffer(0)]],
    device const uchar* target      [[buffer(1)]],
    device const half* dm_buf       [[buffer(2)]],
    device float* dL_dpixels        [[buffer(3)]],
    device const uchar* mask        [[buffer(4)]],
    constant LossUniforms& u        [[buffer(5)]],
    uint3 gid                       [[thread_position_in_grid]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint3 local_xy                  [[thread_position_in_threadgroup]],
    uint local_rank                 [[thread_index_in_threadgroup]])
{
    threadgroup float s_mu1[18][26];
    threadgroup float s_s11[18][26];
    threadgroup float s_s12[18][26];
    threadgroup float h_mu1[18][16];
    threadgroup float h_s11[18][16];
    threadgroup float h_s12[18][16];

    constexpr float kInv255 = 1.0f / 255.0f;
    const int W = int(u.width);
    const int H = int(u.height);
    const int tile_x = int(tg_id.x * IGS_BLOCK_X);
    const int tile_y = int(tg_id.y * IGS_BLOCK_Y);
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t total_elems = plane * uint64_t(u.channels);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const bool valid_ch = (gid.z < u.channels);

    for (uint32_t i = local_rank; i < 468u; i += IGS_BLOCK_SIZE) {
        const int ly = int(i / 26u);
        const int lx = int(i - uint32_t(ly) * 26u);
        const int gx = tile_x + lx - 5;
        const int gy = tile_y + ly - 5;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        if (valid_ch && gx >= 0 && gx < W && gy >= 0 && gy < H) {
            const uint64_t idx = c_base + uint64_t(gy) * uint64_t(W) + uint64_t(gx);
            v0 = float(dm_buf[idx]);
            v1 = float(dm_buf[total_elems + idx]);
            v2 = float(dm_buf[2u * total_elems + idx]);
        }
        s_mu1[ly][lx] = v0;
        s_s11[ly][lx] = v1;
        s_s12[ly][lx] = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = local_rank; i < 288u; i += IGS_BLOCK_SIZE) {
        const int hy = int(i / 16u);
        const int hx = int(i - uint32_t(hy) * 16u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int dx = 0; dx < 11; ++dx) {
            const float w = kSsim11W[dx];
            a0 += w * s_mu1[hy][hx + dx];
            a1 += w * s_s11[hy][hx + dx];
            a2 += w * s_s12[hy][hx + dx];
        }
        h_mu1[hy][hx] = a0;
        h_s11[hy][hx] = a1;
        h_s12[hy][hx] = a2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cx = tile_x + int(local_xy.x);
    const int cy = tile_y + int(local_xy.y);
    if (!valid_ch || cx >= W || cy >= H) return;
    const uint64_t p_local = uint64_t(cy) * uint64_t(W) + uint64_t(cx);
    const uint64_t p_idx = c_base + p_local;
    if (u.pad != 0u && mask[p_local] == 0u) {
        dL_dpixels[p_idx] = 0.0f;
        return;
    }

    float f_mu1 = 0.0f, f_s11 = 0.0f, f_s12 = 0.0f;
    const int lx = int(local_xy.x);
    const int ly = int(local_xy.y);
    for (int dy = 0; dy < 11; ++dy) {
        const float w = kSsim11W[dy];
        const int sy = ly + dy;
        f_mu1 += w * h_mu1[sy][lx];
        f_s11 += w * h_s11[sy][lx];
        f_s12 += w * h_s12[sy][lx];
    }
    const float p = pred[p_idx];
    const float t = float(target[p_idx]) * kInv255;
    const float diff = p - t;
    const float sign_diff = (diff > 0.0f ? 1.0f : 0.0f) - (diff < 0.0f ? 1.0f : 0.0f);
    const float d_ssim_dp = f_mu1 + 2.0f * p * f_s11 + t * f_s12;
    dL_dpixels[p_idx] = u.inv_count * (
        u.lambda_l1 * sign_diff
        - u.lambda_dssim * d_ssim_dp
        + 2.0f * u.lambda_l2 * diff);
}
