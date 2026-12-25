#include "shader_types.h"

constant uint32_t kSogTileK = 16u;
constant uint32_t kSogMaxDim = 45u;

// Wave 10: Tiled GPU k-means assignment (zero M x K distance matrix).
// Supports both Level-1 coarse (is_batched=0: 1 TG = 64 threads over all points, shared [0, k_total))
// and Level-2 batched fine (is_batched=1: 1 TG = 64-point chunk inside one bucket, shared [k_lo, k_hi)).
kernel void sog_kmeans_assign_tiled(
    device const float* X                [[buffer(0)]],
    device const float* C                [[buffer(1)]],
    device const uint32_t* chunk_meta    [[buffer(2)]],  // [num_chunks * 3]: (start, count, bucket_id)
    device const uint32_t* bucket_meta   [[buffer(3)]],  // [num_buckets * 2]: (k_lo, k_count)
    device uint32_t* out_labels          [[buffer(4)]],
    constant SogKmeansUniforms& u        [[buffer(5)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    threadgroup float s_c[kSogTileK * kSogMaxDim];
    const uint32_t dim = min(u.dim, kSogMaxDim);

    uint32_t pt_idx = 0u;
    bool valid = false;
    uint32_t k_lo = 0u;
    uint32_t k_count = u.k_total;

    if (u.is_batched != 0u) {
        const uint32_t c_start = chunk_meta[tg_id * 3u + 0u];
        const uint32_t c_count = chunk_meta[tg_id * 3u + 1u];
        const uint32_t b_id    = chunk_meta[tg_id * 3u + 2u];
        k_lo    = bucket_meta[b_id * 2u + 0u];
        k_count = bucket_meta[b_id * 2u + 1u];
        if (tid < c_count) {
            pt_idx = c_start + tid;
            valid = (pt_idx < u.num_points);
        }
    } else {
        pt_idx = tg_id * 64u + tid;
        valid = (pt_idx < u.num_points);
    }

    float x[kSogMaxDim];
    if (valid) {
        const uint64_t x_off = uint64_t(pt_idx) * uint64_t(u.dim);
        for (uint32_t d = 0u; d < dim; ++d) {
            x[d] = X[x_off + uint64_t(d)];
        }
    }

    float best_d = INFINITY;
    uint32_t best_k = 0u;

    for (uint32_t kt = 0u; kt < k_count; kt += kSogTileK) {
        const uint32_t tile_n = min(kSogTileK, k_count - kt);
        const uint32_t total_load = tile_n * dim;
        for (uint32_t i = tid; i < total_load; i += 64u) {
            const uint32_t lk = i / dim;
            const uint32_t ld = i - lk * dim;
            s_c[lk * kSogMaxDim + ld] = C[uint64_t(k_lo + kt + lk) * uint64_t(u.dim) + uint64_t(ld)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            for (uint32_t lk = 0u; lk < tile_n; ++lk) {
                float d2 = 0.0f;
                const uint32_t c_base = lk * kSogMaxDim;
                for (uint32_t d = 0u; d < dim; ++d) {
                    const float diff = x[d] - s_c[c_base + d];
                    d2 = fma(diff, diff, d2);
                }
                if (d2 < best_d) {
                    best_d = d2;
                    best_k = kt + lk;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        out_labels[pt_idx] = best_k;
    }
}

inline uint64_t sog_split_by_3(uint32_t a) {
    uint64_t x = uint64_t(a) & 0x1FFFFFull;
    x = (x | (x << 32u)) & 0x1F00000000FFFFull;
    x = (x | (x << 16u)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8u))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4u))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2u))  & 0x1249249249249249ull;
    return x;
}

kernel void sog_compute_morton_63(
    device const float* means3D   [[buffer(0)]],
    device uint64_t* codes        [[buffer(1)]],
    device uint32_t* indices      [[buffer(2)]],
    constant MortonUniforms& u    [[buffer(3)]],
    uint idx                      [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const float sx = max(u.max_x - u.min_x, 1.0e-6f);
    const float sy = max(u.max_y - u.min_y, 1.0e-6f);
    const float sz = max(u.max_z - u.min_z, 1.0e-6f);
    const float nx = clamp((means3D[idx * 3u + 0u] - u.min_x) / sx, 0.0f, 1.0f);
    const float ny = clamp((means3D[idx * 3u + 1u] - u.min_y) / sy, 0.0f, 1.0f);
    const float nz = clamp((means3D[idx * 3u + 2u] - u.min_z) / sz, 0.0f, 1.0f);
    const uint32_t ix = uint32_t(min(2097151.0f, nx * 2097151.0f));
    const uint32_t iy = uint32_t(min(2097151.0f, ny * 2097151.0f));
    const uint32_t iz = uint32_t(min(2097151.0f, nz * 2097151.0f));
    codes[idx] = sog_split_by_3(ix) | (sog_split_by_3(iy) << 1u) | (sog_split_by_3(iz) << 2u);
    indices[idx] = idx;
}

inline float sog_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = exp(x);
    return z / (1.0f + z);
}

inline float sog_inv_sigmoid(float p) {
    const float c = clamp(p, 1.0f / 510.0f, 1.0f - 1.0f / 510.0f);
    return log(c / (1.0f - c));
}

// GPU mass-preserving Morton-window Gaussian decimation (matches CPU decimate_gaussians).
kernel void sog_decimate_merge(
    device const uint32_t* order         [[buffer(0)]],
    device const float* in_means         [[buffer(1)]],
    device const float* in_scales        [[buffer(2)]],
    device const float* in_rots          [[buffer(3)]],
    device const float* in_op_logit      [[buffer(4)]],
    device const float* in_op_lin        [[buffer(5)]],
    device const float* in_dc            [[buffer(6)]],
    device const float* in_rest          [[buffer(7)]],
    device float* out_means              [[buffer(8)]],
    device float* out_scales             [[buffer(9)]],
    device float* out_rots               [[buffer(10)]],
    device float* out_op_logit           [[buffer(11)]],
    device float* out_op_lin             [[buffer(12)]],
    device float* out_dc                 [[buffer(13)]],
    device float* out_rest               [[buffer(14)]],
    device atomic_uint* any_over_unity   [[buffer(15)]],
    constant SogDecimateUniforms& u      [[buffer(16)]],
    uint t                               [[thread_position_in_grid]])
{
    if (t >= u.num_out) return;
    const uint64_t lo = (uint64_t(t) * uint64_t(u.num_in)) / uint64_t(u.num_out);
    const uint64_t hi = (uint64_t(t + 1u) * uint64_t(u.num_in)) / uint64_t(u.num_out);

    const float3 p_ref = (lo < hi)
        ? float3(in_means[3u * order[lo] + 0u], in_means[3u * order[lo] + 1u], in_means[3u * order[lo] + 2u])
        : float3(0.0f);
    float w_sum = 0.0f;
    float mass_sum = 0.0f;
    float3 mu_rel = float3(0.0f);
    float3 dc = float3(0.0f);

    for (uint64_t idx = lo; idx < hi; ++idx) {
        const uint32_t g = order[idx];
        const float a = max(0.0f, (u.has_op_lin != 0u) ? in_op_lin[g] : sog_sigmoid(in_op_logit[g]));
        const float s0 = in_scales[3u * g + 0u];
        const float s1 = in_scales[3u * g + 1u];
        const float s2 = in_scales[3u * g + 2u];
        const float log_area = max(s0, s1) + max(min(s0, s1), s2);
        const float area = exp(clamp(log_area, -40.0f, 20.0f));
        const float w = max(1.0e-8f, a * sqrt(area));
        w_sum += w;
        mass_sum += a * area;
        const float3 p_g = float3(in_means[3u * g + 0u], in_means[3u * g + 1u], in_means[3u * g + 2u]);
        mu_rel += w * (p_g - p_ref);
        dc += w * float3(in_dc[3u * g + 0u], in_dc[3u * g + 1u], in_dc[3u * g + 2u]);
    }
    const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    mu_rel *= inv_w;
    const float3 mu = p_ref + mu_rel;
    dc *= inv_w;
    out_means[3u * t + 0u] = mu.x;
    out_means[3u * t + 1u] = mu.y;
    out_means[3u * t + 2u] = mu.z;
    out_dc[3u * t + 0u] = dc.x;
    out_dc[3u * t + 1u] = dc.y;
    out_dc[3u * t + 2u] = dc.z;

    float A[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (u.has_rest != 0u) {
        for (uint32_t k = 0u; k < IGS_SH_REST_VALUES; ++k) {
            out_rest[uint64_t(t) * IGS_SH_REST_VALUES + k] = 0.0f;
        }
    }

    for (uint64_t idx = lo; idx < hi; ++idx) {
        const uint32_t g = order[idx];
        const float a = max(0.0f, (u.has_op_lin != 0u) ? in_op_lin[g] : sog_sigmoid(in_op_logit[g]));
        const float s0 = in_scales[3u * g + 0u];
        const float s1 = in_scales[3u * g + 1u];
        const float s2 = in_scales[3u * g + 2u];
        const float log_area = max(s0, s1) + max(min(s0, s1), s2);
        const float area = exp(clamp(log_area, -40.0f, 20.0f));
        const float w = max(1.0e-8f, a * sqrt(area));

        float4 q = float4(in_rots[4u * g + 0u], in_rots[4u * g + 1u], in_rots[4u * g + 2u], in_rots[4u * g + 3u]);
        const float qn2 = dot(q, q);
        if (qn2 > 0.0f) q *= rsqrt(qn2);
        else q = float4(1.0f, 0.0f, 0.0f, 0.0f);
        const float qr = q.x, qx = q.y, qy = q.z, qz = q.w;
        const float3 r0 = float3(1.0f - 2.0f*(qy*qy + qz*qz), 2.0f*(qx*qy + qr*qz), 2.0f*(qx*qz - qr*qy));
        const float3 r1 = float3(2.0f*(qx*qy - qr*qz), 1.0f - 2.0f*(qx*qx + qz*qz), 2.0f*(qy*qz + qr*qx));
        const float3 r2 = float3(2.0f*(qx*qz + qr*qy), 2.0f*(qy*qz - qr*qx), 1.0f - 2.0f*(qx*qx + qy*qy));
        const float sv0 = exp(clamp(2.0f * s0, -40.0f, 20.0f));
        const float sv1 = exp(clamp(2.0f * s1, -40.0f, 20.0f));
        const float sv2 = (u.is_2dgs != 0u) ? 0.0f : exp(clamp(2.0f * s2, -40.0f, 20.0f));
        const float3 p_g = float3(in_means[3u * g + 0u], in_means[3u * g + 1u], in_means[3u * g + 2u]);
        const float3 dm = (p_g - p_ref) - mu_rel;

        const float rows[3][3] = {{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}};
        const float s2a[3] = {sv0, sv1, sv2};
        const float dmv[3] = {dm.x, dm.y, dm.z};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float cv = dmv[r] * dmv[c];
                for (int k = 0; k < 3; ++k) cv += s2a[k] * rows[k][r] * rows[k][c];
                A[r][c] += w * cv;
            }
        }
        if (u.has_rest != 0u) {
            const float wn = w * inv_w;
            const uint64_t sb = uint64_t(g) * IGS_SH_REST_VALUES;
            const uint64_t db = uint64_t(t) * IGS_SH_REST_VALUES;
            for (uint32_t k = 0u; k < IGS_SH_REST_VALUES; ++k) {
                out_rest[db + k] += wn * in_rest[sb + k];
            }
        }
    }

    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            A[r][c] *= inv_w;
    A[0][1] = A[1][0] = 0.5f * (A[0][1] + A[1][0]);
    A[0][2] = A[2][0] = 0.5f * (A[0][2] + A[2][0]);
    A[1][2] = A[2][1] = 0.5f * (A[1][2] + A[2][1]);

    float V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int it = 0; it < 20; ++it) {
        int p = 0, q = 1;
        float mx = fabs(A[0][1]);
        if (fabs(A[0][2]) > mx) { mx = fabs(A[0][2]); p = 0; q = 2; }
        if (fabs(A[1][2]) > mx) { mx = fabs(A[1][2]); p = 1; q = 2; }
        const float diag_scale = fabs(A[0][0]) + fabs(A[1][1]) + fabs(A[2][2]);
        if (mx <= max(1.0e-30f, 1.0e-7f * diag_scale)) break;
        const float app = A[p][p], aqq = A[q][q], apq = A[p][q];
        const float tau = (aqq - app) / (2.0f * apq);
        const float tt = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))
                                       : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
        const float cc = rsqrt(1.0f + tt * tt);
        const float ss = tt * cc;
        A[p][p] = app - tt * apq;
        A[q][q] = aqq + tt * apq;
        A[p][q] = A[q][p] = 0.0f;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const float akp = A[k][p], akq = A[k][q];
            A[k][p] = A[p][k] = cc * akp - ss * akq;
            A[k][q] = A[q][k] = ss * akp + cc * akq;
        }
        for (int k = 0; k < 3; ++k) {
            const float vkp = V[k][p], vkq = V[k][q];
            V[k][p] = cc * vkp - ss * vkq;
            V[k][q] = ss * vkp + cc * vkq;
        }
    }

    float evals[3] = {max(A[0][0], 1.0e-24f), max(A[1][1], 1.0e-24f), max(A[2][2], 1.0e-24f)};
    // Sort descending so axis 2 is always the smallest (flattened axis for 2DGS).
    for (int i = 0; i < 2; ++i) {
        int best = i;
        for (int j = i + 1; j < 3; ++j) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            const float te = evals[i]; evals[i] = evals[best]; evals[best] = te;
            for (int k = 0; k < 3; ++k) {
                const float tv = V[k][i]; V[k][i] = V[k][best]; V[k][best] = tv;
            }
        }
    }
    const float det = V[0][0] * (V[1][1]*V[2][2] - V[1][2]*V[2][1])
                    - V[0][1] * (V[1][0]*V[2][2] - V[1][2]*V[2][0])
                    + V[0][2] * (V[1][0]*V[2][1] - V[1][1]*V[2][0]);
    if (det < 0.0f) {
        for (int k = 0; k < 3; ++k) V[k][2] = -V[k][2];
    }

    // Standard rotation matrix V -> quaternion (w, x, y, z) matching preprocess.metal.
    const float tr = V[0][0] + V[1][1] + V[2][2];
    float qw, qx, qy, qz;
    if (tr > 0.0f) {
        const float S = sqrt(tr + 1.0f) * 2.0f;
        qw = 0.25f * S; qx = (V[2][1] - V[1][2]) / S; qy = (V[0][2] - V[2][0]) / S; qz = (V[1][0] - V[0][1]) / S;
    } else if (V[0][0] > V[1][1] && V[0][0] > V[2][2]) {
        const float S = sqrt(1.0f + V[0][0] - V[1][1] - V[2][2]) * 2.0f;
        qw = (V[2][1] - V[1][2]) / S; qx = 0.25f * S; qy = (V[0][1] + V[1][0]) / S; qz = (V[0][2] + V[2][0]) / S;
    } else if (V[1][1] > V[2][2]) {
        const float S = sqrt(1.0f + V[1][1] - V[0][0] - V[2][2]) * 2.0f;
        qw = (V[0][2] - V[2][0]) / S; qx = (V[0][1] + V[1][0]) / S; qy = 0.25f * S; qz = (V[1][2] + V[2][1]) / S;
    } else {
        const float S = sqrt(1.0f + V[2][2] - V[0][0] - V[1][1]) * 2.0f;
        qw = (V[1][0] - V[0][1]) / S; qx = (V[0][2] + V[2][0]) / S; qy = (V[1][2] + V[2][1]) / S; qz = 0.25f * S;
    }
    const float qinv = rsqrt(max(qw*qw + qx*qx + qy*qy + qz*qz, 1.0e-24f)) * ((qw < 0.0f) ? -1.0f : 1.0f);
    out_rots[4u * t + 0u] = qw * qinv;
    out_rots[4u * t + 1u] = qx * qinv;
    out_rots[4u * t + 2u] = qy * qinv;
    out_rots[4u * t + 3u] = qz * qinv;

    const float ls0 = 0.5f * log(evals[0]);
    const float ls1 = 0.5f * log(evals[1]);
    const float ls2 = (u.is_2dgs != 0u) ? min(-12.0f, min(ls0, ls1) - 6.0f) : (0.5f * log(evals[2]));
    out_scales[3u * t + 0u] = ls0;
    out_scales[3u * t + 1u] = ls1;
    out_scales[3u * t + 2u] = ls2;

    const float area_merged = exp(clamp(max(ls0, ls1) + max(min(ls0, ls1), ls2), -40.0f, 20.0f));
    const float a_merged = clamp(mass_sum / max(area_merged, 1.0e-12f), 1.0e-4f, 1.5625f);
    out_op_lin[t] = a_merged;
    out_op_logit[t] = sog_inv_sigmoid(min(1.0f, a_merged));
    if (a_merged > 1.0f) {
        atomic_store_explicit(any_over_unity, 1u, memory_order_relaxed);
    }
}
