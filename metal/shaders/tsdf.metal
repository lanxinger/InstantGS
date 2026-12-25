#include "shader_types.h"

// Integrates one view's expected depth [H, W] and RGB [3, H, W] into a 3D TSDF voxel grid.
// tsdf_buf: [res_z * res_y * res_x] signed distance in [-1, 1] (normalized by trunc_dist).
// weight_buf: [res_z * res_y * res_x] accumulated weight.
// rgb_buf: [res_z * res_y * res_x * 3] accumulated weighted RGB (divide by weight at extraction).
kernel void tsdf_integrate(
    device const float* depth_map    [[buffer(0)]],
    device const float* rgb_chw      [[buffer(1)]],
    device float* tsdf_buf           [[buffer(2)]],
    device float* weight_buf         [[buffer(3)]],
    device float* rgb_buf            [[buffer(4)]],
    constant TSDFUniforms& u         [[buffer(5)]],
    uint3 gid                        [[thread_position_in_grid]])
{
    if (gid.x >= u.res_x || gid.y >= u.res_y || gid.z >= u.res_z) return;

    const float wx = u.origin[0] + (float(gid.x) + 0.5f) * u.voxel_size;
    const float wy = u.origin[1] + (float(gid.y) + 0.5f) * u.voxel_size;
    const float wz = u.origin[2] + (float(gid.z) + 0.5f) * u.voxel_size;

    // World -> camera (viewmatrix is W2C^T row-major).
    const float pz = u.viewmatrix[2] * wx + u.viewmatrix[6] * wy + u.viewmatrix[10] * wz + u.viewmatrix[14];
    if (!(pz > IGS_NEAR_PLANE) || (u.max_depth > 0.0f && pz > u.max_depth)) return;
    const float px = u.viewmatrix[0] * wx + u.viewmatrix[4] * wy + u.viewmatrix[8] * wz + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * wx + u.viewmatrix[5] * wy + u.viewmatrix[9] * wz + u.viewmatrix[13];

    const float inv_z = 1.0f / pz;
    const float uf = u.focal_x * (px * inv_z) + u.cx;
    const float vf = u.focal_y * (py * inv_z) + u.cy;
    const int xi = int(floor(uf + 0.5f));
    const int yi = int(floor(vf + 0.5f));
    if (xi < 0 || xi >= int(u.width) || yi < 0 || yi >= int(u.height)) return;

    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p_idx = uint64_t(yi) * uint64_t(u.width) + uint64_t(xi);
    const float d_meas = depth_map[p_idx];
    if (!(d_meas > IGS_NEAR_PLANE) || !isfinite(d_meas)) return;
    if (u.max_depth > 0.0f && d_meas > u.max_depth) return;

    const float sdf = d_meas - pz;
    if (sdf < -u.trunc_dist) return;
    const float tsdf_val = min(1.0f, sdf / max(u.trunc_dist, 1.0e-6f));

    const uint64_t vidx = (uint64_t(gid.z) * uint64_t(u.res_y) + uint64_t(gid.y)) * uint64_t(u.res_x) + uint64_t(gid.x);
    const float w_old = weight_buf[vidx];
    const float w_new = w_old + 1.0f;
    tsdf_buf[vidx] = (tsdf_buf[vidx] * w_old + tsdf_val) / w_new;
    weight_buf[vidx] = w_new;

    const uint64_t cidx = vidx * 3u;
    const float r = clamp(rgb_chw[p_idx], 0.0f, 1.0f);
    const float g = clamp(rgb_chw[plane + p_idx], 0.0f, 1.0f);
    const float b = clamp(rgb_chw[2u * plane + p_idx], 0.0f, 1.0f);
    rgb_buf[cidx + 0u] = (rgb_buf[cidx + 0u] * w_old + r) / w_new;
    rgb_buf[cidx + 1u] = (rgb_buf[cidx + 1u] * w_old + g) / w_new;
    rgb_buf[cidx + 2u] = (rgb_buf[cidx + 2u] * w_old + b) / w_new;
}
