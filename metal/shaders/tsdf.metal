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

// --- Wave 11: Multi-View Photo-Projected UV Texture Baking ---

struct MeshDepthVSOut {
    float4 position [[position]];
    float z_cam;
};

vertex MeshDepthVSOut mesh_depth_vs(
    device const packed_float3* verts [[buffer(0)]],
    constant MeshDepthUniforms& u     [[buffer(1)]],
    uint vid                          [[vertex_id]])
{
    const float3 p = float3(verts[vid]);
    const float px = u.viewmatrix[0] * p.x + u.viewmatrix[4] * p.y + u.viewmatrix[8]  * p.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p.x + u.viewmatrix[5] * p.y + u.viewmatrix[9]  * p.z + u.viewmatrix[13];
    const float pz = u.viewmatrix[2] * p.x + u.viewmatrix[6] * p.y + u.viewmatrix[10] * p.z + u.viewmatrix[14];

    // Homogeneous clip coordinates matching pixel centers (uf = fx*px/pz + cx, vf = fy*py/pz + cy)
    // and Metal [0, 1] depth range [near_z, far_z] with perspective-correct w = pz.
    const float fw = float(max(u.width, 1u));
    const float fh = float(max(u.height, 1u));
    const float x_num = 2.0f * (u.focal_x * px + (u.cx + 0.5f) * pz) - fw * pz;
    const float y_num = fh * pz - 2.0f * (u.focal_y * py + (u.cy + 0.5f) * pz);
    const float inv_range = 1.0f / max(u.far_z - u.near_z, 1.0e-5f);
    const float z_clip = u.far_z * (pz - u.near_z) * inv_range;

    MeshDepthVSOut out;
    out.position = float4(x_num / fw, y_num / fh, z_clip, pz);
    out.z_cam = pz;
    return out;
}

fragment float mesh_depth_fs(MeshDepthVSOut in [[stage_in]]) {
    return in.z_cam;
}

inline float sample_rgb_plane_f32(device const float* img, uint32_t W, uint32_t H,
                                  uint32_t c, int x0, int y0, float fx, float fy) {
    const uint64_t plane = uint64_t(W) * uint64_t(H);
    const uint64_t base = uint64_t(c) * plane;
    const float v00 = img[base + uint64_t(y0) * W + uint64_t(x0)];
    const float v10 = img[base + uint64_t(y0) * W + uint64_t(x0 + 1)];
    const float v01 = img[base + uint64_t(y0 + 1) * W + uint64_t(x0)];
    const float v11 = img[base + uint64_t(y0 + 1) * W + uint64_t(x0 + 1)];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

inline float sample_rgb_plane_u8(device const uint8_t* img, uint32_t W, uint32_t H,
                                 uint32_t c, int x0, int y0, float fx, float fy) {
    const uint64_t plane = uint64_t(W) * uint64_t(H);
    const uint64_t base = uint64_t(c) * plane;
    const float v00 = float(img[base + uint64_t(y0) * W + uint64_t(x0)]);
    const float v10 = float(img[base + uint64_t(y0) * W + uint64_t(x0 + 1)]);
    const float v01 = float(img[base + uint64_t(y0 + 1) * W + uint64_t(x0)]);
    const float v11 = float(img[base + uint64_t(y0 + 1) * W + uint64_t(x0 + 1)]);
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy) * (1.0f / 255.0f);
}

kernel void mesh_project_view_atlas(
    device const float4* atlas_pos       [[buffer(0)]],
    device const float4* atlas_norm      [[buffer(1)]],
    texture2d<float, access::read> z_tex [[texture(0)]],
    device const uint8_t* img_u8         [[buffer(2)]],
    device const float* img_f32          [[buffer(3)]],
    device const uint8_t* mask_u8        [[buffer(4)]],
    device float4* atlas_rgb_acc         [[buffer(5)]],
    constant MeshProjectUniforms& u      [[buffer(6)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    if (gid.x >= u.atlas_res || gid.y >= u.atlas_res) return;
    const uint64_t idx = uint64_t(gid.y) * uint64_t(u.atlas_res) + uint64_t(gid.x);
    const float4 ap = atlas_pos[idx];
    if (!(ap.w > 0.0f)) return;

    const float3 p = ap.xyz;
    const float px = u.viewmatrix[0] * p.x + u.viewmatrix[4] * p.y + u.viewmatrix[8]  * p.z + u.viewmatrix[12];
    const float py = u.viewmatrix[1] * p.x + u.viewmatrix[5] * p.y + u.viewmatrix[9]  * p.z + u.viewmatrix[13];
    const float pz = u.viewmatrix[2] * p.x + u.viewmatrix[6] * p.y + u.viewmatrix[10] * p.z + u.viewmatrix[14];
    if (!(pz > IGS_NEAR_PLANE)) return;

    const float3 cam_p = float3(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
    const float3 v_dir = normalize(cam_p - p);
    const float3 nrm = atlas_norm[idx].xyz;
    const float cos_t = dot(nrm, v_dir);
    if (cos_t < u.min_cos) return;

    const float inv_z = 1.0f / pz;
    const float uf = u.focal_x * (px * inv_z) + u.cx;
    const float vf = u.focal_y * (py * inv_z) + u.cy;
    if (uf < 1.0f || vf < 1.0f || uf > float(u.width) - 2.0f || vf > float(u.height) - 2.0f) return;

    const int x0 = int(floor(uf));
    const int y0 = int(floor(vf));
    const float fx = uf - float(x0);
    const float fy = vf - float(y0);

    if (u.has_mask != 0u) {
        if (mask_u8[uint64_t(y0) * u.width + uint64_t(x0)] <= 127u ||
            mask_u8[uint64_t(y0) * u.width + uint64_t(x0 + 1)] <= 127u ||
            mask_u8[uint64_t(y0 + 1) * u.width + uint64_t(x0)] <= 127u ||
            mask_u8[uint64_t(y0 + 1) * u.width + uint64_t(x0 + 1)] <= 127u) {
            return;
        }
    }

    const uint2 zcoord = uint2(uint(clamp(int(floor(uf + 0.5f)), 0, int(u.width) - 1)),
                               uint(clamp(int(floor(vf + 0.5f)), 0, int(u.height) - 1)));
    const float z_occ = z_tex.read(zcoord).x;
    if (!(z_occ > 0.0f) || pz > z_occ + max(0.015f * pz, u.depth_eps)) return;

    const float bx = min(uf, float(u.width - 1u) - uf) / max(1.0f, 0.05f * float(u.width));
    const float by = min(vf, float(u.height - 1u) - vf) / max(1.0f, 0.05f * float(u.height));
    const float bf = clamp(min(bx, by), 0.05f, 1.0f);
    const float c2 = cos_t * cos_t;
    const float w = (c2 * c2) * bf / max(pz * pz, 1.0e-4f);

    float3 rgb;
    if (u.is_u8 != 0u) {
        rgb.x = sample_rgb_plane_u8(img_u8, u.width, u.height, 0u, x0, y0, fx, fy);
        rgb.y = sample_rgb_plane_u8(img_u8, u.width, u.height, 1u, x0, y0, fx, fy);
        rgb.z = sample_rgb_plane_u8(img_u8, u.width, u.height, 2u, x0, y0, fx, fy);
    } else {
        rgb.x = sample_rgb_plane_f32(img_f32, u.width, u.height, 0u, x0, y0, fx, fy);
        rgb.y = sample_rgb_plane_f32(img_f32, u.width, u.height, 1u, x0, y0, fx, fy);
        rgb.z = sample_rgb_plane_f32(img_f32, u.width, u.height, 2u, x0, y0, fx, fy);
    }
    rgb = clamp(rgb, 0.0f, 1.0f);

    const float4 prev = atlas_rgb_acc[idx];
    atlas_rgb_acc[idx] = float4(prev.xyz + rgb * w, prev.w + w);
}
