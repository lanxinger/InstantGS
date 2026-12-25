#include "shader_types.h"

inline float rgb_luma(float3 c) {
    return clamp(0.299f * c.x + 0.587f * c.y + 0.114f * c.z, 0.0f, 1.0f);
}

inline uint64_t bg_offset(uint32_t view_idx, uint32_t l, uint32_t y, uint32_t x,
                          uint32_t gw, uint32_t gh, uint32_t gl) {
    return ((((uint64_t(view_idx) * uint64_t(gl) + uint64_t(l)) * uint64_t(gh) + uint64_t(y))
             * uint64_t(gw) + uint64_t(x)) * 12u);
}

inline void bg_trilinear_coords(
    uint32_t px, uint32_t py, float luma, constant BilaGridUniforms& u,
    thread uint32_t& x0, thread uint32_t& x1, thread float& fx,
    thread uint32_t& y0, thread uint32_t& y1, thread float& fy,
    thread uint32_t& l0, thread uint32_t& l1, thread float& fl,
    thread bool& l_in_range)
{
    const float ux = (u.width > 1u) ? (float(px) / float(u.width - 1u)) * float(u.grid_w - 1u) : 0.0f;
    const float uy = (u.height > 1u) ? (float(py) / float(u.height - 1u)) * float(u.grid_h - 1u) : 0.0f;
    const float ul_raw = luma * float(u.grid_l - 1u);
    l_in_range = (luma > 0.0f && luma < 1.0f);
    const float ul = clamp(ul_raw, 0.0f, float(u.grid_l - 1u));

    x0 = min(uint32_t(floor(ux)), u.grid_w - 1u);
    y0 = min(uint32_t(floor(uy)), u.grid_h - 1u);
    l0 = min(uint32_t(floor(ul)), u.grid_l - 1u);
    x1 = min(x0 + 1u, u.grid_w - 1u);
    y1 = min(y0 + 1u, u.grid_h - 1u);
    l1 = min(l0 + 1u, u.grid_l - 1u);
    fx = ux - float(x0);
    fy = uy - float(y0);
    fl = ul - float(l0);
}

kernel void bilagrid_forward(
    device const float* grids        [[buffer(0)]],
    device const float* pred_raw     [[buffer(1)]],
    device float* pred_out           [[buffer(2)]],
    constant BilaGridUniforms& u     [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    const float3 rgb = float3(pred_raw[p], pred_raw[plane + p], pred_raw[2u * plane + p]);
    const float luma = rgb_luma(rgb);

    uint32_t x0, x1, y0, y1, l0, l1;
    float fx, fy, fl;
    bool l_in;
    bg_trilinear_coords(gid.x, gid.y, luma, u, x0, x1, fx, y0, y1, fy, l0, l1, fl, l_in);

    float A[12];
    for (int k = 0; k < 12; ++k) A[k] = 0.0f;

    const float wx[2] = {1.0f - fx, fx};
    const float wy[2] = {1.0f - fy, fy};
    const float wl[2] = {1.0f - fl, fl};
    const uint32_t xs[2] = {x0, x1};
    const uint32_t ys[2] = {y0, y1};
    const uint32_t ls[2] = {l0, l1};

    for (int il = 0; il < 2; ++il) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int ix = 0; ix < 2; ++ix) {
                const float w = wx[ix] * wy[iy] * wl[il];
                const uint64_t off = bg_offset(u.view_idx, ls[il], ys[iy], xs[ix], u.grid_w, u.grid_h, u.grid_l);
                for (int k = 0; k < 12; ++k) A[k] += w * grids[off + uint64_t(k)];
            }
        }
    }

    const float r = A[0] * rgb.x + A[1] * rgb.y + A[2] * rgb.z + A[3];
    const float g = A[4] * rgb.x + A[5] * rgb.y + A[6] * rgb.z + A[7];
    const float b = A[8] * rgb.x + A[9] * rgb.y + A[10] * rgb.z + A[11];
    pred_out[p] = r;
    pred_out[plane + p] = g;
    pred_out[2u * plane + p] = b;
}

kernel void bilagrid_backward(
    device const float* grids        [[buffer(0)]],
    device const float* pred_raw     [[buffer(1)]],
    device const float* dL_dout      [[buffer(2)]],
    device float* dL_draw            [[buffer(3)]],
    device atomic<float>* grid_grad  [[buffer(4)]],
    constant BilaGridUniforms& u     [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    const float3 rgb = float3(pred_raw[p], pred_raw[plane + p], pred_raw[2u * plane + p]);
    const float3 gout = float3(dL_dout[p], dL_dout[plane + p], dL_dout[2u * plane + p]);
    const float raw_luma = 0.299f * rgb.x + 0.587f * rgb.y + 0.114f * rgb.z;
    const float luma = clamp(raw_luma, 0.0f, 1.0f);

    uint32_t x0, x1, y0, y1, l0, l1;
    float fx, fy, fl;
    bool l_in;
    bg_trilinear_coords(gid.x, gid.y, luma, u, x0, x1, fx, y0, y1, fy, l0, l1, fl, l_in);
    const bool luma_active = (raw_luma > 0.0f && raw_luma < 1.0f);

    const float wx[2] = {1.0f - fx, fx};
    const float wy[2] = {1.0f - fy, fy};
    const float wl[2] = {1.0f - fl, fl};
    const uint32_t xs[2] = {x0, x1};
    const uint32_t ys[2] = {y0, y1};
    const uint32_t ls[2] = {l0, l1};

    float A[12];
    float dA_dfl[12];
    for (int k = 0; k < 12; ++k) { A[k] = 0.0f; dA_dfl[k] = 0.0f; }

    const float gmat[12] = {
        gout.x * rgb.x, gout.x * rgb.y, gout.x * rgb.z, gout.x,
        gout.y * rgb.x, gout.y * rgb.y, gout.y * rgb.z, gout.y,
        gout.z * rgb.x, gout.z * rgb.y, gout.z * rgb.z, gout.z
    };

    for (int il = 0; il < 2; ++il) {
        const float dl_sign = (il == 0) ? -1.0f : 1.0f;
        for (int iy = 0; iy < 2; ++iy) {
            for (int ix = 0; ix < 2; ++ix) {
                const float wxy = wx[ix] * wy[iy];
                const float w = wxy * wl[il];
                const uint64_t off = bg_offset(u.view_idx, ls[il], ys[iy], xs[ix], u.grid_w, u.grid_h, u.grid_l);
                for (int k = 0; k < 12; ++k) {
                    const float gv = grids[off + uint64_t(k)];
                    A[k] += w * gv;
                    dA_dfl[k] += (wxy * dl_sign) * gv;
                    const float dg = w * gmat[k];
                    if (dg != 0.0f) {
                        atomic_fetch_add_explicit(&grid_grad[off - bg_offset(u.view_idx, 0u, 0u, 0u, u.grid_w, u.grid_h, u.grid_l) + uint64_t(k)],
                                                  dg, memory_order_relaxed);
                    }
                }
            }
        }
    }

    // Direct affine transpose term A^T * gout.
    float3 gin = float3(
        A[0] * gout.x + A[4] * gout.y + A[8] * gout.z,
        A[1] * gout.x + A[5] * gout.y + A[9] * gout.z,
        A[2] * gout.x + A[6] * gout.y + A[10] * gout.z);

    // Exact trilinear luminance-guidance chain-rule term: dL/dluma * d(luma)/d(rgb).
    if (luma_active && (l1 != l0)) {
        float dL_dfl = 0.0f;
        for (int k = 0; k < 12; ++k) dL_dfl += dA_dfl[k] * gmat[k];
        const float dL_dluma = dL_dfl * float(u.grid_l - 1u);
        gin += dL_dluma * float3(0.299f, 0.587f, 0.114f);
    }

    dL_draw[p] = gin.x;
    dL_draw[plane + p] = gin.y;
    dL_draw[2u * plane + p] = gin.z;
}

inline uint64_t bg_local_off(uint32_t ll, uint32_t yy, uint32_t xx, uint32_t k,
                             uint32_t gw, uint32_t gh) {
    return (((uint64_t(ll) * uint64_t(gh) + uint64_t(yy)) * uint64_t(gw) + uint64_t(xx)) * 12u) + uint64_t(k);
}

// 3D total-variation (squared finite difference) smoothness gradient added into view's grid_grad.
kernel void bilagrid_tv_grad(
    device const float* grids        [[buffer(0)]],
    device float* grid_grad          [[buffer(1)]],
    constant BilaGridUniforms& u     [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    const uint32_t total = u.grid_w * u.grid_h * u.grid_l * 12u;
    if (gid >= total || u.tv_weight <= 0.0f) return;

    const uint32_t k = gid % 12u;
    const uint32_t v = gid / 12u;
    const uint32_t x = v % u.grid_w;
    const uint32_t y = (v / u.grid_w) % u.grid_h;
    const uint32_t l = v / (u.grid_w * u.grid_h);

    const uint64_t base = bg_offset(u.view_idx, 0u, 0u, 0u, u.grid_w, u.grid_h, u.grid_l);
    const float c = grids[base + uint64_t(gid)];
    float grad = 0.0f;
    if (x > 0u)             grad += (c - grids[base + bg_local_off(l, y, x - 1u, k, u.grid_w, u.grid_h)]);
    if (x + 1u < u.grid_w)  grad += (c - grids[base + bg_local_off(l, y, x + 1u, k, u.grid_w, u.grid_h)]);
    if (y > 0u)             grad += (c - grids[base + bg_local_off(l, y - 1u, x, k, u.grid_w, u.grid_h)]);
    if (y + 1u < u.grid_h)  grad += (c - grids[base + bg_local_off(l, y + 1u, x, k, u.grid_w, u.grid_h)]);
    if (l > 0u)             grad += (c - grids[base + bg_local_off(l - 1u, y, x, k, u.grid_w, u.grid_h)]);
    if (l + 1u < u.grid_l)  grad += (c - grids[base + bg_local_off(l + 1u, y, x, k, u.grid_w, u.grid_h)]);

    const float scale = (2.0f * u.tv_weight) / float(total);
    grid_grad[gid] += grad * scale;
}

kernel void bilagrid_adam_step(
    device float* grids              [[buffer(0)]],
    device float* m_buf              [[buffer(1)]],
    device float* v_buf              [[buffer(2)]],
    device const float* grad_buf     [[buffer(3)]],
    constant AdamUniforms& u         [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= u.count) return;
    const float g = grad_buf[gid];
    const float m = u.beta1 * m_buf[gid] + (1.0f - u.beta1) * g;
    const float v = u.beta2 * v_buf[gid] + (1.0f - u.beta2) * g * g;
    m_buf[gid] = m;
    v_buf[gid] = v;
    const float m_hat = m * u.inv_bc1;
    const float v_hat_sqrt = sqrt(v) * u.inv_bc2_sqrt;
    grids[gid] -= u.lr * m_hat / (v_hat_sqrt + u.eps);
}
