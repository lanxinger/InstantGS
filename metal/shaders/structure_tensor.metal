#include "shader_types.h"

struct StBlurUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    int32_t radius;
};

struct StResampleUniforms {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t channels;
    uint32_t normalize_by_max;
    uint32_t pad0;
    uint32_t pad1;
};

struct StBlendUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t st_w[4];
    uint32_t st_h[4];
    uint32_t band_w[3];
    uint32_t band_h[3];
    float wl_sq_inv[4];
};

inline int st_reflect(int x, int size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) {
        if (x < 0) x = -x;
        if (x >= size) x = 2 * size - 2 - x;
    }
    return x;
}

inline float st_bilinear(device const float* img, uint32_t c_base, uint32_t w, uint32_t h, float sx, float sy) {
    const float cx = clamp(sx, 0.0f, float(w - 1u));
    const float cy = clamp(sy, 0.0f, float(h - 1u));
    const int x0 = int(floor(cx));
    const int y0 = int(floor(cy));
    const int x1 = min(x0 + 1, int(w - 1u));
    const int y1 = min(y0 + 1, int(h - 1u));
    const float lx = cx - float(x0);
    const float ly = cy - float(y0);
    const float v00 = img[c_base + uint32_t(y0) * w + uint32_t(x0)];
    const float v01 = img[c_base + uint32_t(y0) * w + uint32_t(x1)];
    const float v10 = img[c_base + uint32_t(y1) * w + uint32_t(x0)];
    const float v11 = img[c_base + uint32_t(y1) * w + uint32_t(x1)];
    return mix(mix(v00, v01, lx), mix(v10, v11, lx), ly);
}

kernel void st_gaussian_blur_h(
    device const float* input     [[buffer(0)]],
    device const float* weights   [[buffer(1)]],
    device float* output          [[buffer(2)]],
    constant StBlurUniforms& u    [[buffer(3)]],
    uint3 gid                     [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height || gid.z >= u.channels) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t row = uint64_t(gid.z) * plane + uint64_t(gid.y) * uint64_t(u.width);
    const int cx = int(gid.x);
    const int W = int(u.width);
    float acc = 0.0f;
    for (int k = -u.radius; k <= u.radius; ++k) {
        acc += weights[k + u.radius] * input[row + uint32_t(st_reflect(cx + k, W))];
    }
    output[row + gid.x] = acc;
}

kernel void st_gaussian_blur_v(
    device const float* input     [[buffer(0)]],
    device const float* weights   [[buffer(1)]],
    device float* output          [[buffer(2)]],
    constant StBlurUniforms& u    [[buffer(3)]],
    uint3 gid                     [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height || gid.z >= u.channels) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t c_base = uint64_t(gid.z) * plane;
    const int cy = int(gid.y);
    const int H = int(u.height);
    float acc = 0.0f;
    for (int k = -u.radius; k <= u.radius; ++k) {
        acc += weights[k + u.radius] * input[c_base + uint64_t(st_reflect(cy + k, H)) * uint64_t(u.width) + gid.x];
    }
    output[c_base + uint64_t(gid.y) * uint64_t(u.width) + gid.x] = acc;
}

kernel void st_sobel_tensor(
    device const float* smooth       [[buffer(0)]],
    device float* tensor_out         [[buffer(1)]],
    device atomic_uint* max_trace_u  [[buffer(2)]],
    constant StBlurUniforms& u       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const int W = int(u.width), H = int(u.height);
    const uint64_t plane = uint64_t(W) * uint64_t(H);
    const int cx = int(gid.x), cy = int(gid.y);
    float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;

    for (uint32_t c = 0; c < u.channels; ++c) {
        const uint64_t c_base = uint64_t(c) * plane;
        float ix = 0.0f, iy = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int yy = cy + dy;
            if (yy < 0 || yy >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = cx + dx;
                if (xx < 0 || xx >= W) continue;
                const float v = smooth[c_base + uint64_t(yy) * uint64_t(W) + uint32_t(xx)];
                ix += float(dx) * ((dy == 0) ? 2.0f : 1.0f) * v;
                iy += float(dy) * ((dx == 0) ? 2.0f : 1.0f) * v;
            }
        }
        sxx += ix * ix;
        sxy += ix * iy;
        syy += iy * iy;
    }

    const uint64_t p = uint64_t(cy) * uint64_t(W) + uint32_t(cx);
    tensor_out[p] = sxx;
    tensor_out[plane + p] = sxy;
    tensor_out[2u * plane + p] = syy;

    const float trace = sxx + syy;
    if (trace > 0.0f) {
        atomic_fetch_max_explicit(max_trace_u, as_type<uint32_t>(trace), memory_order_relaxed);
    }
}

kernel void st_downsample_bilinear(
    device const float* input      [[buffer(0)]],
    device float* output           [[buffer(1)]],
    device const uint32_t* max_u   [[buffer(2)]],
    constant StResampleUniforms& u [[buffer(3)]],
    uint3 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= u.out_w || gid.y >= u.out_h || gid.z >= u.channels) return;
    const float sx = (float(u.in_w) / float(u.out_w)) * (float(gid.x) + 0.5f) - 0.5f;
    const float sy = (float(u.in_h) / float(u.out_h)) * (float(gid.y) + 0.5f) - 0.5f;
    const uint32_t in_base = gid.z * u.in_w * u.in_h;
    float v = st_bilinear(input, in_base, u.in_w, u.in_h, sx, sy);
    if (u.normalize_by_max != 0u) {
        const float m = as_type<float>(max_u[0]);
        v *= (m > 1.0e-12f) ? (1.0f / m) : 0.0f;
    }
    output[(gid.z * u.out_h + gid.y) * u.out_w + gid.x] = v;
}

kernel void st_band_response(
    device const float* cur        [[buffer(0)]],
    device const float* next       [[buffer(1)]],
    device float* out_band         [[buffer(2)]],
    constant StResampleUniforms& u [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= u.out_w || gid.y >= u.out_h) return;
    const uint32_t plane = u.out_w * u.out_h;
    const uint32_t p = gid.y * u.out_w + gid.x;
    const float sx = (float(u.in_w) / float(u.out_w)) * (float(gid.x) + 0.5f) - 0.5f;
    const float sy = (float(u.in_h) / float(u.out_h)) * (float(gid.y) + 0.5f) - 0.5f;
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < u.channels; ++c) {
        const float a = cur[c * plane + p];
        const float b = (u.in_w == u.out_w && u.in_h == u.out_h)
            ? next[c * plane + p]
            : st_bilinear(next, c * u.in_w * u.in_h, u.in_w, u.in_h, sx, sy);
        const float d = a - b;
        sum_sq += d * d;
    }
    out_band[p] = sqrt(sum_sq);
}

kernel void st_multiscale_blend(
    device const float* orig       [[buffer(0)]],
    device const float* presmooth  [[buffer(1)]],
    device const float* st0        [[buffer(2)]],
    device const float* st1        [[buffer(3)]],
    device const float* st2        [[buffer(4)]],
    device const float* st3        [[buffer(5)]],
    device const float* band1      [[buffer(6)]],
    device const float* band2      [[buffer(7)]],
    device const float* band3      [[buffer(8)]],
    device float* out_map          [[buffer(9)]],
    constant StBlendUniforms& u    [[buffer(10)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint32_t W = u.width, H = u.height;
    const uint32_t plane = W * H;
    const uint32_t p = gid.y * W + gid.x;

    // Level 0 band = ||orig - presmooth||_2.
    float d2 = 0.0f;
    for (uint32_t c = 0; c < 3u; ++c) {
        const float d = orig[c * plane + p] - presmooth[c * plane + p];
        d2 += d * d;
    }
    const float b0 = sqrt(d2);

    float sum_xx = 0.0f, sum_xy = 0.0f, sum_yy = 0.0f, sum_w = 0.0f;

    device const float* sts[4] = {st0, st1, st2, st3};
    device const float* bands[3] = {band1, band2, band3};
    for (int lvl = 0; lvl < 4; ++lvl) {
        const uint32_t lw = u.st_w[lvl], lh = u.st_h[lvl];
        const float sx = (float(lw) / float(W)) * (float(gid.x) + 0.5f) - 0.5f;
        const float sy = (float(lh) / float(H)) * (float(gid.y) + 0.5f) - 0.5f;
        const uint32_t lp = lw * lh;
        const float txx = st_bilinear(sts[lvl], 0u, lw, lh, sx, sy);
        const float txy = st_bilinear(sts[lvl], lp, lw, lh, sx, sy);
        const float tyy = st_bilinear(sts[lvl], 2u * lp, lw, lh, sx, sy);

        float b = b0;
        if (lvl > 0) {
            const uint32_t bw = u.band_w[lvl - 1], bh = u.band_h[lvl - 1];
            const float bx = (float(bw) / float(W)) * (float(gid.x) + 0.5f) - 0.5f;
            const float by = (float(bh) / float(H)) * (float(gid.y) + 0.5f) - 0.5f;
            b = st_bilinear(bands[lvl - 1], 0u, bw, bh, bx, by);
        }
        const float w = b * b * b;
        const float trace = txx + tyy + 1.0e-6f;
        const float sc = w * u.wl_sq_inv[lvl] / trace;
        sum_xx += txx * sc;
        sum_xy += txy * sc;
        sum_yy += tyy * sc;
        sum_w += w;
    }

    const float inv_w = 1.0f / (sum_w + 1.0e-6f);
    const float Txx = sum_xx * inv_w;
    const float Txy = sum_xy * inv_w;
    const float Tyy = sum_yy * inv_w;
    const float disc = (Txx - Tyy) * (Txx - Tyy) + 4.0f * Txy * Txy;
    const float lambda_max = 0.5f * ((Txx + Tyy) + sqrt(max(0.0f, disc)));
    out_map[p] = sqrt(max(0.0f, lambda_max));
}

kernel void st_u8_to_f32(
    device const uchar* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant uint32_t& count   [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= count) return;
    dst[gid] = float(src[gid]) * (1.0f / 255.0f);
}

// --- Wave 5: Mask-aware normalized-convolution structure tensor helpers ---

kernel void st_init_masked_u8(
    device const uchar* src    [[buffer(0)]],
    device const uchar* mask   [[buffer(1)]],
    device float* dst_rgb      [[buffer(2)]],
    device float* dst_w        [[buffer(3)]],
    constant StBlurUniforms& u [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    const bool valid = (mask[p] != 0u);
    dst_w[p] = valid ? 1.0f : 0.0f;
    for (uint32_t c = 0; c < u.channels; ++c) {
        dst_rgb[uint64_t(c) * plane + p] = valid ? (float(src[uint64_t(c) * plane + p]) * (1.0f / 255.0f)) : 0.0f;
    }
}

kernel void st_init_masked_f32(
    device const float* src    [[buffer(0)]],
    device const uchar* mask   [[buffer(1)]],
    device float* dst_rgb      [[buffer(2)]],
    device float* dst_w        [[buffer(3)]],
    constant StBlurUniforms& u [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    const bool valid = (mask[p] != 0u);
    dst_w[p] = valid ? 1.0f : 0.0f;
    for (uint32_t c = 0; c < u.channels; ++c) {
        dst_rgb[uint64_t(c) * plane + p] = valid ? src[uint64_t(c) * plane + p] : 0.0f;
    }
}

kernel void st_normalize_masked(
    device float* rgb            [[buffer(0)]],
    device const float* w_blur   [[buffer(1)]],
    device const float* gate_w   [[buffer(2)]],
    constant StBlurUniforms& u   [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint64_t plane = uint64_t(u.width) * uint64_t(u.height);
    const uint64_t p = uint64_t(gid.y) * uint64_t(u.width) + uint64_t(gid.x);
    const float gw = gate_w[p];
    const float wb = w_blur[p];
    const float inv = (gw > 0.0f && wb > 1.0e-6f) ? (1.0f / wb) : 0.0f;
    for (uint32_t c = 0; c < u.channels; ++c) {
        rgb[uint64_t(c) * plane + p] *= inv;
    }
}

kernel void st_sobel_tensor_masked(
    device const float* smooth       [[buffer(0)]],
    device const float* mask_w       [[buffer(1)]],
    device float* tensor_out         [[buffer(2)]],
    device float* valid_out          [[buffer(3)]],
    device atomic_uint* max_trace_u  [[buffer(4)]],
    constant StBlurUniforms& u       [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const int W = int(u.width), H = int(u.height);
    const uint64_t plane = uint64_t(W) * uint64_t(H);
    const int cx = int(gid.x), cy = int(gid.y);
    const uint64_t p = uint64_t(cy) * uint64_t(W) + uint32_t(cx);

    bool all_valid = true;
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = cy + dy;
        if (yy < 0 || yy >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = cx + dx;
            if (xx < 0 || xx >= W) continue;
            if (mask_w[uint64_t(yy) * uint64_t(W) + uint32_t(xx)] <= 0.0f) {
                all_valid = false;
            }
        }
    }
    if (!all_valid) {
        tensor_out[p] = 0.0f;
        tensor_out[plane + p] = 0.0f;
        tensor_out[2u * plane + p] = 0.0f;
        valid_out[p] = 0.0f;
        return;
    }

    float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
    for (uint32_t c = 0; c < u.channels; ++c) {
        const uint64_t c_base = uint64_t(c) * plane;
        float ix = 0.0f, iy = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int yy = cy + dy;
            if (yy < 0 || yy >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = cx + dx;
                if (xx < 0 || xx >= W) continue;
                const float v = smooth[c_base + uint64_t(yy) * uint64_t(W) + uint32_t(xx)];
                ix += float(dx) * ((dy == 0) ? 2.0f : 1.0f) * v;
                iy += float(dy) * ((dx == 0) ? 2.0f : 1.0f) * v;
            }
        }
        sxx += ix * ix;
        sxy += ix * iy;
        syy += iy * iy;
    }

    tensor_out[p] = sxx;
    tensor_out[plane + p] = sxy;
    tensor_out[2u * plane + p] = syy;
    valid_out[p] = 1.0f;

    const float trace = sxx + syy;
    if (trace > 0.0f) {
        atomic_fetch_max_explicit(max_trace_u, as_type<uint32_t>(trace), memory_order_relaxed);
    }
}
