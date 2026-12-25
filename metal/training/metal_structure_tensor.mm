#include "metal/training/metal_structure_tensor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace igs_metal {
namespace {

struct StBlurUniforms {
    uint32_t width, height, channels;
    int32_t radius;
};

struct StResampleUniforms {
    uint32_t in_w, in_h, out_w, out_h, channels, normalize_by_max, pad0, pad1;
};

struct StBlendUniforms {
    uint32_t width, height;
    uint32_t st_w[4], st_h[4];
    uint32_t band_w[3], band_h[3];
    float wl_sq_inv[4];
};

MetalBuffer make_gaussian_weights(MetalContext& ctx, int radius, double sigma) {
    const int size = 2 * radius + 1;
    std::vector<float> w(static_cast<size_t>(size));
    double sum = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double v = std::exp(-double(k * k) / (2.0 * sigma * sigma));
        w[static_cast<size_t>(k + radius)] = static_cast<float>(v);
        sum += v;
    }
    for (float& v : w) v = static_cast<float>(double(v) / sum);
    MetalBuffer buf = ctx.make_buffer(w.size() * sizeof(float));
    std::memcpy(buf.data(), w.data(), w.size() * sizeof(float));
    return buf;
}

int blur_radius_for(uint32_t w, uint32_t h, double sigma) {
    const int ideal = static_cast<int>(std::ceil(3.0 * sigma));
    const int max_r = std::max(1, static_cast<int>(std::min(w, h)) - 1);
    return std::clamp(ideal, 1, std::min(max_r, 12));
}

void encode_blur(MetalContext& ctx, void* cb, const MetalBuffer& src, MetalBuffer& tmp, MetalBuffer& dst,
                 uint32_t w, uint32_t h, uint32_t c, double sigma) {
    const int r = blur_radius_for(w, h, sigma);
    MetalBuffer weights = make_gaussian_weights(ctx, r, sigma);
    const size_t bytes = static_cast<size_t>(w) * h * c * sizeof(float);
    tmp.resize(ctx.mtl_device(), bytes);
    dst.resize(ctx.mtl_device(), bytes);
    StBlurUniforms bu{w, h, c, r};
    ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                         {{src.mtl_buffer(), 0}, {weights.mtl_buffer(), 0}, {tmp.mtl_buffer(), 0}},
                         {{&bu, sizeof(bu)}},
                         w, h, c, 16, 8, 1);
    ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                         {{tmp.mtl_buffer(), 0}, {weights.mtl_buffer(), 0}, {dst.mtl_buffer(), 0}},
                         {{&bu, sizeof(bu)}},
                         w, h, c, 16, 8, 1);
}

void encode_downsample_blur(MetalContext& ctx, void* cb, const MetalBuffer& src,
                            uint32_t in_w, uint32_t in_h, uint32_t c,
                            double sigma, const MetalBuffer& max_u, bool norm_max,
                            MetalBuffer& out, uint32_t& out_w, uint32_t& out_h) {
    const uint32_t max_scale = std::max<uint32_t>(1u, std::min({static_cast<uint32_t>(std::floor(sigma)),
                                                                in_w / 4u, in_h / 4u}));
    const uint32_t scale = std::max(1u, max_scale);
    out_w = std::max(4u, in_w / scale);
    out_h = std::max(4u, in_h / scale);
    const double ds_sigma = std::max(0.5, sigma / (double(in_h) / double(out_h)));

    MetalBuffer ds = ctx.make_buffer(static_cast<size_t>(out_w) * out_h * c * sizeof(float));
    MetalBuffer tmp = ctx.make_buffer(static_cast<size_t>(out_w) * out_h * c * sizeof(float));
    out.resize(ctx.mtl_device(), static_cast<size_t>(out_w) * out_h * c * sizeof(float));

    StResampleUniforms ru{in_w, in_h, out_w, out_h, c, norm_max ? 1u : 0u, 0u, 0u};
    ctx.dispatch_compute(cb, "st_downsample_bilinear",
                         {{src.mtl_buffer(), 0}, {ds.mtl_buffer(), 0}, {max_u.mtl_buffer(), 0}},
                         {{&ru, sizeof(ru)}},
                         out_w, out_h, c, 16, 8, 1);
    encode_blur(ctx, cb, ds, tmp, out, out_w, out_h, c, ds_sigma);
}

}  // namespace

void compute_structure_tensor_map(
    MetalContext& ctx,
    const MetalBuffer& img_chw,
    uint32_t width, uint32_t height,
    MetalBuffer& out_st_map,
    const MetalBuffer* mask_u8) {
    void* dev = ctx.mtl_device();
    const size_t plane_bytes = static_cast<size_t>(width) * height * sizeof(float);
    const size_t rgb_bytes = plane_bytes * 3u;
    out_st_map.resize(dev, plane_bytes);

    constexpr std::array<double, 4> kScales = {1.0, 1.5, 2.25, 3.375};

    MetalBuffer tmp_rgb = ctx.make_buffer(rgb_bytes);
    MetalBuffer presmooth = ctx.make_buffer(rgb_bytes);
    MetalBuffer base_tensor = ctx.make_buffer(rgb_bytes);
    MetalBuffer max_trace = ctx.make_buffer(sizeof(uint32_t));
    max_trace.data_as<uint32_t>()[0] = 0u;

    std::array<MetalBuffer, 4> st_levels;
    std::array<uint32_t, 4> st_w{}, st_h{};
    std::array<MetalBuffer, 3> band_levels;
    std::array<uint32_t, 3> band_w{}, band_h{};

    std::vector<MetalBuffer> keep_alive;
    keep_alive.reserve(80);

    const bool use_mask = (mask_u8 != nullptr && mask_u8->valid());
    const bool is_u8 = (img_chw.size_bytes() == static_cast<size_t>(width) * height * 3u);

    void* cb = ctx.begin_command_buffer();
    MetalBuffer f32_input, base_w, tensor_w;
    const MetalBuffer* img_src = &img_chw;
    if (use_mask) {
        f32_input.resize(dev, rgb_bytes);
        base_w.resize(dev, plane_bytes);
        tensor_w.resize(dev, plane_bytes);
        StBlurUniforms iu{width, height, 3u, 0};
        ctx.dispatch_compute(cb, is_u8 ? "st_init_masked_u8" : "st_init_masked_f32",
                             {img_chw.binding(), mask_u8->binding(), f32_input.binding(), base_w.binding()},
                             {{&iu, sizeof(iu)}},
                             width, height, 1, 16, 8, 1);
        img_src = &f32_input;

        // Normalized-convolution presmooth (sigma = 1.0) excluding masked RGB completely.
        encode_blur(ctx, cb, *img_src, tmp_rgb, presmooth, width, height, 3u, 1.0);
        const int r0 = blur_radius_for(width, height, 1.0);
        MetalBuffer w0 = make_gaussian_weights(ctx, r0, 1.0);
        MetalBuffer tmp_w = ctx.make_buffer(plane_bytes);
        MetalBuffer blur_w = ctx.make_buffer(plane_bytes);
        StBlurUniforms wu{width, height, 1u, r0};
        ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                             {{base_w.mtl_buffer(), 0}, {w0.mtl_buffer(), 0}, {tmp_w.mtl_buffer(), 0}},
                             {{&wu, sizeof(wu)}}, width, height, 1, 16, 8, 1);
        ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                             {{tmp_w.mtl_buffer(), 0}, {w0.mtl_buffer(), 0}, {blur_w.mtl_buffer(), 0}},
                             {{&wu, sizeof(wu)}}, width, height, 1, 16, 8, 1);
        ctx.dispatch_compute(cb, "st_normalize_masked",
                             {{presmooth.mtl_buffer(), 0}, {blur_w.mtl_buffer(), 0}, {base_w.mtl_buffer(), 0}},
                             {{&iu, sizeof(iu)}}, width, height, 1, 16, 8, 1);
        keep_alive.push_back(std::move(w0));
        keep_alive.push_back(std::move(tmp_w));
        keep_alive.push_back(std::move(blur_w));

        StBlurUniforms sb{width, height, 3u, 1};
        ctx.dispatch_compute(cb, "st_sobel_tensor_masked",
                             {{presmooth.mtl_buffer(), 0}, {base_w.mtl_buffer(), 0},
                              {base_tensor.mtl_buffer(), 0}, {tensor_w.mtl_buffer(), 0},
                              {max_trace.mtl_buffer(), 0}},
                             {{&sb, sizeof(sb)}}, width, height, 1, 16, 8, 1);
    } else {
        if (is_u8) {
            const uint32_t n_elems = width * height * 3u;
            f32_input.resize(dev, static_cast<size_t>(n_elems) * sizeof(float));
            ctx.dispatch_compute(cb, "st_u8_to_f32",
                                 {img_chw.binding(), f32_input.binding()},
                                 {{&n_elems, sizeof(n_elems)}},
                                 n_elems, 1, 1, 256, 1, 1);
            img_src = &f32_input;
        }
        encode_blur(ctx, cb, *img_src, tmp_rgb, presmooth, width, height, 3u, 1.0);
        StBlurUniforms sb{width, height, 3u, 1};
        ctx.dispatch_compute(cb, "st_sobel_tensor",
                             {{presmooth.mtl_buffer(), 0}, {base_tensor.mtl_buffer(), 0}, {max_trace.mtl_buffer(), 0}},
                             {{&sb, sizeof(sb)}},
                             width, height, 1, 16, 8, 1);
    }

    // Build 4 downsampled normalized integration structure tensors.
    for (size_t i = 0; i < 4; ++i) {
        const double sigma = kScales[i] * 3.0;
        const uint32_t scale = std::max(1u, std::min({static_cast<uint32_t>(std::floor(sigma)), width / 4u, height / 4u}));
        const uint32_t ow = std::max(4u, width / scale);
        const uint32_t oh = std::max(4u, height / scale);
        st_w[i] = ow; st_h[i] = oh;
        const double ds_sigma = std::max(0.5, sigma / (double(height) / double(oh)));
        const int r = blur_radius_for(ow, oh, ds_sigma);

        MetalBuffer ds = ctx.make_buffer(static_cast<size_t>(ow) * oh * 3u * sizeof(float));
        MetalBuffer t2 = ctx.make_buffer(static_cast<size_t>(ow) * oh * 3u * sizeof(float));
        MetalBuffer wbuf = make_gaussian_weights(ctx, r, ds_sigma);
        st_levels[i] = ctx.make_buffer(static_cast<size_t>(ow) * oh * 3u * sizeof(float));

        StResampleUniforms ru{width, height, ow, oh, 3u, 1u, 0u, 0u};
        ctx.dispatch_compute(cb, "st_downsample_bilinear",
                             {{base_tensor.mtl_buffer(), 0}, {ds.mtl_buffer(), 0}, {max_trace.mtl_buffer(), 0}},
                             {{&ru, sizeof(ru)}},
                             ow, oh, 3, 16, 8, 1);
        StBlurUniforms bu{ow, oh, 3u, r};
        ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                             {{ds.mtl_buffer(), 0}, {wbuf.mtl_buffer(), 0}, {t2.mtl_buffer(), 0}},
                             {{&bu, sizeof(bu)}},
                             ow, oh, 3, 16, 8, 1);
        ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                             {{t2.mtl_buffer(), 0}, {wbuf.mtl_buffer(), 0}, {st_levels[i].mtl_buffer(), 0}},
                             {{&bu, sizeof(bu)}},
                             ow, oh, 3, 16, 8, 1);
        if (use_mask) {
            const size_t mp_bytes = static_cast<size_t>(ow) * oh * sizeof(float);
            MetalBuffer dsw = ctx.make_buffer(mp_bytes);
            MetalBuffer tw2 = ctx.make_buffer(mp_bytes);
            MetalBuffer bw2 = ctx.make_buffer(mp_bytes);
            StResampleUniforms ruw{width, height, ow, oh, 1u, 0u, 0u, 0u};
            StBlurUniforms buw{ow, oh, 1u, r};
            ctx.dispatch_compute(cb, "st_downsample_bilinear",
                                 {{tensor_w.mtl_buffer(), 0}, {dsw.mtl_buffer(), 0}, {max_trace.mtl_buffer(), 0}},
                                 {{&ruw, sizeof(ruw)}}, ow, oh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                                 {{dsw.mtl_buffer(), 0}, {wbuf.mtl_buffer(), 0}, {tw2.mtl_buffer(), 0}},
                                 {{&buw, sizeof(buw)}}, ow, oh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                                 {{tw2.mtl_buffer(), 0}, {wbuf.mtl_buffer(), 0}, {bw2.mtl_buffer(), 0}},
                                 {{&buw, sizeof(buw)}}, ow, oh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_normalize_masked",
                                 {{st_levels[i].mtl_buffer(), 0}, {bw2.mtl_buffer(), 0}, {bw2.mtl_buffer(), 0}},
                                 {{&bu, sizeof(bu)}}, ow, oh, 1, 16, 8, 1);
            keep_alive.push_back(std::move(dsw));
            keep_alive.push_back(std::move(tw2));
            keep_alive.push_back(std::move(bw2));
        }
        keep_alive.push_back(std::move(ds));
        keep_alive.push_back(std::move(t2));
        keep_alive.push_back(std::move(wbuf));
    }

    // Build 3 band-response maps between consecutive scale-smoothed images.
    int cur_keep_idx = -1;
    for (size_t i = 1; i < 4; ++i) {
        const MetalBuffer& cur_buf = (cur_keep_idx < 0)
            ? presmooth
            : keep_alive[static_cast<size_t>(cur_keep_idx)];
        const double sigma = std::sqrt(std::max(1.0e-6, kScales[i] * kScales[i] - kScales[i - 1] * kScales[i - 1]));
        const int r_s = blur_radius_for(width, height, sigma);
        MetalBuffer w_s = make_gaussian_weights(ctx, r_s, sigma);
        MetalBuffer t_s = ctx.make_buffer(rgb_bytes);
        MetalBuffer next_img = ctx.make_buffer(rgb_bytes);
        StBlurUniforms bus{width, height, 3u, r_s};
        ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                             {{cur_buf.mtl_buffer(), 0}, {w_s.mtl_buffer(), 0}, {t_s.mtl_buffer(), 0}},
                             {{&bus, sizeof(bus)}},
                             width, height, 3, 16, 8, 1);
        ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                             {{t_s.mtl_buffer(), 0}, {w_s.mtl_buffer(), 0}, {next_img.mtl_buffer(), 0}},
                             {{&bus, sizeof(bus)}},
                             width, height, 3, 16, 8, 1);
        if (use_mask) {
            MetalBuffer tw_s = ctx.make_buffer(plane_bytes);
            MetalBuffer bw_s = ctx.make_buffer(plane_bytes);
            StBlurUniforms wus{width, height, 1u, r_s};
            ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                                 {{base_w.mtl_buffer(), 0}, {w_s.mtl_buffer(), 0}, {tw_s.mtl_buffer(), 0}},
                                 {{&wus, sizeof(wus)}}, width, height, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                                 {{tw_s.mtl_buffer(), 0}, {w_s.mtl_buffer(), 0}, {bw_s.mtl_buffer(), 0}},
                                 {{&wus, sizeof(wus)}}, width, height, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_normalize_masked",
                                 {{next_img.mtl_buffer(), 0}, {bw_s.mtl_buffer(), 0}, {base_w.mtl_buffer(), 0}},
                                 {{&bus, sizeof(bus)}}, width, height, 1, 16, 8, 1);
            keep_alive.push_back(std::move(tw_s));
            keep_alive.push_back(std::move(bw_s));
        }

        MetalBuffer raw_band = ctx.make_buffer(plane_bytes);
        StResampleUniforms br{width, height, width, height, 3u, 0u, 0u, 0u};
        ctx.dispatch_compute(cb, "st_band_response",
                             {{cur_buf.mtl_buffer(), 0}, {next_img.mtl_buffer(), 0}, {raw_band.mtl_buffer(), 0}},
                             {{&br, sizeof(br)}},
                             width, height, 1, 16, 8, 1);

        const double resp_sigma = kScales[i] * 2.0;
        const uint32_t scale = std::max(1u, std::min({static_cast<uint32_t>(std::floor(resp_sigma)), width / 4u, height / 4u}));
        const uint32_t bw = std::max(4u, width / scale);
        const uint32_t bh = std::max(4u, height / scale);
        band_w[i - 1] = bw; band_h[i - 1] = bh;
        const double b_sigma = std::max(0.5, resp_sigma / (double(height) / double(bh)));
        const int r_b = blur_radius_for(bw, bh, b_sigma);

        MetalBuffer ds_b = ctx.make_buffer(static_cast<size_t>(bw) * bh * sizeof(float));
        MetalBuffer t_b = ctx.make_buffer(static_cast<size_t>(bw) * bh * sizeof(float));
        MetalBuffer w_b = make_gaussian_weights(ctx, r_b, b_sigma);
        band_levels[i - 1] = ctx.make_buffer(static_cast<size_t>(bw) * bh * sizeof(float));

        StResampleUniforms bds{width, height, bw, bh, 1u, 0u, 0u, 0u};
        ctx.dispatch_compute(cb, "st_downsample_bilinear",
                             {{raw_band.mtl_buffer(), 0}, {ds_b.mtl_buffer(), 0}, {max_trace.mtl_buffer(), 0}},
                             {{&bds, sizeof(bds)}},
                             bw, bh, 1, 16, 8, 1);
        StBlurUniforms bub{bw, bh, 1u, r_b};
        ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                             {{ds_b.mtl_buffer(), 0}, {w_b.mtl_buffer(), 0}, {t_b.mtl_buffer(), 0}},
                             {{&bub, sizeof(bub)}},
                             bw, bh, 1, 16, 8, 1);
        ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                             {{t_b.mtl_buffer(), 0}, {w_b.mtl_buffer(), 0}, {band_levels[i - 1].mtl_buffer(), 0}},
                             {{&bub, sizeof(bub)}},
                             bw, bh, 1, 16, 8, 1);
        if (use_mask) {
            const size_t bp_bytes = static_cast<size_t>(bw) * bh * sizeof(float);
            MetalBuffer dsbw = ctx.make_buffer(bp_bytes);
            MetalBuffer tbw = ctx.make_buffer(bp_bytes);
            MetalBuffer bbw = ctx.make_buffer(bp_bytes);
            ctx.dispatch_compute(cb, "st_downsample_bilinear",
                                 {{base_w.mtl_buffer(), 0}, {dsbw.mtl_buffer(), 0}, {max_trace.mtl_buffer(), 0}},
                                 {{&bds, sizeof(bds)}}, bw, bh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_gaussian_blur_h",
                                 {{dsbw.mtl_buffer(), 0}, {w_b.mtl_buffer(), 0}, {tbw.mtl_buffer(), 0}},
                                 {{&bub, sizeof(bub)}}, bw, bh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_gaussian_blur_v",
                                 {{tbw.mtl_buffer(), 0}, {w_b.mtl_buffer(), 0}, {bbw.mtl_buffer(), 0}},
                                 {{&bub, sizeof(bub)}}, bw, bh, 1, 16, 8, 1);
            ctx.dispatch_compute(cb, "st_normalize_masked",
                                 {{band_levels[i - 1].mtl_buffer(), 0}, {bbw.mtl_buffer(), 0}, {bbw.mtl_buffer(), 0}},
                                 {{&bub, sizeof(bub)}}, bw, bh, 1, 16, 8, 1);
            keep_alive.push_back(std::move(dsbw));
            keep_alive.push_back(std::move(tbw));
            keep_alive.push_back(std::move(bbw));
        }

        keep_alive.push_back(std::move(w_s));
        keep_alive.push_back(std::move(t_s));
        keep_alive.push_back(std::move(next_img));
        cur_keep_idx = static_cast<int>(keep_alive.size()) - 1;
        keep_alive.push_back(std::move(raw_band));
        keep_alive.push_back(std::move(ds_b));
        keep_alive.push_back(std::move(t_b));
        keep_alive.push_back(std::move(w_b));
    }

    StBlendUniforms bu{};
    bu.width = width;
    bu.height = height;
    for (int i = 0; i < 4; ++i) {
        bu.st_w[i] = st_w[i];
        bu.st_h[i] = st_h[i];
        bu.wl_sq_inv[i] = static_cast<float>(1.0 / (kScales[i] * kScales[i]));
    }
    for (int i = 0; i < 3; ++i) {
        bu.band_w[i] = band_w[i];
        bu.band_h[i] = band_h[i];
    }

    ctx.dispatch_compute(cb, "st_multiscale_blend",
                         {img_src->binding(),
                          {presmooth.mtl_buffer(), 0},
                          {st_levels[0].mtl_buffer(), 0},
                          {st_levels[1].mtl_buffer(), 0},
                          {st_levels[2].mtl_buffer(), 0},
                          {st_levels[3].mtl_buffer(), 0},
                          {band_levels[0].mtl_buffer(), 0},
                          {band_levels[1].mtl_buffer(), 0},
                          {band_levels[2].mtl_buffer(), 0},
                          {out_st_map.mtl_buffer(), 0}},
                         {{&bu, sizeof(bu)}},
                         width, height, 1, 16, 8, 1);

    MetalContext::commit_and_wait(cb);
    (void)encode_downsample_blur;
}

}  // namespace igs_metal
