#import <Metal/Metal.h>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace igs_metal {
namespace {

inline uint32_t div_up(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline uint32_t tile_bits_for_count(uint32_t num_tiles) {
    if (num_tiles <= 1u) return 1u;
    uint32_t t = num_tiles - 1u;
    uint32_t bits = 0u;
    while (t > 0u) {
        ++bits;
        t >>= 1u;
    }
    return bits;
}

inline uint32_t active_bits_for_tiles(uint32_t num_tiles) {
    if (num_tiles <= 1u) return 32u;
    return 32u + tile_bits_for_count(num_tiles);
}

inline uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline float sigf_safe(float x) {
    if (x >= 0.0f) { const float z = std::exp(-x); return 1.0f / (1.0f + z); }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float logitf_safe(float p) {
    const float c = std::clamp(p, 1.0e-5f, 1.0f - 1.0e-5f);
    return std::log(c / (1.0f - c));
}

void pack_compact_half(const float* sc, const float* rot, const float* op_logit,
                       const float* op_lin, const float* dc, uint32_t P,
                       CompactGaussianHalf* out) {
    for (uint32_t i = 0; i < P; ++i) {
        CompactGaussianHalf cg{};
        cg.scale_x = f32_to_f16(std::clamp(sc[3u * i + 0u], -15.0f, 15.0f));
        cg.scale_y = f32_to_f16(std::clamp(sc[3u * i + 1u], -15.0f, 15.0f));
        cg.scale_z = f32_to_f16(std::clamp(sc[3u * i + 2u], -15.0f, 15.0f));
        const float a_lin = op_lin ? std::clamp(op_lin[i], 0.0f, 1.5625f)
                                   : sigf_safe(op_logit[i]);
        cg.opacity_lin = f32_to_f16(a_lin);
        float qw = rot[4u * i + 0u], qx = rot[4u * i + 1u],
              qy = rot[4u * i + 2u], qz = rot[4u * i + 3u];
        const float n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        if (n > 0.0f) { qw /= n; qx /= n; qy /= n; qz /= n; }
        else { qw = 1.0f; qx = qy = qz = 0.0f; }
        cg.rot_w = f32_to_f16(qw);
        cg.rot_x = f32_to_f16(qx);
        cg.rot_y = f32_to_f16(qy);
        cg.rot_z = f32_to_f16(qz);
        cg.dc_r = f32_to_f16(std::clamp(dc[3u * i + 0u], -64.0f, 64.0f));
        cg.dc_g = f32_to_f16(std::clamp(dc[3u * i + 1u], -64.0f, 64.0f));
        cg.dc_b = f32_to_f16(std::clamp(dc[3u * i + 2u], -64.0f, 64.0f));
        cg.pad = 0u;
        out[i] = cg;
    }
}

inline PreprocessUniforms make_preprocess_uniforms(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    uint32_t count, uint32_t sh_degree,
    float compact_box_mult, float scale_modifier,
    bool sh_rest_is_float,
    uint32_t grid_x, uint32_t grid_y,
    bool has_filter_3d,
    float filter_2d_var,
    bool is_2dgs = false) {
    PreprocessUniforms u{};
    std::memcpy(u.viewmatrix, cam.viewmatrix, sizeof(u.viewmatrix));
    u.cam_pos[0] = cam.campos[0];
    u.cam_pos[1] = cam.campos[1];
    u.cam_pos[2] = cam.campos[2];
    u.limx = IGS_FRUSTUM_GUARD * cam.tan_fovx;
    u.limy = IGS_FRUSTUM_GUARD * cam.tan_fovy;
    u.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    u.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    u.image_centre_x = camera_cx_px(cam, width);
    u.image_centre_y = camera_cy_px(cam, height);
    u.last_pixel_x = static_cast<float>(width - 1u);
    u.last_pixel_y = static_cast<float>(height - 1u);
    u.compact_box_mult = compact_box_mult;
    u.scale_modifier = scale_modifier;
    u.num_gaussians = count;
    u.sh_degree = sh_degree;
    u.grid_x = grid_x;
    u.grid_y = grid_y;
    u.width = width;
    u.height = height;
    u.sh_rest_is_float = sh_rest_is_float ? 1u : 0u;
    u.has_filter_3d = has_filter_3d ? 1u : 0u;
    u.filter_2d_var = filter_2d_var;
    u.is_2dgs = is_2dgs ? 1u : 0u;
    u.jitter_x = 0.0f;
    u.jitter_y = 0.0f;
    return u;
}

}  // namespace

MetalRasterizer::MetalRasterizer(MetalContext& ctx) : ctx_(ctx) {
    total_pairs_buf_ = ctx_.make_buffer(sizeof(uint32_t));
}

MetalRasterizer::~MetalRasterizer() {
    try { flush_pending_texture(); } catch (...) {}
}

void MetalRasterizer::flush_pending_texture() const {
    if (!pending_tex_cb_) return;
    void* cb = pending_tex_cb_;
    pending_tex_cb_ = nullptr;
    MetalContext::wait_completed(cb);
    uint32_t total_pairs = 0u;
    const bool overflow = read_indirect_overflow(total_pairs);
    last_texture_overflow_ = overflow;
    const_cast<MetalRasterizer*>(this)->record_indirect_pairs(total_pairs);
    if (overflow && !indirect_cap_forced_) {
        const_cast<MetalRasterizer*>(this)->ensure_indirect_pair_capacity(
            std::max(total_pairs * 3u / 2u, indirect_pair_capacity_ * 2u));
    }
}

void MetalRasterizer::set_gaussian_count(uint32_t count) {
    flush_pending_texture();
    ++forward_generation_;
    count_ = count;
    if (count == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count);
    projected_.reserve(dev, P * sizeof(Mean2DConicOpacity));
    rgb_opacity_.reserve(dev, P * sizeof(RGBOpacity));
    tiles_touched_.reserve(dev, P * sizeof(uint32_t));
    point_offsets_.reserve(dev, P * sizeof(uint32_t));
    clamped_mask_.reserve(dev, P * sizeof(uint8_t));
    visible_mask_.reserve(dev, P * sizeof(uint8_t));
    if (has_filter_3d_) {
        filter_3d_var_.resize(dev, P * sizeof(float));
        std::memset(filter_3d_var_.data(), 0, P * sizeof(float));
    } else {
        filter_3d_var_.reserve(dev, P * sizeof(float));
    }
    last_sorted_vals_ = nullptr;
}

void MetalRasterizer::set_filter_3d_values(const float* sigma3d_sq, uint32_t count) {
    if (count == 0u || sigma3d_sq == nullptr) {
        has_filter_3d_ = false;
        return;
    }
    filter_3d_var_.upload(ctx_.mtl_device(), sigma3d_sq, static_cast<size_t>(count) * sizeof(float));
    has_filter_3d_ = true;
}

void MetalRasterizer::compute_3d_filter(
    const std::vector<CameraParams>& cams,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    float filter_size) {
    if (count_ == 0u || cams.empty() || widths.size() != cams.size() || heights.size() != cams.size()) {
        has_filter_3d_ = false;
        return;
    }
    void* dev = ctx_.mtl_device();
    filter_3d_var_.resize(dev, static_cast<size_t>(count_) * sizeof(float));
    std::vector<MipCameraInfo> infos(cams.size());
    for (size_t k = 0; k < cams.size(); ++k) {
        std::memcpy(infos[k].viewmatrix, cams[k].viewmatrix, sizeof(infos[k].viewmatrix));
        infos[k].cam_pos[0] = cams[k].campos[0];
        infos[k].cam_pos[1] = cams[k].campos[1];
        infos[k].cam_pos[2] = cams[k].campos[2];
        infos[k].cam_pos[3] = 0.0f;
        infos[k].focal_x = static_cast<float>(widths[k]) / (2.0f * cams[k].tan_fovx);
        infos[k].focal_y = static_cast<float>(heights[k]) / (2.0f * cams[k].tan_fovy);
        infos[k].tan_fovx = cams[k].tan_fovx;
        infos[k].tan_fovy = cams[k].tan_fovy;
    }
    mip_cameras_buf_.upload(dev, infos.data(), infos.size() * sizeof(MipCameraInfo));
    MipFilter3DUniforms mu{};
    mu.num_gaussians = count_;
    mu.num_cameras = static_cast<uint32_t>(infos.size());
    mu.filter_size = std::max(0.0f, filter_size);
    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "compute_3d_smoothing_filter",
                          {means3D_.binding(), mip_cameras_buf_.binding(), filter_3d_var_.binding()},
                          {{&mu, sizeof(mu)}},
                          count_, 1, 1, 128, 1, 1);
    MetalContext::commit_and_wait(cb);
    has_filter_3d_ = true;
}

void MetalRasterizer::clear() {
    upload_gaussians(GaussianScene{});
}

void MetalRasterizer::upload_gaussians(const GaussianScene& scene) {
    flush_pending_texture();
    ++forward_generation_;
    count_ = scene.count;
    sh_degree_ = scene.sh_degree;
    compact_box_mult_ = scene.compact_box_mult;
    has_filter_3d_ = false;
    if (count_ == 0u) {
        compact_fp16_ = false;
        compact_geom_ = MetalBuffer{};
        has_opacity_linear_ = false;
        opacity_linear_ = MetalBuffer{};
        means3D_ = MetalBuffer{};
        scales_raw_ = MetalBuffer{};
        rotations_ = MetalBuffer{};
        opacities_ = MetalBuffer{};
        sh_dc_ = MetalBuffer{};
        sh_rest_f_ = MetalBuffer{};
        sh_rest_q_ = MetalBuffer{};
        filter_3d_var_ = MetalBuffer{};
        sh_rest_is_float_ = false;
        last_pairs_ = 0u;
        last_sorted_vals_ = nullptr;
        last_fwd_used_slices_ = false;
        last_fwd_out_chw_ = nullptr;
        return;
    }

    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count_);
    means3D_.upload(dev, scene.means3D, P * 3 * sizeof(float));
    has_opacity_linear_ = (scene.opacity_linear != nullptr && P > 0u);
    if (scene.compact_fp16) {
        compact_geom_.resize(dev, P * sizeof(CompactGaussianHalf));
        pack_compact_half(scene.scales_raw, scene.rotations, scene.opacities,
                          scene.opacity_linear, scene.sh_dc, count_,
                          compact_geom_.data_as<CompactGaussianHalf>());
        scales_raw_ = MetalBuffer{};
        rotations_ = MetalBuffer{};
        opacities_ = MetalBuffer{};
        opacity_linear_ = MetalBuffer{};
        sh_dc_ = MetalBuffer{};
        compact_fp16_ = true;
    } else {
        compact_geom_ = MetalBuffer{};
        compact_fp16_ = false;
        scales_raw_.upload(dev, scene.scales_raw, P * 3 * sizeof(float));
        rotations_.upload(dev, scene.rotations, P * 4 * sizeof(float));
        opacities_.upload(dev, scene.opacities, P * sizeof(float));
        if (has_opacity_linear_) {
            opacity_linear_.upload(dev, scene.opacity_linear, P * sizeof(float));
        } else {
            opacity_linear_ = MetalBuffer{};
        }
        sh_dc_.upload(dev, scene.sh_dc, P * 3 * sizeof(float));
    }

    if (scene.sh_rest_f != nullptr) {
        sh_rest_is_float_ = true;
        sh_rest_f_.upload(dev, scene.sh_rest_f, P * IGS_SH_REST_VALUES * sizeof(float));
        sh_rest_q_ = MetalBuffer{};
    } else if (scene.sh_rest_q != nullptr && scene.sh_rest_q_bytes > 0) {
        sh_rest_is_float_ = false;
        sh_rest_q_.upload(dev, scene.sh_rest_q, scene.sh_rest_q_bytes);
        sh_rest_f_ = MetalBuffer{};
    } else {
        sh_rest_is_float_ = false;
        sh_rest_f_ = MetalBuffer{};
        // Allocate dummy zero buffer so shader bindings are always valid.
        const size_t min_bytes = ((P + 31u) / 32u) * 32u * IGS_SH_REST_ROWS;
        sh_rest_q_.resize(dev, min_bytes);
        std::memset(sh_rest_q_.data(), 0, min_bytes);
    }

    projected_.reserve(dev, P * sizeof(Mean2DConicOpacity));
    rgb_opacity_.reserve(dev, P * sizeof(RGBOpacity));
    tiles_touched_.reserve(dev, P * sizeof(uint32_t));
    point_offsets_.reserve(dev, P * sizeof(uint32_t));
    clamped_mask_.reserve(dev, P * sizeof(uint8_t));
    visible_mask_.reserve(dev, P * sizeof(uint8_t));
    last_sorted_vals_ = nullptr;
}

void MetalRasterizer::bind_external_gaussians(
    uint32_t count,
    uint32_t sh_degree,
    float compact_box_mult,
    const ExternalBufferRef& means3D,
    const ExternalBufferRef& scales_raw,
    const ExternalBufferRef& rotations,
    const ExternalBufferRef& opacities,
    const ExternalBufferRef& sh_dc,
    const ExternalBufferRef& sh_rest_f) {
    ++forward_generation_;
    compact_fp16_ = false;
    compact_geom_ = MetalBuffer{};
    has_opacity_linear_ = false;
    opacity_linear_ = MetalBuffer{};
    sh_degree_ = sh_degree;
    compact_box_mult_ = compact_box_mult;
    if (count == 0u) {
        count_ = 0u;
        has_filter_3d_ = false;
        sh_rest_f_ = MetalBuffer{};
        sh_rest_q_ = MetalBuffer{};
        sh_rest_is_float_ = false;
        last_sorted_vals_ = nullptr;
        return;
    }

    const bool same_scene = (count == count_)
        && (means3D_.mtl_buffer() == reinterpret_cast<void*>(means3D.mtl_buffer_ptr))
        && (means3D_.byte_offset() == means3D.byte_offset)
        && (scales_raw_.mtl_buffer() == reinterpret_cast<void*>(scales_raw.mtl_buffer_ptr))
        && (scales_raw_.byte_offset() == scales_raw.byte_offset)
        && (rotations_.mtl_buffer() == reinterpret_cast<void*>(rotations.mtl_buffer_ptr))
        && (rotations_.byte_offset() == rotations.byte_offset)
        && (opacities_.mtl_buffer() == reinterpret_cast<void*>(opacities.mtl_buffer_ptr))
        && (opacities_.byte_offset() == opacities.byte_offset)
        && (sh_dc_.mtl_buffer() == reinterpret_cast<void*>(sh_dc.mtl_buffer_ptr))
        && (sh_dc_.byte_offset() == sh_dc.byte_offset);

    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count);
    auto check_size = [](const char* name, size_t actual, size_t need) {
        if (actual < need) {
            throw std::invalid_argument(std::string(name) + " external buffer too small");
        }
    };
    check_size("means3D", means3D.size_bytes, P * 3u * sizeof(float));
    check_size("scales_raw", scales_raw.size_bytes, P * 3u * sizeof(float));
    check_size("rotations", rotations.size_bytes, P * 4u * sizeof(float));
    check_size("opacities", opacities.size_bytes, P * sizeof(float));
    check_size("sh_dc", sh_dc.size_bytes, P * 3u * sizeof(float));

    means3D_.wrap_external(reinterpret_cast<void*>(means3D.mtl_buffer_ptr), means3D.byte_offset, means3D.size_bytes, dev);
    scales_raw_.wrap_external(reinterpret_cast<void*>(scales_raw.mtl_buffer_ptr), scales_raw.byte_offset, scales_raw.size_bytes, dev);
    rotations_.wrap_external(reinterpret_cast<void*>(rotations.mtl_buffer_ptr), rotations.byte_offset, rotations.size_bytes, dev);
    opacities_.wrap_external(reinterpret_cast<void*>(opacities.mtl_buffer_ptr), opacities.byte_offset, opacities.size_bytes, dev);
    sh_dc_.wrap_external(reinterpret_cast<void*>(sh_dc.mtl_buffer_ptr), sh_dc.byte_offset, sh_dc.size_bytes, dev);

    if (sh_rest_f.mtl_buffer_ptr != 0 && sh_rest_f.size_bytes > 0) {
        check_size("sh_rest_f", sh_rest_f.size_bytes, P * IGS_SH_REST_VALUES * sizeof(float));
        sh_rest_is_float_ = true;
        sh_rest_f_.wrap_external(reinterpret_cast<void*>(sh_rest_f.mtl_buffer_ptr), sh_rest_f.byte_offset, sh_rest_f.size_bytes, dev);
        sh_rest_q_ = MetalBuffer{};
    } else {
        sh_rest_is_float_ = false;
        sh_rest_f_ = MetalBuffer{};
        const size_t min_bytes = ((P + 31u) / 32u) * 32u * IGS_SH_REST_ROWS;
        sh_rest_q_.resize(dev, min_bytes);
        if (sh_rest_q_.data()) std::memset(sh_rest_q_.data(), 0, min_bytes);
    }

    if (same_scene) {
        count_ = count;
        last_sorted_vals_ = nullptr;
    } else {
        set_gaussian_count(count);
    }
}

void MetalRasterizer::encode_preprocess_inference(
    void* encoder, const PreprocessUniforms& pu, bool barrier_before) {
    if (compact_fp16_) {
        BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : compact_geom_.binding();
        BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : compact_geom_.binding();
        BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : compact_geom_.binding();
        ctx_.encode_compute(encoder, "preprocess_gaussians_compact",
                            {means3D_.binding(), compact_geom_.binding(), sh_q, sh_f,
                             projected_.binding(), rgb_opacity_.binding(), tiles_touched_.binding(), f3d},
                            {{&pu, sizeof(pu)}},
                            count_, 1, 1, 128, 1, 1, barrier_before);
    } else {
        BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
        BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
        BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();
        BufferBinding op_lin = (has_opacity_linear_ && opacity_linear_.valid()) ? opacity_linear_.binding() : opacities_.binding();
        ctx_.encode_compute(encoder, "preprocess_gaussians",
                            {means3D_.binding(), scales_raw_.binding(), rotations_.binding(),
                             opacities_.binding(), sh_dc_.binding(), sh_q, sh_f,
                             projected_.binding(), rgb_opacity_.binding(), tiles_touched_.binding(), f3d, op_lin},
                            {{&pu, sizeof(pu)}},
                            count_, 1, 1, 128, 1, 1, barrier_before);
    }
}

void MetalRasterizer::dispatch_preprocess_inference(void* cmd_buf, const PreprocessUniforms& pu) {
    void* enc = ctx_.begin_compute_encoder(cmd_buf);
    encode_preprocess_inference(enc, pu, false);
    MetalContext::end_compute_encoder(enc);
}

void MetalRasterizer::enable_compact_fp16() {
    if (compact_fp16_ || count_ == 0u) return;
    flush_pending_texture();
    void* dev = ctx_.mtl_device();
    compact_geom_.resize(dev, size_t(count_) * sizeof(CompactGaussianHalf));
    pack_compact_half(scales_raw_.data_as<float>(), rotations_.data_as<float>(),
                      opacities_.data_as<float>(),
                      (has_opacity_linear_ && opacity_linear_.valid()) ? opacity_linear_.data_as<float>() : nullptr,
                      sh_dc_.data_as<float>(), count_,
                      compact_geom_.data_as<CompactGaussianHalf>());
    scales_raw_ = MetalBuffer{};
    rotations_ = MetalBuffer{};
    opacities_ = MetalBuffer{};
    opacity_linear_ = MetalBuffer{};
    sh_dc_ = MetalBuffer{};
    compact_fp16_ = true;
}

void MetalRasterizer::disable_compact_fp16() {
    if (!compact_fp16_ || count_ == 0u) return;
    flush_pending_texture();
    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count_);
    scales_raw_.resize(dev, P * 3u * sizeof(float));
    rotations_.resize(dev, P * 4u * sizeof(float));
    opacities_.resize(dev, P * sizeof(float));
    sh_dc_.resize(dev, P * 3u * sizeof(float));
    if (has_opacity_linear_) opacity_linear_.resize(dev, P * sizeof(float));

    const CompactGaussianHalf* src = compact_geom_.data_as<CompactGaussianHalf>();
    float* sc = scales_raw_.data_as<float>();
    float* rot = rotations_.data_as<float>();
    float* op = opacities_.data_as<float>();
    float* op_lin = has_opacity_linear_ ? opacity_linear_.data_as<float>() : nullptr;
    float* dc = sh_dc_.data_as<float>();
    for (uint32_t i = 0; i < count_; ++i) {
        sc[3u * i + 0u] = f16_to_f32(src[i].scale_x);
        sc[3u * i + 1u] = f16_to_f32(src[i].scale_y);
        sc[3u * i + 2u] = f16_to_f32(src[i].scale_z);
        const float a = f16_to_f32(src[i].opacity_lin);
        if (op_lin) op_lin[i] = a;
        op[i] = logitf_safe(std::min(a, 1.0f));
        rot[4u * i + 0u] = f16_to_f32(src[i].rot_w);
        rot[4u * i + 1u] = f16_to_f32(src[i].rot_x);
        rot[4u * i + 2u] = f16_to_f32(src[i].rot_y);
        rot[4u * i + 3u] = f16_to_f32(src[i].rot_z);
        dc[3u * i + 0u] = f16_to_f32(src[i].dc_r);
        dc[3u * i + 1u] = f16_to_f32(src[i].dc_g);
        dc[3u * i + 2u] = f16_to_f32(src[i].dc_b);
    }
    compact_geom_ = MetalBuffer{};
    compact_fp16_ = false;
}

void MetalRasterizer::encode_exclusive_scan_on_encoder(
    void* encoder,
    const MetalBuffer& input,
    MetalBuffer& output,
    uint32_t count,
    uint32_t level,
    bool write_total) {
    if (count == 0u) {
        if (write_total) {
            total_pairs_buf_.data_as<uint32_t>()[0] = 0u;
        }
        return;
    }
    if (level >= 4u) {
        throw std::runtime_error("exclusive_scan hierarchy exceeded 4 levels");
    }

    void* dev = ctx_.mtl_device();
    const uint32_t num_blocks = div_up(count, IGS_SCAN_BLOCK_ITEMS);
    scan_sums_[level].reserve(dev, static_cast<size_t>(num_blocks) * sizeof(uint32_t));

    ScanUniforms u{count, num_blocks, 0u, 0u};
    ctx_.encode_compute(
        encoder,
        "scan_block_exclusive",
        {{input.mtl_buffer(), 0}, {output.mtl_buffer(), 0}, {scan_sums_[level].mtl_buffer(), 0}},
        {{&u, sizeof(u)}},
        num_blocks * IGS_SCAN_THREADS, 1, 1,
        IGS_SCAN_THREADS, 1, 1);

    if (num_blocks > 1u) {
        scan_sums_scanned_[level].reserve(dev, static_cast<size_t>(num_blocks) * sizeof(uint32_t));
        encode_exclusive_scan_on_encoder(encoder, scan_sums_[level], scan_sums_scanned_[level], num_blocks, level + 1u, false);
        ctx_.encode_compute(
            encoder,
            "scan_add_block_offsets",
            {{output.mtl_buffer(), 0}, {scan_sums_scanned_[level].mtl_buffer(), 0}},
            {{&u, sizeof(u)}},
            num_blocks * IGS_SCAN_THREADS, 1, 1,
            IGS_SCAN_THREADS, 1, 1);
    }

    if (write_total) {
        ctx_.encode_compute(
            encoder,
            "scan_write_total",
            {{input.mtl_buffer(), 0}, {output.mtl_buffer(), 0}, {total_pairs_buf_.mtl_buffer(), 0}},
            {{&count, sizeof(count)}},
            1, 1, 1,
            1, 1, 1);
    }
}

void MetalRasterizer::encode_exclusive_scan(
    void* cmd_buf,
    const MetalBuffer& input,
    MetalBuffer& output,
    uint32_t count,
    uint32_t level,
    bool write_total) {
    if (count == 0u) {
        if (write_total) {
            total_pairs_buf_.data_as<uint32_t>()[0] = 0u;
        }
        return;
    }
    void* enc = ctx_.begin_compute_encoder(cmd_buf);
    encode_exclusive_scan_on_encoder(enc, input, output, count, level, write_total);
    MetalContext::end_compute_encoder(enc);
}

uint32_t MetalRasterizer::exclusive_scan(
    MetalBuffer& input, MetalBuffer& output, uint32_t count, void* cmd_buf) {
    if (count == 0u) return 0u;
    output.resize(ctx_.mtl_device(), static_cast<size_t>(count) * sizeof(uint32_t));
    if (cmd_buf) {
        encode_exclusive_scan(cmd_buf, input, output, count, 0u, true);
        return 0u;
    }
    void* cb = ctx_.begin_command_buffer();
    encode_exclusive_scan(cb, input, output, count, 0u, true);
    MetalContext::commit_and_wait(cb);
    return total_pairs_buf_.data_as<uint32_t>()[0];
}

uint32_t MetalRasterizer::encode_radix_sort_on_encoder(
    void* encoder,
    uint32_t count,
    uint32_t active_bits,
    MetalBuffer*& sorted_keys,
    MetalBuffer*& sorted_vals) {
    if (count <= 1u) {
        sorted_keys = &keys_a_;
        sorted_vals = &vals_a_;
        return 0u;
    }

    const uint32_t num_passes = std::max(1u, div_up(active_bits, IGS_RADIX_BITS));
    const uint32_t num_blocks = div_up(count, IGS_RADIX_BLOCK_ITEMS);
    const uint32_t hist_count = IGS_RADIX_BINS * num_blocks;

    void* dev = ctx_.mtl_device();
    histograms_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    histograms_scanned_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));

    MetalBuffer* src_k = &keys_a_;
    MetalBuffer* src_v = &vals_a_;
    MetalBuffer* dst_k = &keys_b_;
    MetalBuffer* dst_v = &vals_b_;

    for (uint32_t pass = 0; pass < num_passes; ++pass) {
        RadixUniforms ru{count, num_blocks, pass * IGS_RADIX_BITS, 0u};
        ctx_.encode_compute(
            encoder,
            "radix_histogram",
            {{src_k->mtl_buffer(), 0}, {histograms_.mtl_buffer(), 0}},
            {{&ru, sizeof(ru)}},
            num_blocks * IGS_RADIX_THREADS, 1, 1,
            IGS_RADIX_THREADS, 1, 1);

        encode_exclusive_scan_on_encoder(encoder, histograms_, histograms_scanned_, hist_count, 0u, false);

        ctx_.encode_compute(
            encoder,
            "radix_scatter",
            {{src_k->mtl_buffer(), 0}, {src_v->mtl_buffer(), 0},
             {dst_k->mtl_buffer(), 0}, {dst_v->mtl_buffer(), 0},
             {histograms_scanned_.mtl_buffer(), 0}},
            {{&ru, sizeof(ru)}},
            num_blocks * IGS_RADIX_THREADS, 1, 1,
            IGS_RADIX_THREADS, 1, 1);

        std::swap(src_k, dst_k);
        std::swap(src_v, dst_v);
    }

    sorted_keys = src_k;
    sorted_vals = src_v;
    return num_passes;
}

uint32_t MetalRasterizer::encode_radix_sort_u32_on_encoder(
    void* encoder,
    uint32_t count,
    MetalBuffer*& sorted_keys,
    MetalBuffer*& sorted_vals) {
    if (count <= 1u) {
        sorted_keys = &keys_a_;
        sorted_vals = &vals_a_;
        return 0u;
    }

    constexpr uint32_t num_passes = 4u;
    const uint32_t num_blocks = div_up(count, IGS_RADIX_BLOCK_ITEMS);
    const uint32_t hist_count = IGS_RADIX_BINS * num_blocks;

    void* dev = ctx_.mtl_device();
    histograms_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    histograms_scanned_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));

    MetalBuffer* src_k = &keys_a_;
    MetalBuffer* src_v = &vals_a_;
    MetalBuffer* dst_k = &keys_b_;
    MetalBuffer* dst_v = &vals_b_;

    for (uint32_t pass = 0; pass < num_passes; ++pass) {
        RadixUniforms ru{count, num_blocks, pass * IGS_RADIX_BITS, 0u};
        ctx_.encode_compute(
            encoder,
            "radix_histogram_u32",
            {{src_k->mtl_buffer(), 0}, {histograms_.mtl_buffer(), 0}},
            {{&ru, sizeof(ru)}},
            num_blocks * IGS_RADIX_THREADS, 1, 1,
            IGS_RADIX_THREADS, 1, 1);

        encode_exclusive_scan_on_encoder(encoder, histograms_, histograms_scanned_, hist_count, 0u, false);

        ctx_.encode_compute(
            encoder,
            "radix_scatter_u32",
            {{src_k->mtl_buffer(), 0}, {src_v->mtl_buffer(), 0},
             {dst_k->mtl_buffer(), 0}, {dst_v->mtl_buffer(), 0},
             {histograms_scanned_.mtl_buffer(), 0}},
            {{&ru, sizeof(ru)}},
            num_blocks * IGS_RADIX_THREADS, 1, 1,
            IGS_RADIX_THREADS, 1, 1);

        std::swap(src_k, dst_k);
        std::swap(src_v, dst_v);
    }

    sorted_keys = src_k;
    sorted_vals = src_v;
    return num_passes;
}

void MetalRasterizer::encode_binning_and_sort_on_encoder(
    void* encoder,
    const BinningUniforms& bu_in,
    MetalBuffer*& sorted_keys,
    MetalBuffer*& sorted_vals,
    uint32_t& sort_passes) {
    BinningUniforms bu = bu_in;
    if (bu.num_tiles <= 65535u) {
        bu.tile_bits = tile_bits_for_count(bu.num_tiles);
        bu.depth_bits = 32u - bu.tile_bits;
        ctx_.encode_compute(encoder, "duplicate_with_keys_u32",
                            {{projected_.mtl_buffer(), 0},
                             {tiles_touched_.mtl_buffer(), 0},
                             {point_offsets_.mtl_buffer(), 0},
                             {keys_a_.mtl_buffer(), 0},
                             {vals_a_.mtl_buffer(), 0}},
                            {{&bu, sizeof(bu)}},
                            bu.num_gaussians, 1, 1, 128, 1, 1);
        sort_passes = encode_radix_sort_u32_on_encoder(encoder, bu.num_pairs, sorted_keys, sorted_vals);
        ctx_.encode_fill_buffer(encoder, tile_ranges_.binding(),
                                static_cast<size_t>(bu.num_tiles) * sizeof(TileRange), 0u, false);
        ctx_.encode_compute(encoder, "identify_tile_ranges_u32",
                            {{sorted_keys->mtl_buffer(), 0}, {tile_ranges_.mtl_buffer(), 0}},
                            {{&bu, sizeof(bu)}},
                            bu.num_pairs, 1, 1, 256, 1, 1);
    } else {
        const uint32_t active_bits = active_bits_for_tiles(bu.num_tiles);
        ctx_.encode_compute(encoder, "duplicate_with_keys",
                            {{projected_.mtl_buffer(), 0},
                             {tiles_touched_.mtl_buffer(), 0},
                             {point_offsets_.mtl_buffer(), 0},
                             {keys_a_.mtl_buffer(), 0},
                             {vals_a_.mtl_buffer(), 0}},
                            {{&bu, sizeof(bu)}},
                            bu.num_gaussians, 1, 1, 128, 1, 1);
        sort_passes = encode_radix_sort_on_encoder(encoder, bu.num_pairs, active_bits, sorted_keys, sorted_vals);
        ctx_.encode_fill_buffer(encoder, tile_ranges_.binding(),
                                static_cast<size_t>(bu.num_tiles) * sizeof(TileRange), 0u, false);
        ctx_.encode_compute(encoder, "identify_tile_ranges",
                            {{sorted_keys->mtl_buffer(), 0}, {tile_ranges_.mtl_buffer(), 0}},
                            {{&bu, sizeof(bu)}},
                            bu.num_pairs, 1, 1, 256, 1, 1);
    }
}

void MetalRasterizer::force_indirect_pair_capacity(uint32_t cap) {
    void* dev = ctx_.mtl_device();
    indirect_state_.resize(dev, sizeof(IndirectPipelineState));
    indirect_pair_capacity_ = cap;
    indirect_cap_forced_ = true;
    const uint32_t alloc_pairs = std::max(cap, 1u);
    keys_a_.reserve(dev, static_cast<size_t>(alloc_pairs) * sizeof(uint32_t));
    keys_b_.reserve(dev, static_cast<size_t>(alloc_pairs) * sizeof(uint32_t));
    vals_a_.reserve(dev, static_cast<size_t>(alloc_pairs) * sizeof(uint32_t));
    vals_b_.reserve(dev, static_cast<size_t>(alloc_pairs) * sizeof(uint32_t));
    const uint32_t max_blocks = div_up(alloc_pairs, IGS_RADIX_BLOCK_ITEMS);
    const uint32_t hist_count = IGS_RADIX_BINS * max_blocks;
    histograms_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    histograms_scanned_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    const uint32_t nb0 = div_up(hist_count, IGS_SCAN_BLOCK_ITEMS);
    const uint32_t nb1 = std::max(1u, div_up(nb0, IGS_SCAN_BLOCK_ITEMS));
    const uint32_t nb2 = std::max(1u, div_up(nb1, IGS_SCAN_BLOCK_ITEMS));
    scan_sums_[0].reserve(dev, static_cast<size_t>(nb0) * sizeof(uint32_t));
    scan_sums_scanned_[0].reserve(dev, static_cast<size_t>(nb0) * sizeof(uint32_t));
    scan_sums_[1].reserve(dev, static_cast<size_t>(nb1) * sizeof(uint32_t));
    scan_sums_scanned_[1].reserve(dev, static_cast<size_t>(nb1) * sizeof(uint32_t));
    scan_sums_[2].reserve(dev, static_cast<size_t>(nb2) * sizeof(uint32_t));
}

void MetalRasterizer::ensure_indirect_pair_capacity(uint32_t min_pairs) {
    void* dev = ctx_.mtl_device();
    indirect_state_.resize(dev, sizeof(IndirectPipelineState));
    const uint32_t target = indirect_cap_forced_
        ? min_pairs
        : std::max(min_pairs, 512u * 1024u);
    if (indirect_pair_capacity_ >= target && indirect_pair_capacity_ > 0u) return;
    const uint32_t grown = std::max(target, indirect_pair_capacity_ * 3u / 2u);
    indirect_cap_forced_ = false;
    indirect_pair_capacity_ = grown;
    keys_a_.reserve(dev, static_cast<size_t>(grown) * sizeof(uint32_t));
    keys_b_.reserve(dev, static_cast<size_t>(grown) * sizeof(uint32_t));
    vals_a_.reserve(dev, static_cast<size_t>(grown) * sizeof(uint32_t));
    vals_b_.reserve(dev, static_cast<size_t>(grown) * sizeof(uint32_t));
    const uint32_t max_blocks = div_up(grown, IGS_RADIX_BLOCK_ITEMS);
    const uint32_t hist_count = IGS_RADIX_BINS * max_blocks;
    histograms_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    histograms_scanned_.reserve(dev, static_cast<size_t>(hist_count) * sizeof(uint32_t));
    const uint32_t nb0 = div_up(hist_count, IGS_SCAN_BLOCK_ITEMS);
    const uint32_t nb1 = std::max(1u, div_up(nb0, IGS_SCAN_BLOCK_ITEMS));
    const uint32_t nb2 = std::max(1u, div_up(nb1, IGS_SCAN_BLOCK_ITEMS));
    scan_sums_[0].reserve(dev, static_cast<size_t>(nb0) * sizeof(uint32_t));
    scan_sums_scanned_[0].reserve(dev, static_cast<size_t>(nb0) * sizeof(uint32_t));
    scan_sums_[1].reserve(dev, static_cast<size_t>(nb1) * sizeof(uint32_t));
    scan_sums_scanned_[1].reserve(dev, static_cast<size_t>(nb1) * sizeof(uint32_t));
    scan_sums_[2].reserve(dev, static_cast<size_t>(nb2) * sizeof(uint32_t));
}

bool MetalRasterizer::read_indirect_overflow(uint32_t& out_total_pairs) const {
    if (!indirect_state_.valid()) {
        out_total_pairs = 0u;
        return false;
    }
    const auto* st = indirect_state_.data_as<IndirectPipelineState>();
    out_total_pairs = st->total_pairs;
    return st->overflow != 0u;
}

void MetalRasterizer::record_indirect_pairs(uint32_t total_pairs) {
    last_pairs_ = total_pairs;
    last_indirect_total_ = total_pairs;
}

void MetalRasterizer::encode_binning_and_sort_indirect_on_encoder(
    void* encoder,
    uint32_t width, uint32_t height,
    bool /*is_training*/) {
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const uint32_t tile_bits = tile_bits_for_count(num_tiles);

    IndirectPrepUniforms ipu{};
    ipu.num_gaussians = count_;
    ipu.num_tiles = num_tiles;
    ipu.grid_x = grid_x;
    ipu.grid_y = grid_y;
    ipu.pair_capacity = indirect_pair_capacity_;
    ipu.tile_bits = tile_bits;
    ipu.depth_bits = 32u - tile_bits;
    ipu.compact_box_mult = compact_box_mult_;
    ipu.last_pixel_x = static_cast<float>(width - 1u);
    ipu.last_pixel_y = static_cast<float>(height - 1u);

    // Run prepare_indirect_dispatch and inline tile_ranges clear concurrently!
    ctx_.encode_compute(encoder, "prepare_indirect_dispatch",
                        {total_pairs_buf_.binding(), indirect_state_.binding()},
                        {{&ipu, sizeof(ipu)}},
                        1, 1, 1, 1, 1, 1, true);
    ctx_.encode_fill_buffer(encoder, tile_ranges_.binding(),
                            static_cast<size_t>(num_tiles) * sizeof(TileRange), 0u, false);

    // Indirect duplicate_with_keys_u32 (reads BinningUniforms directly from indirect_state_).
    ctx_.encode_compute_indirect(encoder, "duplicate_with_keys_u32",
                                 {projected_.binding(),
                                  tiles_touched_.binding(),
                                  point_offsets_.binding(),
                                  keys_a_.binding(),
                                  vals_a_.binding(),
                                  indirect_state_.binding(offsetof(IndirectPipelineState, bin_u))},
                                 {},
                                 indirect_state_.binding(offsetof(IndirectPipelineState, args_dup)),
                                 128, 1, 1, true);

    // 4-pass indirect 32-bit radix sort (always lands sorted output in keys_a_, vals_a_).
    MetalBuffer* src_k = &keys_a_;
    MetalBuffer* src_v = &vals_a_;
    MetalBuffer* dst_k = &keys_b_;
    MetalBuffer* dst_v = &vals_b_;
    const BufferBinding args_radix = indirect_state_.binding(offsetof(IndirectPipelineState, args_radix));
    const BufferBinding scan_l0_u = indirect_state_.binding(offsetof(IndirectPipelineState, scan_l0_u));
    const BufferBinding scan_l1_u = indirect_state_.binding(offsetof(IndirectPipelineState, scan_l1_u));
    const BufferBinding scan_l2_u = indirect_state_.binding(offsetof(IndirectPipelineState, scan_l2_u));
    const BufferBinding args_l0 = indirect_state_.binding(offsetof(IndirectPipelineState, args_scan_l0));
    const BufferBinding args_l1 = indirect_state_.binding(offsetof(IndirectPipelineState, args_scan_l1));
    const BufferBinding args_l2 = indirect_state_.binding(offsetof(IndirectPipelineState, args_scan_l2));
    const BufferBinding args_add1 = indirect_state_.binding(offsetof(IndirectPipelineState, args_scan_add1));
    const BufferBinding args_add0 = indirect_state_.binding(offsetof(IndirectPipelineState, args_scan_add0));

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const BufferBinding ru_b = indirect_state_.binding(offsetof(IndirectPipelineState, radix_u) + pass * sizeof(RadixUniforms));
        ctx_.encode_compute_indirect(encoder, "radix_histogram_u32",
                                     {src_k->binding(), histograms_.binding(), ru_b},
                                     {}, args_radix, IGS_RADIX_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "scan_block_exclusive",
                                     {histograms_.binding(), histograms_scanned_.binding(), scan_sums_[0].binding(), scan_l0_u},
                                     {}, args_l0, IGS_SCAN_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "scan_block_exclusive",
                                     {scan_sums_[0].binding(), scan_sums_scanned_[0].binding(), scan_sums_[1].binding(), scan_l1_u},
                                     {}, args_l1, IGS_SCAN_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "scan_block_exclusive",
                                     {scan_sums_[1].binding(), scan_sums_scanned_[1].binding(), scan_sums_[2].binding(), scan_l2_u},
                                     {}, args_l2, IGS_SCAN_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "scan_add_block_offsets",
                                     {scan_sums_scanned_[0].binding(), scan_sums_scanned_[1].binding(), scan_l1_u},
                                     {}, args_add1, IGS_SCAN_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "scan_add_block_offsets",
                                     {histograms_scanned_.binding(), scan_sums_scanned_[0].binding(), scan_l0_u},
                                     {}, args_add0, IGS_SCAN_THREADS, 1, 1, true);
        ctx_.encode_compute_indirect(encoder, "radix_scatter_u32",
                                     {src_k->binding(), src_v->binding(),
                                      dst_k->binding(), dst_v->binding(),
                                      histograms_scanned_.binding(), ru_b},
                                     {}, args_radix, IGS_RADIX_THREADS, 1, 1, true);
        std::swap(src_k, dst_k);
        std::swap(src_v, dst_v);
    }

    ctx_.encode_compute_indirect(encoder, "identify_tile_ranges_u32",
                                 {keys_a_.binding(), tile_ranges_.binding(),
                                  indirect_state_.binding(offsetof(IndirectPipelineState, bin_u))},
                                 {},
                                 indirect_state_.binding(offsetof(IndirectPipelineState, args_ranges)),
                                 256, 1, 1, true);
    last_sorted_vals_ = &vals_a_;
}

void MetalRasterizer::encode_training_prepare_and_bin_indirect(
    void* encoder,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    MetalBuffer& out_chw_buf) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    ++forward_generation_;
    void* dev = ctx_.mtl_device();
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    out_chw_buf.resize(dev, pixels * 3u * sizeof(float));
    n_contrib_.resize(dev, pixels * sizeof(uint32_t));
    final_T_.resize(dev, pixels * sizeof(float));
    tile_max_contrib_.resize(dev, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
    tile_ranges_.reserve(dev, static_cast<size_t>(num_tiles) * sizeof(TileRange));

    if (!indirect_cap_forced_) {
        const uint32_t hint = std::max(last_indirect_total_ * 3u / 2u, std::max(count_ * 4u, 512u * 1024u));
        ensure_indirect_pair_capacity(hint);
    } else {
        indirect_state_.resize(dev, sizeof(IndirectPipelineState));
    }

    PreprocessUniforms pu = make_preprocess_uniforms(
        cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
        sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
    pu.is_2dgs = is_2dgs_ ? 1u : 0u;
    BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
    BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
    BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();

    ctx_.encode_compute(encoder, "preprocess_gaussians_training",
                        {means3D_.binding(), scales_raw_.binding(), rotations_.binding(), opacities_.binding(),
                         sh_dc_.binding(), sh_q, sh_f, projected_.binding(), rgb_opacity_.binding(),
                         tiles_touched_.binding(), clamped_mask_.binding(), visible_mask_.binding(), f3d},
                        {{&pu, sizeof(pu)}},
                        count_, 1, 1, 128, 1, 1, true);
    encode_exclusive_scan_on_encoder(encoder, tiles_touched_, point_offsets_, count_, 0u, true);
    encode_binning_and_sort_indirect_on_encoder(encoder, width, height, true);
}

void MetalRasterizer::encode_compute_projected_normals(
    void* encoder,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier) {
    if (count_ == 0u) return;
    void* dev = ctx_.mtl_device();
    projected_normals_.resize(dev, static_cast<size_t>(count_) * 3u * sizeof(float));
    normal_meta_.resize(dev, static_cast<size_t>(count_) * sizeof(uint8_t));
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    PreprocessUniforms pu = make_preprocess_uniforms(
        cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
        sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
    pu.is_2dgs = is_2dgs_ ? 1u : 0u;
    ctx_.encode_compute(encoder, "compute_projected_normals",
                        {means3D_.binding(), scales_raw_.binding(), rotations_.binding(),
                         visible_mask_.binding(), projected_normals_.binding(), normal_meta_.binding()},
                        {{&pu, sizeof(pu)}},
                        count_, 1, 1, 128, 1, 1, true);
}

void MetalRasterizer::ensure_slice_buffers(uint32_t num_tiles) {
    void* dev = ctx_.mtl_device();
    tile_slice_ranges_.resize(dev, static_cast<size_t>(std::max(1u, num_tiles)) * sizeof(TileRange));
    if (slice_cap_ == 0u) {
        slice_cap_ = (slice_cap_override_ > 0u) ? slice_cap_override_ : IGS_SLICE_CAP_DEFAULT;
        tile_slices_.resize(dev, static_cast<size_t>(slice_cap_) * sizeof(TileSlice));
        slice_states_.resize(dev, static_cast<size_t>(slice_cap_) * IGS_BLOCK_SIZE * sizeof(float) * 4u);
        slice_active_.resize(dev, static_cast<size_t>(slice_cap_) * sizeof(uint32_t));
        slice_meta_.resize(dev, sizeof(SliceMeta));
    }
}

void MetalRasterizer::encode_forward_training_sliced(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& sorted_vals,
    MetalBuffer& out_chw_buf) {
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    ensure_slice_buffers(num_tiles);

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    SliceBuildUniforms sbu{};
    sbu.num_tiles = num_tiles;
    sbu.slice_cap = slice_cap_;
    sbu.slice_len = IGS_SLICE_LEN;

    // Reset counter + overflow (first 8 bytes of SliceMeta).
    ctx_.encode_fill_buffer(encoder, slice_meta_.binding(), 8u, 0u, true);
    ctx_.encode_compute(encoder, "build_tile_slices",
                        {tile_ranges_.binding(),
                         tile_slice_ranges_.binding(),
                         tile_slices_.binding(),
                         slice_active_.binding(),
                         slice_meta_.binding(offsetof(SliceMeta, counter)),
                         slice_meta_.binding(offsetof(SliceMeta, overflow))},
                        {{&sbu, sizeof(sbu)}},
                        num_tiles, 1, 1, 128, 1, 1, true);
    ctx_.encode_compute(encoder, "prepare_slice_dispatch",
                        {slice_meta_.binding()},
                        {{&sbu, sizeof(sbu)}},
                        1, 1, 1, 1, 1, 1, true);
    ctx_.encode_compute(encoder, "render_forward_training_short",
                        {tile_ranges_.binding(),
                         sorted_vals.binding(),
                         projected_.binding(),
                         rgb_opacity_.binding(),
                         out_chw_buf.binding(),
                         n_contrib_.binding(),
                         final_T_.binding(),
                         tile_max_contrib_.binding(),
                         tile_slice_ranges_.binding()},
                        {{&ru, sizeof(ru)}},
                        grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                        IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    // Short tiles and sliced straggler tiles write disjoint buffers (out_chw/n_contrib/T vs slice_states).
    ctx_.encode_compute_indirect(encoder, "render_forward_slices",
                                 {tile_slices_.binding(),
                                  sorted_vals.binding(),
                                  projected_.binding(),
                                  rgb_opacity_.binding(),
                                  slice_states_.binding()},
                                 {{&ru, sizeof(ru)}},
                                 slice_meta_.binding(offsetof(SliceMeta, args_slices)),
                                 IGS_BLOCK_X, IGS_BLOCK_Y, 1, false);
    ctx_.encode_compute(encoder, "join_slices_forward",
                        {tile_slice_ranges_.binding(),
                         slice_states_.binding(),
                         slice_active_.binding(),
                         out_chw_buf.binding(),
                         n_contrib_.binding(),
                         final_T_.binding(),
                         tile_max_contrib_.binding()},
                        {{&ru, sizeof(ru)}},
                        grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                        IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    last_fwd_used_slices_ = true;
    last_fwd_out_chw_ = &out_chw_buf;
}

void MetalRasterizer::encode_forward_training_render_indirect(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    MetalBuffer& out_chw_buf,
    MetalBuffer* out_depth_buf,
    MetalBuffer* out_normal_buf) {
    last_fwd_used_slices_ = false;
    last_fwd_out_chw_ = nullptr;
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (out_depth_buf && out_normal_buf) {
        const size_t pixels = static_cast<size_t>(width) * height;
        out_depth_buf->resize(ctx_.mtl_device(), pixels * sizeof(float));
        out_normal_buf->resize(ctx_.mtl_device(), pixels * 3u * sizeof(float));
        dist_meta_.resize(ctx_.mtl_device(), pixels * 2u * sizeof(float));
        ctx_.encode_compute(encoder, "render_forward_training_depth_normal",
                            {tile_ranges_.binding(), vals_a_.binding(), projected_.binding(),
                             rgb_opacity_.binding(), projected_normals_.binding(),
                             out_chw_buf.binding(), n_contrib_.binding(), final_T_.binding(),
                             tile_max_contrib_.binding(), out_depth_buf->binding(), out_normal_buf->binding(),
                             dist_meta_.binding()},
                            {{&ru, sizeof(ru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    } else if (out_depth_buf) {
        out_depth_buf->resize(ctx_.mtl_device(), static_cast<size_t>(width) * height * sizeof(float));
        ctx_.encode_compute(encoder, "render_forward_training_depth",
                            {tile_ranges_.binding(), vals_a_.binding(), projected_.binding(),
                             rgb_opacity_.binding(), out_chw_buf.binding(), n_contrib_.binding(),
                             final_T_.binding(), tile_max_contrib_.binding(), out_depth_buf->binding()},
                            {{&ru, sizeof(ru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    } else if (tile_slicing_) {
        encode_forward_training_sliced(encoder, width, height, bg, vals_a_, out_chw_buf);
    } else {
        ctx_.encode_compute(encoder, "render_forward_training",
                            {tile_ranges_.binding(), vals_a_.binding(), projected_.binding(),
                             rgb_opacity_.binding(), out_chw_buf.binding(), n_contrib_.binding(),
                             final_T_.binding(), tile_max_contrib_.binding()},
                            {{&ru, sizeof(ru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    }
    last_sorted_vals_ = &vals_a_;
}

void MetalRasterizer::encode_backward_preprocess_indirect(
    void* encoder,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    const MetalBuffer& projected_grads_buf,
    MetalBuffer& grad_means3D,
    MetalBuffer& grad_scales_raw,
    MetalBuffer& grad_rotations,
    MetalBuffer& grad_opacities,
    MetalBuffer& grad_sh_dc,
    MetalBuffer& grad_sh_rest,
    const MetalBuffer* grad_depth_proj,
    MetalBuffer* grad_cam_pose) {
    if (count_ == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count_);
    grad_means3D.resize(dev, P * 3u * sizeof(float));
    grad_scales_raw.resize(dev, P * 3u * sizeof(float));
    grad_rotations.resize(dev, P * 4u * sizeof(float));
    grad_opacities.resize(dev, P * sizeof(float));
    grad_sh_dc.resize(dev, P * 3u * sizeof(float));
    grad_sh_rest.resize(dev, P * IGS_SH_REST_VALUES * sizeof(float));

    const bool has_dg = (grad_depth_proj != nullptr && grad_depth_proj->valid());
    const bool opt_pose = (grad_cam_pose != nullptr);
    if (opt_pose) {
        grad_cam_pose->resize(dev, 8u * sizeof(float));
    } else if (!dummy_pose_grad_.valid() || dummy_pose_grad_.size_bytes() < 8u * sizeof(float)) {
        dummy_pose_grad_.resize(dev, 8u * sizeof(float));
    }
    BackwardPreprocessUniforms bpu{};
    std::memcpy(bpu.viewmatrix, cam.viewmatrix, sizeof(bpu.viewmatrix));
    bpu.cam_pos[0] = cam.campos[0];
    bpu.cam_pos[1] = cam.campos[1];
    bpu.cam_pos[2] = cam.campos[2];
    bpu.limx = IGS_FRUSTUM_GUARD * cam.tan_fovx;
    bpu.limy = IGS_FRUSTUM_GUARD * cam.tan_fovy;
    bpu.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    bpu.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    bpu.scale_modifier = scale_modifier;
    bpu.num_gaussians = count_;
    bpu.sh_degree = sh_degree_;
    bpu.sh_rest_is_float = sh_rest_is_float_ ? 1u : 0u;
    bpu.filter_2d_var = filter_2d_var_;
    bpu.has_filter_3d = has_filter_3d_ ? 1u : 0u;
    bpu.has_depth_grad = has_dg ? 1u : 0u;
    bpu.flags = (is_2dgs_ ? 1u : 0u) | (opt_pose ? 4u : 0u);

    BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
    BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
    BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();
    BufferBinding dg = has_dg ? grad_depth_proj->binding() : opacities_.binding();
    BufferBinding pg = opt_pose ? grad_cam_pose->binding() : dummy_pose_grad_.binding();

    ctx_.encode_compute_indirect(encoder, "backward_preprocess",
                                 {means3D_.binding(), scales_raw_.binding(), rotations_.binding(),
                                  opacities_.binding(), sh_q, sh_f, clamped_mask_.binding(),
                                  visible_mask_.binding(), projected_grads_buf.binding(),
                                  grad_means3D.binding(), grad_scales_raw.binding(), grad_rotations.binding(),
                                  grad_opacities.binding(), grad_sh_dc.binding(), grad_sh_rest.binding(),
                                  f3d, dg, pg},
                                 {{&bpu, sizeof(bpu)}},
                                 indirect_state_.binding(offsetof(IndirectPipelineState, args_bwd_prep)),
                                 128, 1, 1, true);
}

uint32_t MetalRasterizer::encode_radix_sort(
    void* cmd_buf,
    uint32_t count,
    uint32_t active_bits,
    MetalBuffer*& sorted_keys,
    MetalBuffer*& sorted_vals) {
    if (count <= 1u) {
        sorted_keys = &keys_a_;
        sorted_vals = &vals_a_;
        return 0u;
    }
    void* enc = ctx_.begin_compute_encoder(cmd_buf);
    const uint32_t passes = encode_radix_sort_on_encoder(enc, count, active_bits, sorted_keys, sorted_vals);
    MetalContext::end_compute_encoder(enc);
    return passes;
}

void MetalRasterizer::radix_sort_pairs(
    MetalBuffer& keys_in, MetalBuffer& vals_in,
    uint32_t count, uint32_t active_bits,
    MetalBuffer** out_keys, MetalBuffer** out_vals,
    void* cmd_buf) {
    if (count == 0u) {
        *out_keys = &keys_in;
        *out_vals = &vals_in;
        return;
    }
    void* dev = ctx_.mtl_device();
    ensure_pair_capacity(count);
    std::memcpy(keys_a_.data(), keys_in.data(), static_cast<size_t>(count) * sizeof(uint64_t));
    std::memcpy(vals_a_.data(), vals_in.data(), static_cast<size_t>(count) * sizeof(uint32_t));
    MetalBuffer* sk = nullptr;
    MetalBuffer* sv = nullptr;
    if (cmd_buf) {
        encode_radix_sort(cmd_buf, count, active_bits, sk, sv);
    } else {
        void* cb = ctx_.begin_command_buffer();
        encode_radix_sort(cb, count, active_bits, sk, sv);
        MetalContext::commit_and_wait(cb);
    }
    *out_keys = sk;
    *out_vals = sv;
    (void)dev;
}

void MetalRasterizer::radix_sort_pairs_u32(
    MetalBuffer& keys_in, MetalBuffer& vals_in,
    uint32_t count,
    MetalBuffer** out_keys, MetalBuffer** out_vals,
    void* cmd_buf) {
    if (count == 0u) {
        *out_keys = &keys_in;
        *out_vals = &vals_in;
        return;
    }
    ensure_pair_capacity(count);
    std::memcpy(keys_a_.data(), keys_in.data(), static_cast<size_t>(count) * sizeof(uint32_t));
    std::memcpy(vals_a_.data(), vals_in.data(), static_cast<size_t>(count) * sizeof(uint32_t));
    MetalBuffer* sk = nullptr;
    MetalBuffer* sv = nullptr;
    if (cmd_buf) {
        void* enc = ctx_.begin_compute_encoder(cmd_buf);
        encode_radix_sort_u32_on_encoder(enc, count, sk, sv);
        MetalContext::end_compute_encoder(enc);
    } else {
        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        encode_radix_sort_u32_on_encoder(enc, count, sk, sv);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);
    }
    *out_keys = sk;
    *out_vals = sv;
}

void MetalRasterizer::ensure_pair_capacity(uint32_t pairs) {
    void* dev = ctx_.mtl_device();
    const size_t k_bytes = static_cast<size_t>(pairs) * sizeof(uint64_t);
    const size_t v_bytes = static_cast<size_t>(pairs) * sizeof(uint32_t);
    if (keys_a_.capacity_bytes() < k_bytes) {
        // Grow with headroom to avoid frequent reallocations when camera moves.
        const size_t grown_pairs = std::max<size_t>(pairs, keys_a_.capacity_bytes() / sizeof(uint64_t) * 3u / 2u);
        keys_a_.reserve(dev, grown_pairs * sizeof(uint64_t));
        keys_b_.reserve(dev, grown_pairs * sizeof(uint64_t));
        vals_a_.reserve(dev, grown_pairs * sizeof(uint32_t));
        vals_b_.reserve(dev, grown_pairs * sizeof(uint32_t));
    }
    (void)v_bytes;
}

void MetalRasterizer::prepare_and_count(
    void* cmd_buf,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    uint32_t& grid_x, uint32_t& grid_y, uint32_t& num_tiles,
    float jitter_x, float jitter_y) {
    grid_x = div_up(width, IGS_BLOCK_X);
    grid_y = div_up(height, IGS_BLOCK_Y);
    num_tiles = grid_x * grid_y;
    tile_ranges_.reserve(ctx_.mtl_device(), static_cast<size_t>(num_tiles) * sizeof(TileRange));

    PreprocessUniforms pu = make_preprocess_uniforms(
        cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
        sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
    if (has_opacity_linear_) pu.is_2dgs |= 2u;
    pu.jitter_x = jitter_x;
    pu.jitter_y = jitter_y;
    pu.min_opacity_cutoff = min_opacity_cutoff_;
    pu.max_scale_cutoff = max_scale_cutoff_;

    dispatch_preprocess_inference(cmd_buf, pu);
}

RenderTimings MetalRasterizer::render_to_buffer(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    float scale_modifier,
    std::vector<float>& out_chw,
    bool profile_stages) {
    ++forward_generation_;
    RenderTimings timings{};
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t out_floats = pixels * 3u;
    out_chw_buf_.resize(ctx_.mtl_device(), out_floats * sizeof(float));
    out_chw.resize(out_floats);

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = div_up(width, IGS_BLOCK_X);
    ru.grid_y = div_up(height, IGS_BLOCK_Y);
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (count_ == 0u) {
        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "fill_background_buffer",
                              {{out_chw_buf_.mtl_buffer(), 0}},
                              {{&ru, sizeof(ru)}},
                              width, height, 1, 16, 8, 1);
        timings.forward_ms = MetalContext::commit_and_wait(cb);
        timings.total_ms = timings.forward_ms;
        last_pairs_ = 0u;
        std::memcpy(out_chw.data(), out_chw_buf_.data(), out_floats * sizeof(float));
        return timings;
    }

    const uint32_t grid_x_ind = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y_ind = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles_ind = grid_x_ind * grid_y_ind;

    // Fast path: single-CB GPU-driven indirect pipeline (zero mid-frame CPU wait).
    if (!profile_stages && num_tiles_ind <= 65535u) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!indirect_cap_forced_) {
                const uint32_t hint = std::max(last_indirect_total_ * 3u / 2u, std::max(count_ * 4u, 512u * 1024u));
                ensure_indirect_pair_capacity(hint);
            } else {
                indirect_state_.resize(ctx_.mtl_device(), sizeof(IndirectPipelineState));
            }
            tile_ranges_.reserve(ctx_.mtl_device(), static_cast<size_t>(num_tiles_ind) * sizeof(TileRange));

            PreprocessUniforms pu = make_preprocess_uniforms(
                cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
                sh_rest_is_float_, grid_x_ind, grid_y_ind, has_filter_3d_, filter_2d_var_, is_2dgs_);
            pu.min_opacity_cutoff = min_opacity_cutoff_;
            pu.max_scale_cutoff = max_scale_cutoff_;
            if (has_opacity_linear_) pu.is_2dgs |= 2u;
            void* cb = ctx_.begin_command_buffer();
            void* enc = ctx_.begin_compute_encoder(cb);
            encode_preprocess_inference(enc, pu, true);
            encode_exclusive_scan_on_encoder(enc, tiles_touched_, point_offsets_, count_, 0u, true);
            encode_binning_and_sort_indirect_on_encoder(enc, width, height, false);
            ctx_.encode_compute(enc, "render_forward_buffer",
                                {tile_ranges_.binding(), vals_a_.binding(), projected_.binding(),
                                 rgb_opacity_.binding(), out_chw_buf_.binding()},
                                {{&ru, sizeof(ru)}},
                                grid_x_ind * IGS_BLOCK_X, grid_y_ind * IGS_BLOCK_Y, 1,
                                IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
            MetalContext::end_compute_encoder(enc);
            timings.total_ms = MetalContext::commit_and_wait(cb);
            timings.forward_ms = timings.total_ms;
            timings.sort_passes = 4u;

            uint32_t total_pairs = 0u;
            const bool overflow = read_indirect_overflow(total_pairs);
            timings.total_pairs = total_pairs;
            record_indirect_pairs(total_pairs);
            if (!overflow) {
                std::memcpy(out_chw.data(), out_chw_buf_.data(), out_floats * sizeof(float));
                return timings;
            }
            indirect_cap_forced_ = false;
            ensure_indirect_pair_capacity(std::max(total_pairs * 3u / 2u, indirect_pair_capacity_ * 2u));
        }
        throw std::runtime_error("render_to_buffer: indirect pair buffer overflowed after retry");
    }

    uint32_t grid_x = 0, grid_y = 0, num_tiles = 0;
    if (profile_stages) {
        void* cb_pre = ctx_.begin_command_buffer();
        prepare_and_count(cb_pre, cam, width, height, scale_modifier, grid_x, grid_y, num_tiles);
        timings.preprocess_ms = MetalContext::commit_and_wait(cb_pre);

        void* cb_scan = ctx_.begin_command_buffer();
        encode_exclusive_scan(cb_scan, tiles_touched_, point_offsets_, count_, 0u, true);
        timings.scan_ms = MetalContext::commit_and_wait(cb_scan);
    } else {
        void* cb1 = ctx_.begin_command_buffer();
        prepare_and_count(cb1, cam, width, height, scale_modifier, grid_x, grid_y, num_tiles);
        encode_exclusive_scan(cb1, tiles_touched_, point_offsets_, count_, 0u, true);
        timings.preprocess_ms = MetalContext::commit_and_wait(cb1);
    }

    const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
    timings.total_pairs = total_pairs;
    last_pairs_ = total_pairs;

    if (total_pairs == 0u) {
        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "fill_background_buffer",
                              {{out_chw_buf_.mtl_buffer(), 0}},
                              {{&ru, sizeof(ru)}},
                              width, height, 1, 16, 8, 1);
        timings.forward_ms = MetalContext::commit_and_wait(cb);
        timings.total_ms = timings.preprocess_ms + timings.scan_ms + timings.forward_ms;
        std::memcpy(out_chw.data(), out_chw_buf_.data(), out_floats * sizeof(float));
        return timings;
    }

    ensure_pair_capacity(total_pairs);
    BinningUniforms bu{};
    bu.num_gaussians = count_;
    bu.num_tiles = num_tiles;
    bu.num_pairs = total_pairs;
    bu.grid_x = grid_x;
    bu.grid_y = grid_y;
    bu.compact_box_mult = compact_box_mult_;
    bu.last_pixel_x = static_cast<float>(width - 1u);
    bu.last_pixel_y = static_cast<float>(height - 1u);

    const bool use_u32 = (num_tiles <= 65535u);
    if (use_u32) {
        bu.tile_bits = tile_bits_for_count(num_tiles);
        bu.depth_bits = 32u - bu.tile_bits;
    }
    const uint32_t active_bits = active_bits_for_tiles(num_tiles);
    MetalBuffer* sorted_keys = &keys_a_;
    MetalBuffer* sorted_vals = &vals_a_;

    if (profile_stages) {
        void* cb_dup = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb_dup, use_u32 ? "duplicate_with_keys_u32" : "duplicate_with_keys",
                              {{projected_.mtl_buffer(), 0},
                               {tiles_touched_.mtl_buffer(), 0},
                               {point_offsets_.mtl_buffer(), 0},
                               {keys_a_.mtl_buffer(), 0},
                               {vals_a_.mtl_buffer(), 0}},
                              {{&bu, sizeof(bu)}},
                              count_, 1, 1, 128, 1, 1);
        timings.duplicate_ms = MetalContext::commit_and_wait(cb_dup);

        void* cb_sort = ctx_.begin_command_buffer();
        if (use_u32) {
            void* enc_s = ctx_.begin_compute_encoder(cb_sort);
            timings.sort_passes = encode_radix_sort_u32_on_encoder(enc_s, total_pairs, sorted_keys, sorted_vals);
            MetalContext::end_compute_encoder(enc_s);
        } else {
            timings.sort_passes = encode_radix_sort(cb_sort, total_pairs, active_bits, sorted_keys, sorted_vals);
        }
        timings.sort_ms = MetalContext::commit_and_wait(cb_sort);

        void* cb_rng = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb_rng, "clear_tile_ranges",
                              {{tile_ranges_.mtl_buffer(), 0}},
                              {{&num_tiles, sizeof(num_tiles)}},
                              num_tiles, 1, 1, 256, 1, 1);
        ctx_.dispatch_compute(cb_rng, use_u32 ? "identify_tile_ranges_u32" : "identify_tile_ranges",
                              {{sorted_keys->mtl_buffer(), 0}, {tile_ranges_.mtl_buffer(), 0}},
                              {{&bu, sizeof(bu)}},
                              total_pairs, 1, 1, 256, 1, 1);
        timings.ranges_ms = MetalContext::commit_and_wait(cb_rng);

        void* cb_fwd = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb_fwd, "render_forward_buffer",
                              {{tile_ranges_.mtl_buffer(), 0},
                               {sorted_vals->mtl_buffer(), 0},
                               {projected_.mtl_buffer(), 0},
                               {rgb_opacity_.mtl_buffer(), 0},
                               {out_chw_buf_.mtl_buffer(), 0}},
                              {{&ru, sizeof(ru)}},
                              grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                              IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        timings.forward_ms = MetalContext::commit_and_wait(cb_fwd);
    } else {
        void* cb2 = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb2);
        encode_binning_and_sort_on_encoder(enc, bu, sorted_keys, sorted_vals, timings.sort_passes);
        ctx_.encode_compute(enc, "render_forward_buffer",
                            {{tile_ranges_.mtl_buffer(), 0},
                             {sorted_vals->mtl_buffer(), 0},
                             {projected_.mtl_buffer(), 0},
                             {rgb_opacity_.mtl_buffer(), 0},
                             {out_chw_buf_.mtl_buffer(), 0}},
                            {{&ru, sizeof(ru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        MetalContext::end_compute_encoder(enc);
        timings.forward_ms = MetalContext::commit_and_wait(cb2);
    }

    timings.total_ms = timings.preprocess_ms + timings.scan_ms + timings.duplicate_ms
                     + timings.sort_ms + timings.ranges_ms + timings.forward_ms;
    std::memcpy(out_chw.data(), out_chw_buf_.data(), out_floats * sizeof(float));
    return timings;
}

RenderTimings MetalRasterizer::render_to_texture(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    float scale_modifier,
    void* mtl_texture,
    uint64_t* out_signal_value) {
    flush_pending_texture();
    ++forward_generation_;
    RenderTimings timings{};
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (count_ == 0u) {
        last_pairs_ = 0u;
        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        ctx_.encode_compute_texture(enc, "fill_background_texture", {}, {mtl_texture},
                                    {{&ru, sizeof(ru)}}, width, height, 1, 16, 8, 1, false);
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
        } else {
            timings.total_ms = MetalContext::commit_and_wait(cb);
        }
        return timings;
    }

    // 5K/6K fallback: 64-bit tile-depth sort when num_tiles > 65535.
    if (num_tiles > 65535u) {
        uint32_t gx = 0, gy = 0, nt = 0;
        void* cb1 = ctx_.begin_command_buffer();
        prepare_and_count(cb1, cam, width, height, scale_modifier, gx, gy, nt);
        encode_exclusive_scan(cb1, tiles_touched_, point_offsets_, count_, 0u, true);
        timings.preprocess_ms = MetalContext::commit_and_wait(cb1);
        const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
        timings.total_pairs = total_pairs;
        last_pairs_ = total_pairs;
        void* cb2 = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb2);
        if (total_pairs == 0u) {
            ctx_.encode_compute_texture(enc, "fill_background_texture", {}, {mtl_texture},
                                        {{&ru, sizeof(ru)}}, width, height, 1, 16, 8, 1, false);
        } else {
            ensure_pair_capacity(total_pairs);
            BinningUniforms bu{};
            bu.num_gaussians = count_; bu.num_tiles = nt; bu.num_pairs = total_pairs;
            bu.grid_x = gx; bu.grid_y = gy; bu.compact_box_mult = compact_box_mult_;
            bu.last_pixel_x = static_cast<float>(width - 1u);
            bu.last_pixel_y = static_cast<float>(height - 1u);
            MetalBuffer* sk = &keys_a_; MetalBuffer* sv = &vals_a_;
            encode_binning_and_sort_on_encoder(enc, bu, sk, sv, timings.sort_passes);
            ctx_.encode_compute_texture(enc, "render_forward_texture",
                                        {tile_ranges_.binding(), sv->binding(), projected_.binding(), rgb_opacity_.binding()},
                                        {mtl_texture}, {{&ru, sizeof(ru)}},
                                        gx * IGS_BLOCK_X, gy * IGS_BLOCK_Y, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        }
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb2);
            pending_tex_cb_ = cb2;
        } else {
            timings.forward_ms = MetalContext::commit_and_wait(cb2);
            timings.total_ms = timings.preprocess_ms + timings.forward_ms;
        }
        return timings;
    }

    const int max_attempts = out_signal_value ? 1 : 2;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (!indirect_cap_forced_) {
            const uint32_t hint = std::max(last_indirect_total_ * 3u / 2u, std::max(count_ * 4u, 512u * 1024u));
            ensure_indirect_pair_capacity(hint);
        } else {
            indirect_state_.resize(ctx_.mtl_device(), sizeof(IndirectPipelineState));
        }
        tile_ranges_.reserve(ctx_.mtl_device(), static_cast<size_t>(num_tiles) * sizeof(TileRange));

        PreprocessUniforms pu = make_preprocess_uniforms(
            cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
            sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
        pu.min_opacity_cutoff = min_opacity_cutoff_;
        pu.max_scale_cutoff = max_scale_cutoff_;
        if (has_opacity_linear_) pu.is_2dgs |= 2u;

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        encode_preprocess_inference(enc, pu, true);
        encode_exclusive_scan_on_encoder(enc, tiles_touched_, point_offsets_, count_, 0u, true);
        encode_binning_and_sort_indirect_on_encoder(enc, width, height, false);
        ctx_.encode_compute_texture(enc, "render_forward_texture",
                                    {tile_ranges_.binding(), vals_a_.binding(),
                                     projected_.binding(), rgb_opacity_.binding()},
                                    {mtl_texture},
                                    {{&ru, sizeof(ru)}},
                                    grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                                    IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        MetalContext::end_compute_encoder(enc);
        timings.sort_passes = 4u;

        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
            timings.total_pairs = last_indirect_total_;
            return timings;
        }

        timings.total_ms = MetalContext::commit_and_wait(cb);
        timings.forward_ms = timings.total_ms;
        uint32_t total_pairs = 0u;
        const bool overflow = read_indirect_overflow(total_pairs);
        timings.total_pairs = total_pairs;
        record_indirect_pairs(total_pairs);
        if (!overflow) return timings;
        indirect_cap_forced_ = false;
        ensure_indirect_pair_capacity(std::max(total_pairs * 3u / 2u, indirect_pair_capacity_ * 2u));
    }
    return timings;
}

RenderTimings MetalRasterizer::render_depth_to_texture(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float near_depth, float far_depth,
    float scale_modifier,
    void* mtl_texture,
    uint64_t* out_signal_value) {
    flush_pending_texture();
    ++forward_generation_;
    RenderTimings timings{};
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = 1.0f / std::max(near_depth, 1.0e-3f);
    ru.bg_g = 1.0f / std::max(far_depth, near_depth + 1.0e-3f);
    ru.bg_b = 0.0f;

    if (count_ == 0u) {
        last_pairs_ = 0u;
        RenderUniforms bg_ru = ru;
        bg_ru.bg_r = 0.05f;
        bg_ru.bg_g = 0.06f;
        bg_ru.bg_b = 0.08f;
        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        ctx_.encode_compute_texture(enc, "fill_background_texture", {}, {mtl_texture},
                                    {{&bg_ru, sizeof(bg_ru)}}, width, height, 1, 16, 8, 1, false);
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
        } else {
            timings.total_ms = MetalContext::commit_and_wait(cb);
        }
        return timings;
    }

    // 5K/6K fallback: 64-bit tile-depth sort when num_tiles > 65535.
    if (num_tiles > 65535u) {
        uint32_t gx = 0, gy = 0, nt = 0;
        void* cb1 = ctx_.begin_command_buffer();
        prepare_and_count(cb1, cam, width, height, scale_modifier, gx, gy, nt);
        encode_exclusive_scan(cb1, tiles_touched_, point_offsets_, count_, 0u, true);
        timings.preprocess_ms = MetalContext::commit_and_wait(cb1);
        const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
        timings.total_pairs = total_pairs;
        last_pairs_ = total_pairs;
        void* cb2 = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb2);
        if (total_pairs == 0u) {
            RenderUniforms bg_ru = ru;
            bg_ru.bg_r = 0.05f; bg_ru.bg_g = 0.06f; bg_ru.bg_b = 0.08f;
            ctx_.encode_compute_texture(enc, "fill_background_texture", {}, {mtl_texture},
                                        {{&bg_ru, sizeof(bg_ru)}}, width, height, 1, 16, 8, 1, false);
        } else {
            ensure_pair_capacity(total_pairs);
            BinningUniforms bu{};
            bu.num_gaussians = count_; bu.num_tiles = nt; bu.num_pairs = total_pairs;
            bu.grid_x = gx; bu.grid_y = gy; bu.compact_box_mult = compact_box_mult_;
            bu.last_pixel_x = static_cast<float>(width - 1u);
            bu.last_pixel_y = static_cast<float>(height - 1u);
            MetalBuffer* sk = &keys_a_; MetalBuffer* sv = &vals_a_;
            encode_binning_and_sort_on_encoder(enc, bu, sk, sv, timings.sort_passes);
            ctx_.encode_compute_texture(enc, "render_forward_depth_texture",
                                        {tile_ranges_.binding(), sv->binding(), projected_.binding(), rgb_opacity_.binding()},
                                        {mtl_texture}, {{&ru, sizeof(ru)}},
                                        gx * IGS_BLOCK_X, gy * IGS_BLOCK_Y, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        }
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb2);
            pending_tex_cb_ = cb2;
        } else {
            timings.forward_ms = MetalContext::commit_and_wait(cb2);
            timings.total_ms = timings.preprocess_ms + timings.forward_ms;
        }
        return timings;
    }

    const int max_attempts = out_signal_value ? 1 : 2;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (!indirect_cap_forced_) {
            const uint32_t hint = std::max(last_indirect_total_ * 3u / 2u, std::max(count_ * 4u, 512u * 1024u));
            ensure_indirect_pair_capacity(hint);
        } else {
            indirect_state_.resize(ctx_.mtl_device(), sizeof(IndirectPipelineState));
        }
        tile_ranges_.reserve(ctx_.mtl_device(), static_cast<size_t>(num_tiles) * sizeof(TileRange));

        PreprocessUniforms pu = make_preprocess_uniforms(
            cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
            sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
        pu.min_opacity_cutoff = min_opacity_cutoff_;
        pu.max_scale_cutoff = max_scale_cutoff_;
        if (has_opacity_linear_) pu.is_2dgs |= 2u;

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        encode_preprocess_inference(enc, pu, true);
        encode_exclusive_scan_on_encoder(enc, tiles_touched_, point_offsets_, count_, 0u, true);
        encode_binning_and_sort_indirect_on_encoder(enc, width, height, false);
        ctx_.encode_compute_texture(enc, "render_forward_depth_texture",
                                    {tile_ranges_.binding(), vals_a_.binding(),
                                     projected_.binding(), rgb_opacity_.binding()},
                                    {mtl_texture},
                                    {{&ru, sizeof(ru)}},
                                    grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                                    IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        MetalContext::end_compute_encoder(enc);
        timings.sort_passes = 4u;

        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
            timings.total_pairs = last_indirect_total_;
            return timings;
        }

        timings.total_ms = MetalContext::commit_and_wait(cb);
        timings.forward_ms = timings.total_ms;
        uint32_t total_pairs = 0u;
        const bool overflow = read_indirect_overflow(total_pairs);
        timings.total_pairs = total_pairs;
        record_indirect_pairs(total_pairs);
        if (!overflow) return timings;
        indirect_cap_forced_ = false;
        ensure_indirect_pair_capacity(std::max(total_pairs * 3u / 2u, indirect_pair_capacity_ * 2u));
    }
    return timings;
}

void MetalRasterizer::decode_sh_rest(
    const int8_t* sh_rest_q, size_t bytes, uint32_t count, std::vector<float>& out_rgb) {
    out_rgb.resize(static_cast<size_t>(count) * IGS_SH_REST_COEFFS * 3u);
    if (count == 0u) return;
    MetalBuffer in_buf = ctx_.make_buffer(bytes);
    std::memcpy(in_buf.data(), sh_rest_q, bytes);
    MetalBuffer out_buf = ctx_.make_buffer(out_rgb.size() * sizeof(float));

    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "decode_sh_rest_test",
                          {{in_buf.mtl_buffer(), 0}, {out_buf.mtl_buffer(), 0}},
                          {{&count, sizeof(count)}},
                          count, 1, 1, 128, 1, 1);
    MetalContext::commit_and_wait(cb);
    std::memcpy(out_rgb.data(), out_buf.data(), out_rgb.size() * sizeof(float));
}

void* MetalRasterizer::forward_training_prepare_submit_async(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    ++forward_generation_;
    if (count_ == 0u) return nullptr;
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    PreprocessUniforms pu = make_preprocess_uniforms(
        cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
        sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
    BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
    BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
    BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();

    void* cb1 = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb1);
    ctx_.encode_compute(enc, "preprocess_gaussians_training",
                        {means3D_.binding(),
                         scales_raw_.binding(),
                         rotations_.binding(),
                         opacities_.binding(),
                         sh_dc_.binding(),
                         sh_q,
                         sh_f,
                         projected_.binding(),
                         rgb_opacity_.binding(),
                         tiles_touched_.binding(),
                         clamped_mask_.binding(),
                         visible_mask_.binding(),
                         f3d},
                        {{&pu, sizeof(pu)}},
                        count_, 1, 1, 128, 1, 1);
    encode_exclusive_scan_on_encoder(enc, tiles_touched_, point_offsets_, count_, 0u, true);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_async(cb1);
    return cb1;
}

uint32_t MetalRasterizer::forward_training_prepare_finish_async(
    void* cb1,
    uint32_t width, uint32_t height,
    MetalBuffer& out_chw_buf,
    RenderTimings* timings) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    void* dev = ctx_.mtl_device();
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    double pre_ms = 0.0;
    if (cb1) {
        pre_ms = MetalContext::wait_completed(cb1);
    }
    if (timings) timings->preprocess_ms = pre_ms;

    out_chw_buf.resize(dev, pixels * 3u * sizeof(float));
    n_contrib_.resize(dev, pixels * sizeof(uint32_t));
    final_T_.resize(dev, pixels * sizeof(float));
    tile_max_contrib_.resize(dev, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
    tile_ranges_.reserve(dev, static_cast<size_t>(num_tiles) * sizeof(TileRange));

    if (count_ == 0u) {
        last_pairs_ = 0u;
        last_sorted_vals_ = nullptr;
        if (timings) timings->total_pairs = 0u;
        return 0u;
    }

    const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
    last_pairs_ = total_pairs;
    if (timings) timings->total_pairs = total_pairs;
    if (total_pairs > 0u) ensure_pair_capacity(total_pairs);
    return total_pairs;
}

uint32_t MetalRasterizer::forward_training_prepare(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    MetalBuffer& out_chw_buf,
    RenderTimings* timings,
    bool profile_stages) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    if (!profile_stages) {
        void* cb1 = forward_training_prepare_submit_async(cam, width, height, scale_modifier);
        return forward_training_prepare_finish_async(cb1, width, height, out_chw_buf, timings);
    }
    ++forward_generation_;

    void* dev = ctx_.mtl_device();
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    out_chw_buf.resize(dev, pixels * 3u * sizeof(float));
    n_contrib_.resize(dev, pixels * sizeof(uint32_t));
    final_T_.resize(dev, pixels * sizeof(float));
    tile_max_contrib_.resize(dev, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
    tile_ranges_.reserve(dev, static_cast<size_t>(num_tiles) * sizeof(TileRange));

    if (count_ == 0u) {
        last_pairs_ = 0u;
        last_sorted_vals_ = nullptr;
        if (timings) timings->total_pairs = 0u;
        return 0u;
    }

    PreprocessUniforms pu = make_preprocess_uniforms(
        cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
        sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
    BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
    BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
    BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();

    void* cb_pre = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb_pre, "preprocess_gaussians_training",
                          {means3D_.binding(),
                           scales_raw_.binding(),
                           rotations_.binding(),
                           opacities_.binding(),
                           sh_dc_.binding(),
                           sh_q,
                           sh_f,
                           projected_.binding(),
                           rgb_opacity_.binding(),
                           tiles_touched_.binding(),
                           clamped_mask_.binding(),
                           visible_mask_.binding(),
                           f3d},
                          {{&pu, sizeof(pu)}},
                          count_, 1, 1, 128, 1, 1);
    const double pre_ms = MetalContext::commit_and_wait(cb_pre);
    void* cb_scan = ctx_.begin_command_buffer();
    encode_exclusive_scan(cb_scan, tiles_touched_, point_offsets_, count_, 0u, true);
    const double scan_ms = MetalContext::commit_and_wait(cb_scan);
    if (timings) {
        timings->preprocess_ms = pre_ms;
        timings->scan_ms = scan_ms;
    }

    const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
    last_pairs_ = total_pairs;
    if (timings) timings->total_pairs = total_pairs;
    if (total_pairs > 0u) ensure_pair_capacity(total_pairs);
    return total_pairs;
}

void MetalRasterizer::encode_forward_training_render(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    MetalBuffer& out_chw_buf,
    RenderTimings* timings) {
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (count_ == 0u || last_pairs_ == 0u) {
        last_sorted_vals_ = nullptr;
        std::memset(n_contrib_.data(), 0, pixels * sizeof(uint32_t));
        std::memset(tile_max_contrib_.data(), 0, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
        ctx_.encode_compute(encoder, "fill_background_buffer",
                            {out_chw_buf.binding()},
                            {{&ru, sizeof(ru)}},
                            width, height, 1, 16, 8, 1);
        return;
    }

    BinningUniforms bu{};
    bu.num_gaussians = count_;
    bu.num_tiles = num_tiles;
    bu.num_pairs = last_pairs_;
    bu.grid_x = grid_x;
    bu.grid_y = grid_y;
    bu.compact_box_mult = compact_box_mult_;
    bu.last_pixel_x = static_cast<float>(width - 1u);
    bu.last_pixel_y = static_cast<float>(height - 1u);

    MetalBuffer* sorted_keys = &keys_a_;
    MetalBuffer* sorted_vals = &vals_a_;
    uint32_t passes = 0u;
    encode_binning_and_sort_on_encoder(encoder, bu, sorted_keys, sorted_vals, passes);
    if (timings) timings->sort_passes = passes;
    last_fwd_used_slices_ = false;
    last_fwd_out_chw_ = nullptr;
    if (tile_slicing_) {
        encode_forward_training_sliced(encoder, width, height, bg, *sorted_vals, out_chw_buf);
    } else {
        ctx_.encode_compute(encoder, "render_forward_training",
                            {tile_ranges_.binding(),
                             sorted_vals->binding(),
                             projected_.binding(),
                             rgb_opacity_.binding(),
                             out_chw_buf.binding(),
                             n_contrib_.binding(),
                             final_T_.binding(),
                             tile_max_contrib_.binding()},
                            {{&ru, sizeof(ru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    }
    last_sorted_vals_ = sorted_vals;
}

void MetalRasterizer::encode_forward_training_render_depth(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    MetalBuffer& out_chw_buf,
    MetalBuffer& out_depth_buf,
    RenderTimings* timings) {
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    out_depth_buf.resize(ctx_.mtl_device(), pixels * sizeof(float));

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (count_ == 0u || last_pairs_ == 0u) {
        last_sorted_vals_ = nullptr;
        final_T_.resize(ctx_.mtl_device(), pixels * sizeof(float));
        std::memset(n_contrib_.data(), 0, pixels * sizeof(uint32_t));
        std::memset(tile_max_contrib_.data(), 0, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
        std::memset(out_depth_buf.data(), 0, pixels * sizeof(float));
        std::fill_n(final_T_.data_as<float>(), pixels, 1.0f);
        ctx_.encode_compute(encoder, "fill_background_buffer",
                            {out_chw_buf.binding()},
                            {{&ru, sizeof(ru)}},
                            width, height, 1, 16, 8, 1);
        return;
    }

    BinningUniforms bu{};
    bu.num_gaussians = count_;
    bu.num_tiles = num_tiles;
    bu.num_pairs = last_pairs_;
    bu.grid_x = grid_x;
    bu.grid_y = grid_y;
    bu.compact_box_mult = compact_box_mult_;
    bu.last_pixel_x = static_cast<float>(width - 1u);
    bu.last_pixel_y = static_cast<float>(height - 1u);

    MetalBuffer* sorted_keys = &keys_a_;
    MetalBuffer* sorted_vals = &vals_a_;
    uint32_t passes = 0u;
    encode_binning_and_sort_on_encoder(encoder, bu, sorted_keys, sorted_vals, passes);
    if (timings) timings->sort_passes = passes;
    ctx_.encode_compute(encoder, "render_forward_training_depth",
                        {tile_ranges_.binding(),
                         sorted_vals->binding(),
                         projected_.binding(),
                         rgb_opacity_.binding(),
                         out_chw_buf.binding(),
                         n_contrib_.binding(),
                         final_T_.binding(),
                         tile_max_contrib_.binding(),
                         out_depth_buf.binding()},
                        {{&ru, sizeof(ru)}},
                        grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                        IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    last_sorted_vals_ = sorted_vals;
}

void MetalRasterizer::encode_forward_training_render_depth_normal(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    MetalBuffer& out_chw_buf,
    MetalBuffer& out_depth_buf,
    MetalBuffer& out_normal_buf,
    RenderTimings* timings) {
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    out_depth_buf.resize(ctx_.mtl_device(), pixels * sizeof(float));
    out_normal_buf.resize(ctx_.mtl_device(), pixels * 3u * sizeof(float));
    dist_meta_.resize(ctx_.mtl_device(), pixels * 2u * sizeof(float));

    RenderUniforms ru{};
    ru.width = width;
    ru.height = height;
    ru.grid_x = grid_x;
    ru.grid_y = grid_y;
    ru.bg_r = bg[0];
    ru.bg_g = bg[1];
    ru.bg_b = bg[2];

    if (count_ == 0u || last_pairs_ == 0u) {
        last_sorted_vals_ = nullptr;
        final_T_.resize(ctx_.mtl_device(), pixels * sizeof(float));
        std::memset(n_contrib_.data(), 0, pixels * sizeof(uint32_t));
        std::memset(tile_max_contrib_.data(), 0, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
        std::memset(out_depth_buf.data(), 0, pixels * sizeof(float));
        std::memset(out_normal_buf.data(), 0, pixels * 3u * sizeof(float));
        std::memset(dist_meta_.data(), 0, pixels * 2u * sizeof(float));
        std::fill_n(final_T_.data_as<float>(), pixels, 1.0f);
        ctx_.encode_compute(encoder, "fill_background_buffer",
                            {out_chw_buf.binding()},
                            {{&ru, sizeof(ru)}},
                            width, height, 1, 16, 8, 1);
        return;
    }

    BinningUniforms bu{};
    bu.num_gaussians = count_;
    bu.num_tiles = num_tiles;
    bu.num_pairs = last_pairs_;
    bu.grid_x = grid_x;
    bu.grid_y = grid_y;
    bu.compact_box_mult = compact_box_mult_;
    bu.last_pixel_x = static_cast<float>(width - 1u);
    bu.last_pixel_y = static_cast<float>(height - 1u);

    MetalBuffer* sorted_keys = &keys_a_;
    MetalBuffer* sorted_vals = &vals_a_;
    uint32_t passes = 0u;
    encode_binning_and_sort_on_encoder(encoder, bu, sorted_keys, sorted_vals, passes);
    if (timings) timings->sort_passes = passes;
    ctx_.encode_compute(encoder, "render_forward_training_depth_normal",
                        {tile_ranges_.binding(),
                         sorted_vals->binding(),
                         projected_.binding(),
                         rgb_opacity_.binding(),
                         projected_normals_.binding(),
                         out_chw_buf.binding(),
                         n_contrib_.binding(),
                         final_T_.binding(),
                         tile_max_contrib_.binding(),
                         out_depth_buf.binding(),
                         out_normal_buf.binding(),
                         dist_meta_.binding()},
                        {{&ru, sizeof(ru)}},
                        grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                        IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    last_sorted_vals_ = sorted_vals;
}

void MetalRasterizer::encode_backward_render_depth_normal(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& dL_dpixels_buf,
    const MetalBuffer& dL_ddepth_buf,
    const MetalBuffer& rendered_depth_buf,
    const MetalBuffer& dL_dnormal_buf,
    MetalBuffer& projected_grads_buf,
    MetalBuffer& grad_depth_proj_buf,
    MetalBuffer& grad_normal_proj_buf,
    bool force_encode,
    float distort_weight,
    const MetalBuffer* mask_u8) {
    if (count_ == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t grad_bytes = static_cast<size_t>(count_) * IGS_PROJ_GRAD_FIELDS * sizeof(float);
    const size_t d_bytes = static_cast<size_t>(count_) * sizeof(float);
    const size_t n_bytes = static_cast<size_t>(count_) * 3u * sizeof(float);
    projected_grads_buf.resize(dev, grad_bytes);
    grad_depth_proj_buf.resize(dev, d_bytes);
    grad_normal_proj_buf.resize(dev, n_bytes);
    ctx_.encode_fill_buffer(encoder, projected_grads_buf.binding(), grad_bytes, 0u, true);
    ctx_.encode_fill_buffer(encoder, grad_depth_proj_buf.binding(), d_bytes, 0u, false);
    ctx_.encode_fill_buffer(encoder, grad_normal_proj_buf.binding(), n_bytes, 0u, false);

    if (force_encode || (last_pairs_ > 0u && last_sorted_vals_ != nullptr)) {
        const MetalBuffer* sv = last_sorted_vals_ ? last_sorted_vals_ : &vals_a_;
        const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
        const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
        const bool has_mask = (mask_u8 != nullptr && mask_u8->valid());
        BackwardRenderUniforms bru{};
        bru.width = width; bru.height = height;
        bru.grid_x = grid_x; bru.grid_y = grid_y;
        bru.bg_r = bg[0]; bru.bg_g = bg[1]; bru.bg_b = bg[2];
        bru.num_gaussians = count_;
        bru.distort_weight = distort_weight;
        bru.has_mask = has_mask ? 1u : 0u;
        const BufferBinding mask_b = has_mask ? mask_u8->binding() : visible_mask_.binding();
        ctx_.encode_compute(encoder, "backward_render_depth_normal",
                            {tile_ranges_.binding(), sv->binding(), projected_.binding(),
                             rgb_opacity_.binding(), projected_normals_.binding(),
                             n_contrib_.binding(), final_T_.binding(), tile_max_contrib_.binding(),
                             dL_dpixels_buf.binding(), projected_grads_buf.binding(),
                             dL_ddepth_buf.binding(), rendered_depth_buf.binding(),
                             grad_depth_proj_buf.binding(), dL_dnormal_buf.binding(),
                             grad_normal_proj_buf.binding(), dist_meta_.binding(), mask_b},
                            {{&bru, sizeof(bru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    }
}

void MetalRasterizer::encode_backward_add_normal_grad(
    void* encoder,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    const MetalBuffer& grad_normal_proj_buf,
    MetalBuffer& grad_rotations,
    bool indirect,
    MetalBuffer* grad_cam_pose) {
    if (count_ == 0u || !normal_meta_.valid() || !grad_normal_proj_buf.valid()) return;
    void* dev = ctx_.mtl_device();
    const bool opt_pose = (grad_cam_pose != nullptr);
    if (opt_pose) {
        grad_cam_pose->resize(dev, 8u * sizeof(float));
    } else if (!dummy_pose_grad_.valid() || dummy_pose_grad_.size_bytes() < 8u * sizeof(float)) {
        dummy_pose_grad_.resize(dev, 8u * sizeof(float));
    }
    BackwardPreprocessUniforms bpu{};
    std::memcpy(bpu.viewmatrix, cam.viewmatrix, sizeof(bpu.viewmatrix));
    bpu.cam_pos[0] = cam.campos[0];
    bpu.cam_pos[1] = cam.campos[1];
    bpu.cam_pos[2] = cam.campos[2];
    bpu.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    bpu.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    bpu.scale_modifier = scale_modifier;
    bpu.num_gaussians = count_;
    bpu.flags = (is_2dgs_ ? 1u : 0u) | 2u | (opt_pose ? 4u : 0u);
    BufferBinding pg = opt_pose ? grad_cam_pose->binding() : dummy_pose_grad_.binding();
    if (indirect) {
        ctx_.encode_compute_indirect(encoder, "backward_add_normal_grad",
                                     {rotations_.binding(), visible_mask_.binding(),
                                      normal_meta_.binding(), grad_normal_proj_buf.binding(),
                                      grad_rotations.binding(), pg},
                                     {{&bpu, sizeof(bpu)}},
                                     indirect_state_.binding(offsetof(IndirectPipelineState, args_bwd_prep)),
                                     128, 1, 1, true);
    } else {
        ctx_.encode_compute(encoder, "backward_add_normal_grad",
                            {rotations_.binding(), visible_mask_.binding(),
                             normal_meta_.binding(), grad_normal_proj_buf.binding(),
                             grad_rotations.binding(), pg},
                            {{&bpu, sizeof(bpu)}},
                            count_, 1, 1, 128, 1, 1, true);
    }
}

RenderTimings MetalRasterizer::render_temporal_to_textures(
    const CameraParams& cam,
    const float cur_c2w[16],
    const float prev_w2c[16],
    const CameraParams& prev_cam,
    uint32_t width, uint32_t height,
    float near_z, float far_z,
    float jitter_x, float jitter_y,
    const std::array<float, 3>& bg,
    float scale_modifier,
    void* out_color_tex,
    void* out_depth_tex,
    void* out_motion_tex,
    uint64_t* out_signal_value) {
    flush_pending_texture();
    ++forward_generation_;
    RenderTimings timings{};
    const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
    const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
    const uint32_t num_tiles = grid_x * grid_y;

    TemporalRenderUniforms tu{};
    tu.width = width; tu.height = height;
    tu.grid_x = grid_x; tu.grid_y = grid_y;
    tu.bg_r = bg[0]; tu.bg_g = bg[1]; tu.bg_b = bg[2];
    tu.near_z = std::max(near_z, 1.0e-3f);
    tu.far_z = std::max(far_z, tu.near_z + 1.0f);
    tu.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    tu.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    tu.cx = camera_cx_px(cam, width);
    tu.cy = camera_cy_px(cam, height);
    tu.prev_focal_x = static_cast<float>(width) / (2.0f * prev_cam.tan_fovx);
    tu.prev_focal_y = static_cast<float>(height) / (2.0f * prev_cam.tan_fovy);
    tu.prev_cx = camera_cx_px(prev_cam, width);
    tu.prev_cy = camera_cy_px(prev_cam, height);
    tu.jitter_x = jitter_x; tu.jitter_y = jitter_y;
    std::memcpy(tu.cur_c2w, cur_c2w, sizeof(tu.cur_c2w));
    std::memcpy(tu.prev_w2c, prev_w2c, sizeof(tu.prev_w2c));

    if (count_ == 0u) {
        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        ctx_.encode_compute_texture(enc, "fill_temporal_background", {},
                                    {out_color_tex, out_depth_tex, out_motion_tex},
                                    {{&tu, sizeof(tu)}}, width, height, 1, 16, 8, 1, false);
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
        } else {
            timings.total_ms = MetalContext::commit_and_wait(cb);
        }
        return timings;
    }

    // 5K/6K fallback: 64-bit tile-depth sort when num_tiles > 65535.
    if (num_tiles > 65535u) {
        uint32_t gx = 0, gy = 0, nt = 0;
        void* cb1 = ctx_.begin_command_buffer();
        prepare_and_count(cb1, cam, width, height, scale_modifier, gx, gy, nt, jitter_x, jitter_y);
        encode_exclusive_scan(cb1, tiles_touched_, point_offsets_, count_, 0u, true);
        timings.preprocess_ms = MetalContext::commit_and_wait(cb1);
        const uint32_t total_pairs = total_pairs_buf_.data_as<uint32_t>()[0];
        timings.total_pairs = total_pairs;
        last_pairs_ = total_pairs;
        void* cb2 = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb2);
        if (total_pairs == 0u) {
            ctx_.encode_compute_texture(enc, "fill_temporal_background", {},
                                        {out_color_tex, out_depth_tex, out_motion_tex},
                                        {{&tu, sizeof(tu)}}, width, height, 1, 16, 8, 1, false);
        } else {
            ensure_pair_capacity(total_pairs);
            BinningUniforms bu{};
            bu.num_gaussians = count_; bu.num_tiles = nt; bu.num_pairs = total_pairs;
            bu.grid_x = gx; bu.grid_y = gy; bu.compact_box_mult = compact_box_mult_;
            bu.last_pixel_x = static_cast<float>(width - 1u);
            bu.last_pixel_y = static_cast<float>(height - 1u);
            MetalBuffer* sk = &keys_a_; MetalBuffer* sv = &vals_a_;
            encode_binning_and_sort_on_encoder(enc, bu, sk, sv, timings.sort_passes);
            ctx_.encode_compute_texture(enc, "render_forward_temporal_gbuffer",
                                        {tile_ranges_.binding(), sv->binding(), projected_.binding(), rgb_opacity_.binding()},
                                        {out_color_tex, out_depth_tex, out_motion_tex},
                                        {{&tu, sizeof(tu)}},
                                        gx * IGS_BLOCK_X, gy * IGS_BLOCK_Y, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        }
        MetalContext::end_compute_encoder(enc);
        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb2);
            pending_tex_cb_ = cb2;
        } else {
            timings.forward_ms = MetalContext::commit_and_wait(cb2);
            timings.total_ms = timings.preprocess_ms + timings.forward_ms;
        }
        return timings;
    }

    const int max_attempts = out_signal_value ? 1 : 2;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (!indirect_cap_forced_) {
            const uint32_t hint = std::max(last_indirect_total_ * 3u / 2u, std::max(count_ * 4u, 512u * 1024u));
            ensure_indirect_pair_capacity(hint);
        } else {
            indirect_state_.resize(ctx_.mtl_device(), sizeof(IndirectPipelineState));
        }
        tile_ranges_.reserve(ctx_.mtl_device(), static_cast<size_t>(num_tiles) * sizeof(TileRange));

        PreprocessUniforms pu = make_preprocess_uniforms(
            cam, width, height, count_, sh_degree_, compact_box_mult_, scale_modifier,
            sh_rest_is_float_, grid_x, grid_y, has_filter_3d_, filter_2d_var_, is_2dgs_);
        pu.is_2dgs = is_2dgs_ ? 1u : 0u;
        pu.jitter_x = jitter_x;
        pu.jitter_y = jitter_y;
        pu.min_opacity_cutoff = min_opacity_cutoff_;
        pu.max_scale_cutoff = max_scale_cutoff_;
        if (has_opacity_linear_) pu.is_2dgs |= 2u;

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        encode_preprocess_inference(enc, pu, true);
        encode_exclusive_scan_on_encoder(enc, tiles_touched_, point_offsets_, count_, 0u, true);
        encode_binning_and_sort_indirect_on_encoder(enc, width, height, false);
        ctx_.encode_compute_texture(enc, "render_forward_temporal_gbuffer",
                                    {tile_ranges_.binding(), vals_a_.binding(),
                                     projected_.binding(), rgb_opacity_.binding()},
                                    {out_color_tex, out_depth_tex, out_motion_tex},
                                    {{&tu, sizeof(tu)}},
                                    grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                                    IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
        MetalContext::end_compute_encoder(enc);
        timings.sort_passes = 4u;

        if (out_signal_value) {
            *out_signal_value = MetalContext::commit_async_signal(cb);
            pending_tex_cb_ = cb;
            timings.total_pairs = last_indirect_total_;
            return timings;
        }
        timings.total_ms = MetalContext::commit_and_wait(cb);
        timings.forward_ms = timings.total_ms;
        uint32_t total_pairs = 0u;
        const bool overflow = read_indirect_overflow(total_pairs);
        timings.total_pairs = total_pairs;
        record_indirect_pairs(total_pairs);
        if (!overflow) return timings;
        indirect_cap_forced_ = false;
        ensure_indirect_pair_capacity(std::max(total_pairs * 3u / 2u, indirect_pair_capacity_ * 2u));
    }
    return timings;
}

RenderTimings MetalRasterizer::forward_training(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    float scale_modifier,
    MetalBuffer& out_chw_buf,
    bool profile_stages) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    ++forward_generation_;
    RenderTimings timings{};
    forward_training_prepare(cam, width, height, scale_modifier, out_chw_buf, &timings, profile_stages);

    void* cb2 = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb2);
    encode_forward_training_render(enc, width, height, bg, out_chw_buf, &timings);
    MetalContext::end_compute_encoder(enc);
    timings.forward_ms = MetalContext::commit_and_wait(cb2);

    timings.total_ms = timings.preprocess_ms + timings.scan_ms + timings.duplicate_ms
                     + timings.sort_ms + timings.ranges_ms + timings.forward_ms;
    return timings;
}

void MetalRasterizer::encode_backward_render(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& dL_dpixels_buf,
    MetalBuffer& projected_grads_buf,
    bool force_encode) {
    const uint32_t total_grad_floats = count_ * IGS_PROJ_GRAD_FIELDS;
    projected_grads_buf.resize(ctx_.mtl_device(), static_cast<size_t>(total_grad_floats) * sizeof(float));
    if (count_ == 0u) return;

    ctx_.encode_fill_buffer(encoder, projected_grads_buf.binding(),
                            static_cast<size_t>(total_grad_floats) * sizeof(float), 0u, false);

    if ((force_encode || last_pairs_ > 0u) && last_sorted_vals_ != nullptr) {
        const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
        const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
        BackwardRenderUniforms bru{};
        bru.width = width;
        bru.height = height;
        bru.grid_x = grid_x;
        bru.grid_y = grid_y;
        bru.bg_r = bg[0];
        bru.bg_g = bg[1];
        bru.bg_b = bg[2];
        bru.num_gaussians = count_;

        ctx_.encode_compute(encoder, "backward_render",
                            {tile_ranges_.binding(),
                             last_sorted_vals_->binding(),
                             projected_.binding(),
                             rgb_opacity_.binding(),
                             n_contrib_.binding(),
                             final_T_.binding(),
                             tile_max_contrib_.binding(),
                             dL_dpixels_buf.binding(),
                             projected_grads_buf.binding()},
                            {{&bru, sizeof(bru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        if (last_fwd_used_slices_ && last_fwd_out_chw_ != nullptr) {
            ctx_.encode_compute_indirect(encoder, "backward_render_slices",
                                         {tile_slices_.binding(),
                                          slice_active_.binding(),
                                          slice_states_.binding(),
                                          last_sorted_vals_->binding(),
                                          projected_.binding(),
                                          rgb_opacity_.binding(),
                                          last_fwd_out_chw_->binding(),
                                          dL_dpixels_buf.binding(),
                                          projected_grads_buf.binding()},
                                         {{&bru, sizeof(bru)}},
                                         slice_meta_.binding(offsetof(SliceMeta, args_slices)),
                                         IGS_BLOCK_X, IGS_BLOCK_Y, 1, false);
        }
    }
}

void MetalRasterizer::encode_backward_render_depth(
    void* encoder,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& dL_dpixels_buf,
    const MetalBuffer& dL_ddepth_buf,
    const MetalBuffer& rendered_depth_buf,
    MetalBuffer& projected_grads_buf,
    MetalBuffer& grad_depth_proj_buf,
    bool force_encode) {
    const uint32_t total_grad_floats = count_ * IGS_PROJ_GRAD_FIELDS;
    projected_grads_buf.resize(ctx_.mtl_device(), static_cast<size_t>(total_grad_floats) * sizeof(float));
    grad_depth_proj_buf.resize(ctx_.mtl_device(), static_cast<size_t>(count_) * sizeof(float));
    if (count_ == 0u) return;

    ctx_.encode_fill_buffer(encoder, projected_grads_buf.binding(),
                            static_cast<size_t>(total_grad_floats) * sizeof(float), 0u, true);
    ctx_.encode_fill_buffer(encoder, grad_depth_proj_buf.binding(),
                            static_cast<size_t>(count_) * sizeof(float), 0u, false);

    if ((force_encode || last_pairs_ > 0u) && last_sorted_vals_ != nullptr) {
        const uint32_t grid_x = div_up(width, IGS_BLOCK_X);
        const uint32_t grid_y = div_up(height, IGS_BLOCK_Y);
        BackwardRenderUniforms bru{};
        bru.width = width;
        bru.height = height;
        bru.grid_x = grid_x;
        bru.grid_y = grid_y;
        bru.bg_r = bg[0];
        bru.bg_g = bg[1];
        bru.bg_b = bg[2];
        bru.num_gaussians = count_;

        ctx_.encode_compute(encoder, "backward_render_depth",
                            {tile_ranges_.binding(),
                             last_sorted_vals_->binding(),
                             projected_.binding(),
                             rgb_opacity_.binding(),
                             n_contrib_.binding(),
                             final_T_.binding(),
                             tile_max_contrib_.binding(),
                             dL_dpixels_buf.binding(),
                             projected_grads_buf.binding(),
                             dL_ddepth_buf.binding(),
                             rendered_depth_buf.binding(),
                             grad_depth_proj_buf.binding()},
                            {{&bru, sizeof(bru)}},
                            grid_x * IGS_BLOCK_X, grid_y * IGS_BLOCK_Y, 1,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    }
}

double MetalRasterizer::backward_render(
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& dL_dpixels_buf,
    MetalBuffer& projected_grads_buf,
    void* external_cmd_buf) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    if (count_ == 0u) return 0.0;
    void* cb = external_cmd_buf ? external_cmd_buf : ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_backward_render(enc, width, height, bg, dL_dpixels_buf, projected_grads_buf);
    MetalContext::end_compute_encoder(enc);
    if (!external_cmd_buf) {
        return MetalContext::commit_and_wait(cb);
    }
    return 0.0;
}

void MetalRasterizer::encode_backward_preprocess(
    void* encoder,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    const MetalBuffer& projected_grads_buf,
    MetalBuffer& grad_means3D,
    MetalBuffer& grad_scales_raw,
    MetalBuffer& grad_rotations,
    MetalBuffer& grad_opacities,
    MetalBuffer& grad_sh_dc,
    MetalBuffer& grad_sh_rest,
    const MetalBuffer* grad_depth_proj,
    MetalBuffer* grad_cam_pose) {
    if (count_ == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count_);
    grad_means3D.resize(dev, P * 3u * sizeof(float));
    grad_scales_raw.resize(dev, P * 3u * sizeof(float));
    grad_rotations.resize(dev, P * 4u * sizeof(float));
    grad_opacities.resize(dev, P * sizeof(float));
    grad_sh_dc.resize(dev, P * 3u * sizeof(float));
    grad_sh_rest.resize(dev, P * IGS_SH_REST_VALUES * sizeof(float));

    const bool has_dg = (grad_depth_proj != nullptr && grad_depth_proj->valid());
    const bool opt_pose = (grad_cam_pose != nullptr);
    if (opt_pose) {
        grad_cam_pose->resize(dev, 8u * sizeof(float));
    } else if (!dummy_pose_grad_.valid() || dummy_pose_grad_.size_bytes() < 8u * sizeof(float)) {
        dummy_pose_grad_.resize(dev, 8u * sizeof(float));
    }
    BackwardPreprocessUniforms bpu{};
    std::memcpy(bpu.viewmatrix, cam.viewmatrix, sizeof(bpu.viewmatrix));
    bpu.cam_pos[0] = cam.campos[0];
    bpu.cam_pos[1] = cam.campos[1];
    bpu.cam_pos[2] = cam.campos[2];
    bpu.limx = IGS_FRUSTUM_GUARD * cam.tan_fovx;
    bpu.limy = IGS_FRUSTUM_GUARD * cam.tan_fovy;
    bpu.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    bpu.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    bpu.scale_modifier = scale_modifier;
    bpu.num_gaussians = count_;
    bpu.sh_degree = sh_degree_;
    bpu.sh_rest_is_float = sh_rest_is_float_ ? 1u : 0u;
    bpu.filter_2d_var = filter_2d_var_;
    bpu.has_filter_3d = has_filter_3d_ ? 1u : 0u;
    bpu.has_depth_grad = has_dg ? 1u : 0u;
    bpu.flags = (is_2dgs_ ? 1u : 0u) | (opt_pose ? 4u : 0u);

    BufferBinding sh_q = sh_rest_q_.valid() ? sh_rest_q_.binding() : sh_dc_.binding();
    BufferBinding sh_f = sh_rest_f_.valid() ? sh_rest_f_.binding() : sh_dc_.binding();
    BufferBinding f3d = (has_filter_3d_ && filter_3d_var_.valid()) ? filter_3d_var_.binding() : opacities_.binding();
    BufferBinding dg = has_dg ? grad_depth_proj->binding() : opacities_.binding();
    BufferBinding pg = opt_pose ? grad_cam_pose->binding() : dummy_pose_grad_.binding();

    ctx_.encode_compute(encoder, "backward_preprocess",
                        {means3D_.binding(),
                         scales_raw_.binding(),
                         rotations_.binding(),
                         opacities_.binding(),
                         sh_q,
                         sh_f,
                         clamped_mask_.binding(),
                         visible_mask_.binding(),
                         projected_grads_buf.binding(),
                         grad_means3D.binding(),
                         grad_scales_raw.binding(),
                         grad_rotations.binding(),
                         grad_opacities.binding(),
                         grad_sh_dc.binding(),
                         grad_sh_rest.binding(),
                         f3d,
                         dg,
                         pg},
                        {{&bpu, sizeof(bpu)}},
                        count_, 1, 1, 128, 1, 1);
}

double MetalRasterizer::backward_preprocess(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float scale_modifier,
    const MetalBuffer& projected_grads_buf,
    MetalBuffer& grad_means3D,
    MetalBuffer& grad_scales_raw,
    MetalBuffer& grad_rotations,
    MetalBuffer& grad_opacities,
    MetalBuffer& grad_sh_dc,
    MetalBuffer& grad_sh_rest,
    void* external_cmd_buf,
    const MetalBuffer* grad_depth_proj,
    MetalBuffer* grad_cam_pose) {
    if (compact_fp16_) {
        throw std::runtime_error("MetalRasterizer: training requires FP32 layout; call disable_compact_fp16() first");
    }
    if (count_ == 0u) return 0.0;
    void* cb = external_cmd_buf ? external_cmd_buf : ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    if (grad_cam_pose) {
        grad_cam_pose->resize(ctx_.mtl_device(), 8u * sizeof(float));
        ctx_.encode_fill_buffer(enc, grad_cam_pose->binding(), 8u * sizeof(float), 0u, false);
    }
    encode_backward_preprocess(enc, cam, width, height, scale_modifier, projected_grads_buf,
                               grad_means3D, grad_scales_raw, grad_rotations, grad_opacities,
                               grad_sh_dc, grad_sh_rest, grad_depth_proj, grad_cam_pose);
    MetalContext::end_compute_encoder(enc);
    if (!external_cmd_buf) {
        return MetalContext::commit_and_wait(cb);
    }
    return 0.0;
}

void MetalRasterizer::quantize_sh_rest_gpu(MetalBuffer& out_q) {
    const uint32_t num_blocks = div_up(count_, static_cast<uint32_t>(IGS_SH_BLOCK_GAUSSIANS));
    const size_t total_bytes = static_cast<size_t>(num_blocks)
                             * static_cast<size_t>(IGS_SH_BLOCK_GAUSSIANS)
                             * static_cast<size_t>(IGS_SH_REST_ROWS);
    out_q.resize(ctx_.mtl_device(), total_bytes);
    if (count_ == 0u) return;

    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "pack_sh_rest_quantized",
                          {sh_rest_f_.binding(), out_q.binding()},
                          {{&count_, sizeof(count_)}},
                          num_blocks * static_cast<uint32_t>(IGS_SH_BLOCK_GAUSSIANS), 1, 1,
                          static_cast<uint32_t>(IGS_SH_BLOCK_GAUSSIANS), 1, 1);
    MetalContext::commit_and_wait(cb);
}

void MetalRasterizer::switch_to_quantized_sh_rest() {
    if (!sh_rest_is_float_ || count_ == 0u || !sh_rest_f_.valid()) return;
    quantize_sh_rest_gpu(sh_rest_q_);
    sh_rest_is_float_ = false;
}

void MetalRasterizer::switch_to_float_sh_rest() {
    if (sh_rest_f_.valid()) {
        sh_rest_is_float_ = true;
    }
}

size_t MetalRasterizer::gaussian_vram_bytes() const {
    if (count_ == 0u) return 0u;
    size_t total = means3D_.size_bytes();
    if (compact_fp16_) {
        total += compact_geom_.size_bytes();
    } else {
        total += scales_raw_.size_bytes()
               + rotations_.size_bytes()
               + opacities_.size_bytes()
               + opacity_linear_.size_bytes()
               + sh_dc_.size_bytes();
    }
    if (sh_degree_ > 0u) {
        total += sh_rest_is_float_ ? sh_rest_f_.size_bytes() : sh_rest_q_.size_bytes();
    }
    return total;
}

}  // namespace igs_metal
