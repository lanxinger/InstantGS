#include "metal/common/exporters.h"
#include "metal/training/metal_trainer.h"
#include "metal/shaders/shader_types.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace igs_metal {
namespace {

void zero_buffer(void* dev, MetalBuffer& buf, size_t bytes) {
    buf.resize(dev, bytes);
    if (bytes > 0) std::memset(buf.data(), 0, bytes);
}

}  // namespace

MetalTrainer::MetalTrainer(MetalContext& ctx, MetalRasterizer& rasterizer)
    : ctx_(ctx), rast_(rasterizer) {
    loss_accum_ = ctx_.make_buffer(2u * sizeof(float));
    depth_stats_buf_ = ctx_.make_buffer(sizeof(DepthPearsonStats));
    normal_valid_count_ = ctx_.make_buffer(sizeof(uint32_t));
    dummy_mask_buf_ = ctx_.make_buffer(4u);
    std::memset(dummy_mask_buf_.data(), 255, 4u);
    reset_optimizer();
}

MetalTrainer::~MetalTrainer() {
    try {
        flush_async_impl(false);
    } catch (...) {
    }
}

void MetalTrainer::flush_async() const {
    flush_async_impl(true);
}

uint32_t MetalTrainer::replay_indirect_b1_sync(const PendingIndirectStep& st, double& out_ms) {
    const float prev_cbm = rast_.compact_box_mult();
    rast_.set_compact_box_mult(st.compact_box_mult);
    struct CbmGuard {
        MetalRasterizer& r;
        float val;
        ~CbmGuard() { r.set_compact_box_mult(val); }
    } cbm_guard{rast_, prev_cbm};
    uint32_t last_pairs = 0u;
    out_ms = 0.0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        rast_.encode_training_prepare_and_bin_indirect(enc, st.cam, st.width, st.height, st.scale_modifier, pred_chw_);
        const bool use_dn = (st.use_normal || st.use_distort);
        if (use_dn) {
            rast_.encode_compute_projected_normals(enc, st.cam, st.width, st.height, st.scale_modifier);
            rast_.encode_forward_training_render_indirect(enc, st.width, st.height, st.bg, pred_chw_,
                                                          &pred_depth_, &pred_normal_);
        } else {
            rast_.encode_forward_training_render_indirect(enc, st.width, st.height, st.bg, pred_chw_,
                                                          st.use_depth ? &pred_depth_ : nullptr);
        }
        if (st.use_bilagrid) {
            encode_bilagrid_forward(enc, st.view_id, st.width, st.height, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *st.target, st.width, st.height, st.loss_cfg,
                        dL_dapp_, st.mask, st.valid_pixels);
            encode_bilagrid_backward(enc, st.view_id, st.width, st.height, st.adam_cfg.bilagrid_tv,
                                     pred_chw_, dL_dapp_, dL_dpixels_);
        } else if (st.use_app) {
            encode_appearance_forward(enc, st.view_id, st.width, st.height, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *st.target, st.width, st.height, st.loss_cfg,
                        dL_dapp_, st.mask, st.valid_pixels);
            encode_appearance_backward(enc, st.view_id, st.width, st.height, pred_chw_, dL_dapp_, dL_dpixels_);
        } else {
            encode_loss(enc, pred_chw_, *st.target, st.width, st.height, st.loss_cfg,
                        dL_dpixels_, st.mask, st.valid_pixels);
        }
        if (st.use_depth) {
            encode_depth_loss(enc, pred_depth_, *st.depth, rast_.final_T_buf(), st.width, st.height,
                              st.depth_cfg, dL_ddepth_, st.mask);
        }
        if (use_dn) {
            const uint32_t denom_px = (st.mask && st.valid_pixels > 0u) ? st.valid_pixels : (st.width * st.height);
            const float distort_w = st.use_distort ? (st.lambda_distort / float(std::max(1u, denom_px))) : 0.0f;
            if (st.use_normal) {
                encode_normal_consistency_loss(enc, pred_normal_, pred_depth_, rast_.final_T_buf(), st.cam,
                                               st.width, st.height, st.lambda_normal, st.use_depth,
                                               dL_dnormal_, dL_ddepth_, st.mask);
            } else {
                const size_t px = size_t(st.width) * size_t(st.height);
                dL_dnormal_.resize(ctx_.mtl_device(), px * 3u * sizeof(float));
                ctx_.encode_fill_buffer(enc, dL_dnormal_.binding(), px * 3u * sizeof(float), 0u, false);
                if (!st.use_depth) {
                    dL_ddepth_.resize(ctx_.mtl_device(), px * sizeof(float));
                    ctx_.encode_fill_buffer(enc, dL_ddepth_.binding(), px * sizeof(float), 0u, false);
                }
            }
            rast_.encode_backward_render_depth_normal(enc, st.width, st.height, st.bg, dL_dpixels_, dL_ddepth_,
                                                      pred_depth_, dL_dnormal_, projected_grads_,
                                                      grad_depth_proj_, grad_normal_proj_, true,
                                                      distort_w, st.mask);
            rast_.encode_backward_preprocess_indirect(enc, st.cam, st.width, st.height, st.scale_modifier,
                                                      projected_grads_, grad_means3D_, grad_scales_,
                                                      grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                      grad_sh_rest_, &grad_depth_proj_);
            if (st.use_normal) {
                rast_.encode_backward_add_normal_grad(enc, st.cam, st.width, st.height, st.scale_modifier,
                                                      grad_normal_proj_, grad_rotations_, true);
            }
        } else if (st.use_depth) {
            rast_.encode_backward_render_depth(enc, st.width, st.height, st.bg, dL_dpixels_, dL_ddepth_,
                                               pred_depth_, projected_grads_, grad_depth_proj_, true);
            rast_.encode_backward_preprocess_indirect(enc, st.cam, st.width, st.height, st.scale_modifier,
                                                      projected_grads_, grad_means3D_, grad_scales_,
                                                      grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                      grad_sh_rest_, &grad_depth_proj_);
        } else {
            rast_.encode_backward_render(enc, st.width, st.height, st.bg, dL_dpixels_, projected_grads_, true);
            rast_.encode_backward_preprocess_indirect(enc, st.cam, st.width, st.height, st.scale_modifier,
                                                      projected_grads_, grad_means3D_, grad_scales_,
                                                      grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                      grad_sh_rest_);
        }
        if (st.encode_step_stats) {
            active_indirect_state_ = &rast_.indirect_state_buf();
            st.encode_step_stats(enc, 0u, st.width, st.height);
            active_indirect_state_ = nullptr;
        }
        apply_adam_on_encoder(enc, st.adam_cfg, &rast_.indirect_state_buf(), true);
        if (st.use_bilagrid) encode_bilagrid_adam(enc, st.view_id, st.adam_cfg, &rast_.indirect_state_buf(), false);
        else if (st.use_app) encode_appearance_adam(enc, st.view_id, st.adam_cfg, &rast_.indirect_state_buf(), false);
        if (st.update_ema) encode_ema_update(enc, st.ema_decay, &rast_.indirect_state_buf(), true);
        MetalContext::end_compute_encoder(enc);

        out_ms = MetalContext::commit_and_wait(cb);
        uint32_t total_pairs = 0u;
        const bool overflow = rast_.read_indirect_overflow(total_pairs);
        rast_.record_indirect_pairs(total_pairs);
        last_pairs = total_pairs;
        if (!overflow) return last_pairs;
        if (step_ > 0u) --step_;
        if (st.use_app && st.view_id < app_steps_.size() && app_steps_[st.view_id] > 0u) {
            --app_steps_[st.view_id];
        }
        if (st.use_bilagrid && st.view_id < bilagrid_steps_.size() && bilagrid_steps_[st.view_id] > 0u) {
            --bilagrid_steps_[st.view_id];
        }
        rast_.ensure_indirect_pair_capacity(
            std::max(total_pairs * 3u / 2u, rast_.indirect_pair_capacity() * 2u));
    }
    return last_pairs;
}

void MetalTrainer::flush_async_impl(bool allow_replay) const {
    if (!pending_cb2_) return;
    void* cb = pending_cb2_;
    const bool was_indirect = pending_was_indirect_;
    const uint32_t app_view = pending_app_view_;
    const uint32_t bg_view = pending_bg_view_;
    PendingIndirectStep retry = std::move(pending_retry_);
    pending_retry_ = PendingIndirectStep{};
    pending_cb2_ = nullptr;
    pending_was_indirect_ = false;
    pending_app_view_ = 0xFFFFFFFFu;
    pending_bg_view_ = 0xFFFFFFFFu;
    last_completed_cb2_ms_ = MetalContext::wait_completed(cb);
    if (was_indirect) {
        uint32_t total_pairs = 0u;
        const bool overflow = rast_.read_indirect_overflow(total_pairs);
        rast_.record_indirect_pairs(total_pairs);
        if (overflow) {
            if (step_ > 0u) --step_;
            if (app_view < app_steps_.size() && app_steps_[app_view] > 0u) {
                --app_steps_[app_view];
            }
            if (bg_view < bilagrid_steps_.size() && bilagrid_steps_[bg_view] > 0u) {
                --bilagrid_steps_[bg_view];
            }
            rast_.ensure_indirect_pair_capacity(
                std::max(total_pairs * 3u / 2u, rast_.indirect_pair_capacity() * 2u));
            if (allow_replay && retry.valid && retry.target != nullptr) {
                double replay_ms = 0.0;
                const_cast<MetalTrainer*>(this)->replay_indirect_b1_sync(retry, replay_ms);
                last_completed_cb2_ms_ = replay_ms;
                const float* acc = loss_accum_.data_as<float>();
                last_completed_loss_ = acc[0];
                const float mse = acc[1];
                last_completed_psnr_ = mse > 0.0f
                    ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
            }
            pending_handles_.clear();
            return;
        }
    }
    pending_handles_.clear();
    const float* acc = loss_accum_.data_as<float>();
    last_completed_loss_ = acc[0];
    const float mse = acc[1];
    last_completed_psnr_ = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
}

void MetalTrainer::set_fp16_sh_moments(bool enabled) {
    if (fp16_sh_moments_ == enabled) return;
    flush_async();
    fp16_sh_moments_ = enabled;
    reset_optimizer();
}

void MetalTrainer::release_batch_accumulators() {
    if (!acc_xyz_.valid() && !acc_sc_.valid() && !acc_rot_.valid() &&
        !acc_op_.valid() && !acc_dc_.valid() && !acc_rest_.valid()) {
        return;
    }
    flush_async();
    acc_xyz_ = MetalBuffer{};
    acc_sc_ = MetalBuffer{};
    acc_rot_ = MetalBuffer{};
    acc_op_ = MetalBuffer{};
    acc_dc_ = MetalBuffer{};
    acc_rest_ = MetalBuffer{};
}

void MetalTrainer::init_bilagrid(uint32_t num_views) {
    flush_async();
    bilagrid_views_ = num_views;
    if (num_views == 0u) {
        bilagrid_grids_ = MetalBuffer{};
        bilagrid_m_ = MetalBuffer{};
        bilagrid_v_ = MetalBuffer{};
        bilagrid_grad_ = MetalBuffer{};
        bilagrid_steps_.clear();
        return;
    }
    void* dev = ctx_.mtl_device();
    const size_t total_elems = size_t(num_views) * size_t(IGS_BILAGRID_ELEMS);
    const size_t bytes = total_elems * sizeof(float);
    zero_buffer(dev, bilagrid_grids_, bytes);
    zero_buffer(dev, bilagrid_m_, bytes);
    zero_buffer(dev, bilagrid_v_, bytes);
    zero_buffer(dev, bilagrid_grad_, size_t(IGS_BILAGRID_ELEMS) * sizeof(float));
    float* p = bilagrid_grids_.data_as<float>();
    const size_t verts = size_t(num_views) * IGS_BILAGRID_W * IGS_BILAGRID_H * IGS_BILAGRID_L;
    for (size_t i = 0; i < verts; ++i) {
        p[i * 12u + 0u] = 1.0f;
        p[i * 12u + 5u] = 1.0f;
        p[i * 12u + 10u] = 1.0f;
    }
    bilagrid_steps_.assign(num_views, 0u);
}

void MetalTrainer::encode_bilagrid_forward(
    void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
    const MetalBuffer& pred_raw, MetalBuffer& pred_out) {
    pred_out.resize(ctx_.mtl_device(), size_t(width) * height * 3u * sizeof(float));
    BilaGridUniforms u{width, height, view_idx, IGS_BILAGRID_W, IGS_BILAGRID_H, IGS_BILAGRID_L, 0.0f, 0.0f};
    ctx_.encode_compute(encoder, "bilagrid_forward",
                        {bilagrid_grids_.binding(), pred_raw.binding(), pred_out.binding()},
                        {{&u, sizeof(u)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
}

void MetalTrainer::encode_bilagrid_backward(
    void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
    float tv_weight, const MetalBuffer& pred_raw, const MetalBuffer& dL_dout,
    MetalBuffer& dL_draw) {
    dL_draw.resize(ctx_.mtl_device(), size_t(width) * height * 3u * sizeof(float));
    BilaGridUniforms u{width, height, view_idx, IGS_BILAGRID_W, IGS_BILAGRID_H, IGS_BILAGRID_L, tv_weight, 0.0f};
    ctx_.encode_compute(encoder, "bilagrid_backward_pixels",
                        {bilagrid_grids_.binding(), pred_raw.binding(), dL_dout.binding(), dL_draw.binding()},
                        {{&u, sizeof(u)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    ctx_.encode_compute(encoder, "bilagrid_backward_grid",
                        {pred_raw.binding(), dL_dout.binding(), bilagrid_grad_.binding()},
                        {{&u, sizeof(u)}},
                        IGS_BILAGRID_W * 16u, IGS_BILAGRID_H * 16u, IGS_BILAGRID_L, 16, 16, 1, false);
    if (tv_weight > 0.0f) {
        ctx_.encode_compute(encoder, "bilagrid_tv_grad",
                            {bilagrid_grids_.binding(), bilagrid_grad_.binding()},
                            {{&u, sizeof(u)}},
                            IGS_BILAGRID_ELEMS, 1, 1, 256, 1, 1, true);
    }
}

void MetalTrainer::encode_bilagrid_adam(
    void* encoder, uint32_t view_idx, const AdamConfig& cfg,
    const MetalBuffer* indirect_state, bool barrier_before) {
    if (view_idx >= bilagrid_views_ || cfg.bilagrid_lr <= 0.0f) return;
    const uint32_t st = ++bilagrid_steps_[view_idx];
    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(st));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(st));
    AdamUniforms u{};
    u.count = IGS_BILAGRID_ELEMS;
    u.step = st;
    u.lr = cfg.bilagrid_lr;
    u.beta1 = cfg.beta1;
    u.beta2 = cfg.beta2;
    u.eps = cfg.eps;
    u.inv_bc1 = static_cast<float>(1.0 / std::max(bc1, 1.0e-12));
    u.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(std::max(bc2, 1.0e-12)));
    const size_t off = size_t(view_idx) * size_t(IGS_BILAGRID_ELEMS) * sizeof(float);
    if (indirect_state && indirect_state->valid()) {
        ctx_.encode_compute_indirect(encoder, "bilagrid_adam_step",
                                     {bilagrid_grids_.binding(off), bilagrid_m_.binding(off),
                                      bilagrid_v_.binding(off), bilagrid_grad_.binding()},
                                     {{&u, sizeof(u)}},
                                     indirect_state->binding(offsetof(IndirectPipelineState, args_bilagrid)),
                                     256, 1, 1, barrier_before);
    } else {
        ctx_.encode_compute(encoder, "bilagrid_adam_step",
                            {bilagrid_grids_.binding(off), bilagrid_m_.binding(off),
                             bilagrid_v_.binding(off), bilagrid_grad_.binding()},
                            {{&u, sizeof(u)}},
                            IGS_BILAGRID_ELEMS, 1, 1, 256, 1, 1, barrier_before);
    }
}

void MetalTrainer::apply_bilagrid_forward(
    const MetalBuffer& pred_raw_chw, uint32_t view_idx, uint32_t width, uint32_t height,
    MetalBuffer& pred_out) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_bilagrid_forward(enc, view_idx, width, height, pred_raw_chw, pred_out);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
}

void MetalTrainer::apply_bilagrid_backward(
    const MetalBuffer& pred_raw_chw, const MetalBuffer& dL_dout_chw, uint32_t view_idx,
    uint32_t width, uint32_t height, float tv_weight, MetalBuffer& dL_draw_out,
    MetalBuffer& grid_grad_out) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_bilagrid_backward(enc, view_idx, width, height, tv_weight, pred_raw_chw, dL_dout_chw, dL_draw_out);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
    grid_grad_out.upload(ctx_.mtl_device(), bilagrid_grad_.data(), size_t(IGS_BILAGRID_ELEMS) * sizeof(float));
}

void MetalTrainer::encode_normal_consistency_loss(
    void* encoder,
    const MetalBuffer& rendered_normal,
    const MetalBuffer& rendered_depth,
    const MetalBuffer& final_T,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float lambda_normal,
    bool accum_depth,
    MetalBuffer& dL_dnormal_out,
    MetalBuffer& dL_ddepth_out,
    const MetalBuffer* mask_u8) {
    const size_t pixels = size_t(width) * height;
    dL_dnormal_out.resize(ctx_.mtl_device(), pixels * 3u * sizeof(float));
    dL_ddepth_out.resize(ctx_.mtl_device(), pixels * sizeof(float));
    if (!accum_depth) {
        ctx_.encode_fill_buffer(encoder, dL_ddepth_out.binding(), pixels * sizeof(float), 0u, true);
    }
    if (width < 3u || height < 3u || lambda_normal <= 0.0f) {
        ctx_.encode_fill_buffer(encoder, dL_dnormal_out.binding(), pixels * 3u * sizeof(float), 0u, false);
        return;
    }
    ctx_.encode_fill_buffer(encoder, normal_valid_count_.binding(), sizeof(uint32_t), 0u, false);
    const bool has_mask = (mask_u8 != nullptr && mask_u8->valid());
    BufferBinding mask_b = has_mask ? mask_u8->binding() : dummy_mask_buf_.binding();
    NormalLossUniforms nu{};
    nu.width = width;
    nu.height = height;
    nu.focal_x = float(width) / (2.0f * cam.tan_fovx);
    nu.focal_y = float(height) / (2.0f * cam.tan_fovy);
    nu.cx = 0.5f * float(width) + cam.cx_offset_frac * float(width);
    nu.cy = 0.5f * float(height) + cam.cy_offset_frac * float(height);
    nu.lambda_normal = lambda_normal;
    nu.has_mask = has_mask ? 1u : 0u;
    nu.accum_depth = accum_depth ? 1u : 0u;
    ctx_.encode_compute(encoder, "normal_count_valid",
                        {rendered_depth.binding(), final_T.binding(), mask_b, normal_valid_count_.binding()},
                        {{&nu, sizeof(nu)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    ctx_.encode_compute(encoder, "loss_normal_consistency",
                        {rendered_normal.binding(), rendered_depth.binding(), final_T.binding(),
                         mask_b, normal_valid_count_.binding(), dL_dnormal_out.binding(),
                         dL_ddepth_out.binding(), loss_accum_.binding()},
                        {{&nu, sizeof(nu)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
}

float MetalTrainer::compute_normal_consistency_loss(
    const MetalBuffer& rendered_normal,
    const MetalBuffer& rendered_depth,
    const MetalBuffer& final_T,
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    float lambda_normal,
    MetalBuffer& dL_dnormal_out,
    MetalBuffer& dL_ddepth_out,
    const MetalBuffer* mask_u8) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    ctx_.encode_fill_buffer(enc, loss_accum_.binding(), 2u * sizeof(float), 0u, false);
    encode_normal_consistency_loss(enc, rendered_normal, rendered_depth, final_T, cam,
                                   width, height, lambda_normal, false,
                                   dL_dnormal_out, dL_ddepth_out, mask_u8);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
    return loss_accum_.data_as<float>()[0];
}

void MetalTrainer::init_appearance(uint32_t num_views) {
    appearance_views_ = num_views;
    if (num_views == 0u) {
        app_params_ = MetalBuffer{};
        app_m_ = MetalBuffer{};
        app_v_ = MetalBuffer{};
        app_grad_ = MetalBuffer{};
        app_steps_.clear();
        return;
    }
    void* dev = ctx_.mtl_device();
    const size_t bytes = size_t(num_views) * 12u * sizeof(float);
    zero_buffer(dev, app_params_, bytes);
    zero_buffer(dev, app_m_, bytes);
    zero_buffer(dev, app_v_, bytes);
    zero_buffer(dev, app_grad_, 12u * sizeof(float));
    float* p = app_params_.data_as<float>();
    for (uint32_t v = 0; v < num_views; ++v) {
        p[v * 12u + 0u] = 1.0f;
        p[v * 12u + 5u] = 1.0f;
        p[v * 12u + 10u] = 1.0f;
    }
    app_steps_.assign(num_views, 0u);
}

void MetalTrainer::set_appearance_params(uint32_t view_idx, const float params[12]) {
    flush_async();
    if (view_idx >= appearance_views_) throw std::out_of_range("appearance view_idx out of range");
    std::memcpy(app_params_.data_as<float>() + size_t(view_idx) * 12u, params, 12u * sizeof(float));
}

void MetalTrainer::get_appearance_params(uint32_t view_idx, float out_params[12]) const {
    flush_async();
    if (view_idx >= appearance_views_) throw std::out_of_range("appearance view_idx out of range");
    std::memcpy(out_params, app_params_.data_as<float>() + size_t(view_idx) * 12u, 12u * sizeof(float));
}

void MetalTrainer::encode_appearance_forward(
    void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
    const MetalBuffer& pred_raw, MetalBuffer& pred_app) {
    pred_app.resize(ctx_.mtl_device(), size_t(width) * height * 3u * sizeof(float));
    AppearanceUniforms u{};
    u.width = width;
    u.height = height;
    u.view_idx = view_idx;
    ctx_.encode_compute(encoder, "appearance_forward_affine",
                        {pred_raw.binding(), app_params_.binding(), pred_app.binding()},
                        {{&u, sizeof(u)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
}

void MetalTrainer::encode_appearance_backward(
    void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
    const MetalBuffer& pred_raw, const MetalBuffer& dL_dapp, MetalBuffer& dL_draw) {
    dL_draw.resize(ctx_.mtl_device(), size_t(width) * height * 3u * sizeof(float));
    ctx_.encode_fill_buffer(encoder, app_grad_.binding(), 12u * sizeof(float), 0u, false);
    AppearanceUniforms u{};
    u.width = width;
    u.height = height;
    u.view_idx = view_idx;
    ctx_.encode_compute(encoder, "appearance_backward_affine",
                        {pred_raw.binding(), dL_dapp.binding(), app_params_.binding(),
                         dL_draw.binding(), app_grad_.binding()},
                        {{&u, sizeof(u)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
}

void MetalTrainer::encode_appearance_adam(void* encoder, uint32_t view_idx, const AdamConfig& cfg,
                                          const MetalBuffer* indirect_state, bool barrier_before) {
    if (view_idx >= appearance_views_ || cfg.appearance_lr == 0.0f) return;
    const uint32_t st = ++app_steps_[view_idx];
    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(st));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(st));
    AppearanceAdamUniforms u{};
    u.view_idx = view_idx;
    u.step = st;
    u.lr = cfg.appearance_lr;
    u.beta1 = cfg.beta1;
    u.beta2 = cfg.beta2;
    u.eps = cfg.eps;
    u.inv_bc1 = static_cast<float>(1.0 / bc1);
    u.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));
    u.lambda_prior = cfg.appearance_reg;
    if (indirect_state && indirect_state->valid()) {
        ctx_.encode_compute_indirect(encoder, "adam_step_appearance",
                                     {app_params_.binding(), app_grad_.binding(), app_m_.binding(), app_v_.binding()},
                                     {{&u, sizeof(u)}},
                                     indirect_state->binding(offsetof(IndirectPipelineState, args_adam_app)),
                                     12, 1, 1, barrier_before);
    } else {
        ctx_.encode_compute(encoder, "adam_step_appearance",
                            {app_params_.binding(), app_grad_.binding(), app_m_.binding(), app_v_.binding()},
                            {{&u, sizeof(u)}},
                            12, 1, 1, 12, 1, 1, barrier_before);
    }
}

void MetalTrainer::apply_appearance_forward(
    const MetalBuffer& pred_raw_chw, uint32_t view_idx, uint32_t width, uint32_t height,
    MetalBuffer& pred_app_out) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_appearance_forward(enc, view_idx, width, height, pred_raw_chw, pred_app_out);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
}

void MetalTrainer::apply_appearance_backward(
    const MetalBuffer& pred_raw_chw, const MetalBuffer& dL_dapp_chw,
    uint32_t view_idx, uint32_t width, uint32_t height,
    MetalBuffer& dL_draw_out, float out_grad_params[12]) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_appearance_backward(enc, view_idx, width, height, pred_raw_chw, dL_dapp_chw, dL_draw_out);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
    std::memcpy(out_grad_params, app_grad_.data_as<float>(), 12u * sizeof(float));
}

void MetalTrainer::reset_optimizer() {
    flush_async();
    reset_ema();
    step_ = 0;
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t p3 = static_cast<size_t>(P) * 3u * sizeof(float);
    const size_t p4 = static_cast<size_t>(P) * 4u * sizeof(float);
    const size_t p1 = static_cast<size_t>(P) * sizeof(float);
    const size_t p45 = static_cast<size_t>(P) * IGS_SH_REST_VALUES * sizeof(float);
    const size_t p45_m = static_cast<size_t>(P) * IGS_SH_REST_VALUES * (fp16_sh_moments_ ? sizeof(uint16_t) : sizeof(float));

    zero_buffer(dev, m_means3D_, p3);   zero_buffer(dev, v_means3D_, p3);
    zero_buffer(dev, m_scales_, p3);    zero_buffer(dev, v_scales_, p3);
    zero_buffer(dev, m_rotations_, p4); zero_buffer(dev, v_rotations_, p4);
    zero_buffer(dev, m_opacities_, p1); zero_buffer(dev, v_opacities_, p1);
    zero_buffer(dev, m_sh_dc_, p3);     zero_buffer(dev, v_sh_dc_, p3);
    zero_buffer(dev, m_sh_rest_, p45_m); zero_buffer(dev, v_sh_rest_, p45_m);

    projected_grads_.resize(dev, static_cast<size_t>(P) * IGS_PROJ_GRAD_FIELDS * sizeof(float));
    grad_means3D_.resize(dev, p3);
    grad_scales_.resize(dev, p3);
    grad_rotations_.resize(dev, p4);
    grad_opacities_.resize(dev, p1);
    grad_sh_dc_.resize(dev, p3);
    grad_sh_rest_.resize(dev, p45);
}

void MetalTrainer::encode_loss(
    void* encoder,
    const MetalBuffer& pred_chw,
    const MetalBuffer& target_chw,
    uint32_t width, uint32_t height,
    const LossConfig& cfg,
    MetalBuffer& dL_dpixels_out,
    const MetalBuffer* mask_u8,
    uint32_t valid_pixels) {
    void* dev = ctx_.mtl_device();
    const uint32_t C = 3u;
    const size_t total_elems = static_cast<size_t>(width) * static_cast<size_t>(height) * C;
    const size_t bytes = total_elems * sizeof(float);
    dL_dpixels_out.resize(dev, bytes);

    ctx_.encode_fill_buffer(encoder, loss_accum_.binding(), 2u * sizeof(float), 0u, true);

    const bool use_mask = (mask_u8 != nullptr && mask_u8->valid());
    if (use_mask && valid_pixels == 0u) {
        ctx_.encode_fill_buffer(encoder, dL_dpixels_out.binding(), bytes, 0u, false);
        return;
    }

    const double denom = use_mask ? (3.0 * double(valid_pixels)) : double(total_elems);
    LossUniforms u{};
    u.width = width;
    u.height = height;
    u.channels = C;
    u.lambda_l1 = cfg.lambda_l1;
    u.lambda_dssim = cfg.lambda_dssim;
    u.lambda_l2 = cfg.lambda_l2;
    u.C1 = cfg.C1;
    u.C2 = cfg.C2;
    u.inv_count = static_cast<float>(1.0 / denom);

    const bool is_u8 = (target_chw.size_bytes() == total_elems);
    if (cfg.ssim_11x11 && cfg.lambda_dssim > 0.0f) {
        ssim_dm_.resize(dev, total_elems * 4u * sizeof(uint16_t));  // interleaved half4
        u.pad = use_mask ? 1u : 0u;
        const BufferBinding mask_b = use_mask ? mask_u8->binding() : dummy_mask_buf_.binding();
        if (use_mask) {
            ctx_.encode_compute(encoder, is_u8 ? "loss_ssim11_forward_masked_u8" : "loss_ssim11_forward_masked_fp32",
                                {pred_chw.binding(),
                                 target_chw.binding(),
                                 ssim_dm_.binding(),
                                 loss_accum_.binding(),
                                 mask_b},
                                {{&u, sizeof(u)}},
                                width, height, C,
                                IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        } else {
            ctx_.encode_compute(encoder, is_u8 ? "loss_ssim11_forward_u8" : "loss_ssim11_forward_fp32",
                                {pred_chw.binding(),
                                 target_chw.binding(),
                                 ssim_dm_.binding(),
                                 loss_accum_.binding()},
                                {{&u, sizeof(u)}},
                                width, height, C,
                                IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        }
        ctx_.encode_compute(encoder, is_u8 ? "loss_ssim11_backward_u8" : "loss_ssim11_backward_fp32",
                            {pred_chw.binding(),
                             target_chw.binding(),
                             ssim_dm_.binding(),
                             dL_dpixels_out.binding(),
                             mask_b},
                            {{&u, sizeof(u)}},
                            width, height, C,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1, true);
    } else if (use_mask) {
        ctx_.encode_compute(encoder, is_u8 ? "loss_fused_l1_ssim_u8_masked" : "loss_fused_l1_ssim_masked",
                            {pred_chw.binding(),
                             target_chw.binding(),
                             dL_dpixels_out.binding(),
                             loss_accum_.binding(),
                             mask_u8->binding()},
                            {{&u, sizeof(u)}},
                            width, height, C,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    } else {
        ctx_.encode_compute(encoder, is_u8 ? "loss_fused_l1_ssim_u8" : "loss_fused_l1_ssim",
                            {pred_chw.binding(),
                             target_chw.binding(),
                             dL_dpixels_out.binding(),
                             loss_accum_.binding()},
                            {{&u, sizeof(u)}},
                            width, height, C,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    }
}

float MetalTrainer::compute_loss(
    const MetalBuffer& pred_chw,
    const MetalBuffer& target_chw,
    uint32_t width, uint32_t height,
    const LossConfig& cfg,
    MetalBuffer& dL_dpixels_out,
    double* out_ms,
    const MetalBuffer* mask_u8,
    uint32_t valid_pixels) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_loss(enc, pred_chw, target_chw, width, height, cfg, dL_dpixels_out, mask_u8, valid_pixels);
    MetalContext::end_compute_encoder(enc);
    const double ms = MetalContext::commit_and_wait(cb);
    if (out_ms) *out_ms = ms;
    return loss_accum_.data_as<float>()[0];
}

void MetalTrainer::encode_depth_loss(
    void* encoder,
    const MetalBuffer& pred_depth,
    const MetalBuffer& gt_depth,
    const MetalBuffer& final_T,
    uint32_t width, uint32_t height,
    const DepthLossConfig& cfg,
    MetalBuffer& dL_ddepth_out,
    const MetalBuffer* mask_u8) {
    const size_t pixels = static_cast<size_t>(width) * height;
    dL_ddepth_out.resize(ctx_.mtl_device(), pixels * sizeof(float));
    if (width == 0u || height == 0u || cfg.lambda_depth <= 0.0f) {
        ctx_.encode_fill_buffer(encoder, dL_ddepth_out.binding(), pixels * sizeof(float), 0u, true);
        return;
    }

    ctx_.encode_fill_buffer(encoder, depth_stats_buf_.binding(), 8u * sizeof(float), 0u, false);

    const bool has_mask = (mask_u8 != nullptr && mask_u8->valid());
    const BufferBinding mask_b = has_mask ? mask_u8->binding() : dummy_mask_buf_.binding();

    DepthLossUniforms du{};
    du.width = width;
    du.height = height;
    du.has_mask = has_mask ? 1u : 0u;
    du.mode = static_cast<uint32_t>(cfg.mode);
    du.lambda_depth = cfg.lambda_depth;
    du.min_depth = std::max(cfg.min_depth, 1.0e-4f);

    ctx_.encode_compute(encoder, "depth_count_valid",
                        {pred_depth.binding(), gt_depth.binding(), final_T.binding(),
                         mask_b, depth_stats_buf_.binding()},
                        {{&du, sizeof(du)}},
                        width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);

    if (cfg.mode == DepthMode::Inv || cfg.mode == DepthMode::Metric) {
        ctx_.encode_compute(encoder, "loss_depth_l1_pointwise",
                            {pred_depth.binding(), gt_depth.binding(), final_T.binding(),
                             mask_b, depth_stats_buf_.binding(), dL_ddepth_out.binding(),
                             loss_accum_.binding()},
                            {{&du, sizeof(du)}},
                            width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    } else {
        ctx_.encode_compute(encoder, "depth_pearson_cov",
                            {pred_depth.binding(), gt_depth.binding(), final_T.binding(),
                             mask_b, depth_stats_buf_.binding()},
                            {{&du, sizeof(du)}},
                            width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
        ctx_.encode_compute(encoder, "depth_pearson_grad",
                            {pred_depth.binding(), gt_depth.binding(), final_T.binding(),
                             mask_b, depth_stats_buf_.binding(), dL_ddepth_out.binding(),
                             loss_accum_.binding()},
                            {{&du, sizeof(du)}},
                            width, height, 1, IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    }
}

float MetalTrainer::compute_depth_loss(
    const MetalBuffer& pred_depth,
    const MetalBuffer& gt_depth,
    const MetalBuffer& final_T,
    uint32_t width, uint32_t height,
    const DepthLossConfig& cfg,
    MetalBuffer& dL_ddepth_out,
    const MetalBuffer* mask_u8) {
    flush_async();
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    const uint32_t two = 2u;
    ctx_.encode_compute(enc, "clear_float_buffer",
                        {loss_accum_.binding()}, {{&two, sizeof(two)}},
                        2, 1, 1, 2, 1, 1);
    encode_depth_loss(enc, pred_depth, gt_depth, final_T, width, height, cfg, dL_ddepth_out, mask_u8);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
    return loss_accum_.data_as<float>()[0];
}

void MetalTrainer::eval_psnr_ssim(
    const MetalBuffer& pred_chw,
    const MetalBuffer& target_chw,
    uint32_t width, uint32_t height,
    float& out_psnr,
    float& out_ssim,
    const MetalBuffer* mask_u8,
    uint32_t valid_pixels) {
    flush_async();
    if (width == 0u || height == 0u) {
        out_psnr = 0.0f;
        out_ssim = 0.0f;
        return;
    }
    const bool use_mask = (mask_u8 != nullptr && mask_u8->valid());
    if (use_mask && valid_pixels == 0u) {
        out_psnr = 0.0f;
        out_ssim = 0.0f;
        return;
    }
    const uint32_t C = 3u;
    const size_t total_elems = static_cast<size_t>(width) * static_cast<size_t>(height) * C;
    const uint32_t two = 2u;

    const double denom = use_mask ? (3.0 * double(valid_pixels)) : double(total_elems);
    LossUniforms u{};
    u.width = width;
    u.height = height;
    u.channels = C;
    u.C1 = 0.01f * 0.01f;
    u.C2 = 0.03f * 0.03f;
    u.inv_count = static_cast<float>(1.0 / denom);

    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    ctx_.encode_compute(enc, "clear_float_buffer",
                        {loss_accum_.binding()},
                        {{&two, sizeof(two)}},
                        2, 1, 1, 2, 1, 1);
    const bool is_u8 = (target_chw.size_bytes() == total_elems);
    if (use_mask) {
        ctx_.encode_compute(enc, is_u8 ? "eval_ssim_11x11_u8_masked" : "eval_ssim_11x11_masked",
                            {pred_chw.binding(), target_chw.binding(), loss_accum_.binding(), mask_u8->binding()},
                            {{&u, sizeof(u)}},
                            width, height, C,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    } else {
        ctx_.encode_compute(enc, is_u8 ? "eval_ssim_11x11_u8" : "eval_ssim_11x11",
                            {pred_chw.binding(), target_chw.binding(), loss_accum_.binding()},
                            {{&u, sizeof(u)}},
                            width, height, C,
                            IGS_BLOCK_X, IGS_BLOCK_Y, 1);
    }
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);

    out_ssim = loss_accum_.data_as<float>()[0];
    const float mse = loss_accum_.data_as<float>()[1];
    out_psnr = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
}

void MetalTrainer::apply_adam_on_encoder(void* encoder, const AdamConfig& cfg,
                                         const MetalBuffer* indirect_state, bool barrier_before) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ++step_;

    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(step_));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(step_));
    const float inv_bc1 = static_cast<float>(1.0 / bc1);
    const float inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));

    FusedAdamGeomUniforms gu{};
    gu.count = P;
    gu.step = step_;
    gu.beta1 = cfg.beta1;
    gu.beta2 = cfg.beta2;
    gu.eps = cfg.eps;
    gu.inv_bc1 = inv_bc1;
    gu.inv_bc2_sqrt = inv_bc2_sqrt;
    gu.scale_reg = cfg.scale_reg;
    gu.lr_xyz = cfg.lr_xyz;
    gu.lr_scales = cfg.lr_scales;
    gu.lr_rotations = cfg.lr_rotations;
    gu.lr_opacities = cfg.lr_opacities;
    gu.lr_sh_dc = cfg.lr_sh_dc;
    gu.opacity_reg = cfg.opacity_reg;

    const std::vector<BufferBinding> geom_bufs = {
        rast_.means3D_buf().binding(), grad_means3D_.binding(), m_means3D_.binding(), v_means3D_.binding(),
        rast_.scales_raw_buf().binding(), grad_scales_.binding(), m_scales_.binding(), v_scales_.binding(),
        rast_.rotations_buf().binding(), grad_rotations_.binding(), m_rotations_.binding(), v_rotations_.binding(),
        rast_.opacities_buf().binding(), grad_opacities_.binding(), m_opacities_.binding(), v_opacities_.binding(),
        rast_.sh_dc_buf().binding(), grad_sh_dc_.binding(), m_sh_dc_.binding(), v_sh_dc_.binding()
    };
    const bool use_ind = (indirect_state != nullptr && indirect_state->valid());
    if (use_ind) {
        ctx_.encode_compute_indirect(encoder, "adam_step_geometry_dc", geom_bufs, {{&gu, sizeof(gu)}},
                                     indirect_state->binding(offsetof(IndirectPipelineState, args_adam_g)),
                                     128, 1, 1, barrier_before);
    } else {
        ctx_.encode_compute(encoder, "adam_step_geometry_dc", geom_bufs, {{&gu, sizeof(gu)}},
                            P, 1, 1, 256, 1, 1, barrier_before);
    }

    if (rast_.sh_rest_is_float() && rast_.sh_degree() > 0u && cfg.lr_sh_rest != 0.0f) {
        const uint32_t sh_count = P * IGS_SH_REST_VALUES;
        AdamUniforms u{};
        u.count = sh_count;
        u.step = step_;
        u.lr = cfg.lr_sh_rest;
        u.beta1 = cfg.beta1;
        u.beta2 = cfg.beta2;
        u.eps = cfg.eps;
        u.inv_bc1 = inv_bc1;
        u.inv_bc2_sqrt = inv_bc2_sqrt;
        u.scale_reg = 0.0f;
        const char* kernel = fp16_sh_moments_ ? "adam_step_sh_rest_fp16" : "adam_step_fp32";
        const std::vector<BufferBinding> sh_bufs = {
            rast_.sh_rest_f_buf().binding(), grad_sh_rest_.binding(),
            m_sh_rest_.binding(), v_sh_rest_.binding()
        };
        if (use_ind) {
            ctx_.encode_compute_indirect(encoder, kernel, sh_bufs, {{&u, sizeof(u)}},
                                         indirect_state->binding(offsetof(IndirectPipelineState, args_adam_rest)),
                                         256, 1, 1, false);
        } else {
            ctx_.encode_compute(encoder, kernel, sh_bufs, {{&u, sizeof(u)}},
                                sh_count, 1, 1, 256, 1, 1, false);
        }
    }
}

double MetalTrainer::apply_adam_all(const AdamConfig& cfg, void* external_cmd_buf) {
    if (rast_.gaussian_count() == 0u) return 0.0;
    void* cb = external_cmd_buf ? external_cmd_buf : ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    apply_adam_on_encoder(enc, cfg);
    MetalContext::end_compute_encoder(enc);
    if (!external_cmd_buf) return MetalContext::commit_and_wait(cb);
    return 0.0;
}

TrainStepResult MetalTrainer::train_step(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& target_chw,
    const LossConfig& loss_cfg,
    const AdamConfig& adam_cfg,
    float scale_modifier,
    bool profile_stages,
    const MetalBuffer* mask_u8,
    uint32_t valid_pixels) {
    flush_async();
    TrainStepResult res{};
    if (profile_stages) {
        const auto fwd_t = rast_.forward_training(cam, width, height, bg, scale_modifier, pred_chw_, true);
        res.forward_ms = fwd_t.total_ms;
        res.pairs = fwd_t.total_pairs;

        res.loss = compute_loss(pred_chw_, target_chw, width, height, loss_cfg, dL_dpixels_, &res.loss_ms, mask_u8, valid_pixels);
        const float mse = loss_accum_.data_as<float>()[1];
        res.psnr = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;

        res.backward_render_ms = rast_.backward_render(width, height, bg, dL_dpixels_, projected_grads_, nullptr);
        res.backward_preprocess_ms = rast_.backward_preprocess(
            cam, width, height, scale_modifier, projected_grads_,
            grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_, grad_sh_dc_, grad_sh_rest_, nullptr);
        res.adam_ms = apply_adam_all(adam_cfg, nullptr);
        res.total_ms = res.forward_ms + res.loss_ms + res.backward_render_ms
                     + res.backward_preprocess_ms + res.adam_ms;
        return res;
    }

    RenderTimings fwd_t{};
    rast_.forward_training_prepare(cam, width, height, scale_modifier, pred_chw_, &fwd_t, false);
    res.forward_ms = fwd_t.preprocess_ms;
    res.pairs = fwd_t.total_pairs;

    void* cb2 = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb2);
    rast_.encode_forward_training_render(enc, width, height, bg, pred_chw_, &fwd_t);
    encode_loss(enc, pred_chw_, target_chw, width, height, loss_cfg, dL_dpixels_, mask_u8, valid_pixels);
    rast_.encode_backward_render(enc, width, height, bg, dL_dpixels_, projected_grads_);
    rast_.encode_backward_preprocess(enc, cam, width, height, scale_modifier, projected_grads_,
                                     grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                     grad_sh_dc_, grad_sh_rest_);
    apply_adam_on_encoder(enc, adam_cfg);
    MetalContext::end_compute_encoder(enc);
    const double cb2_ms = MetalContext::commit_and_wait(cb2);

    res.loss = loss_accum_.data_as<float>()[0];
    const float mse = loss_accum_.data_as<float>()[1];
    res.psnr = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
    res.backward_render_ms = cb2_ms;
    res.total_ms = fwd_t.preprocess_ms + cb2_ms;
    return res;
}

void MetalTrainer::reset_ema() {
    ema_initialized_ = false;
    ema_count_ = 0;
    ema_scales_opacity_ = MetalBuffer{};
}

void MetalTrainer::encode_ema_update(void* encoder, float decay,
                                     const MetalBuffer* indirect_state,
                                     bool barrier_before) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    const bool need_init = (!ema_initialized_ || ema_count_ != P || !ema_scales_opacity_.valid() ||
                            ema_scales_opacity_.size_bytes() < size_t(P) * 4u * sizeof(float));
    if (need_init) {
        ema_scales_opacity_.resize(ctx_.mtl_device(), size_t(P) * 4u * sizeof(float));
    }
    EmaUniforms u{};
    u.count = P;
    u.init_mode = need_init ? 1u : 0u;
    u.decay = std::clamp(decay, 0.0f, 1.0f);
    const std::vector<BufferBinding> bufs = {
        rast_.scales_raw_buf().binding(),
        rast_.opacities_buf().binding(),
        ema_scales_opacity_.binding(),
    };
    if (indirect_state != nullptr && indirect_state->valid()) {
        // Match adam_step_geometry_dc's args_adam_g (tg=128) so indirect overflow skips EMA too.
        ctx_.encode_compute_indirect(encoder, "ema_update_scales_opacity", bufs, {{&u, sizeof(u)}},
                                     indirect_state->binding(offsetof(IndirectPipelineState, args_adam_g)),
                                     128, 1, 1, barrier_before);
    } else {
        ctx_.encode_compute(encoder, "ema_update_scales_opacity", bufs, {{&u, sizeof(u)}},
                            P, 1, 1, 256, 1, 1, barrier_before);
    }
    ema_initialized_ = true;
    ema_count_ = P;
}

void MetalTrainer::update_ema_scales_opacity(float decay) {
    flush_async();
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    encode_ema_update(enc, decay, nullptr, false);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
}

void MetalTrainer::apply_ema_scales_opacity() {
    flush_async();
    const uint32_t P = rast_.gaussian_count();
    if (!ema_initialized_ || ema_count_ != P || P == 0u || !ema_scales_opacity_.valid()) return;
    void* cb = ctx_.begin_command_buffer();
    void* enc = ctx_.begin_compute_encoder(cb);
    ctx_.encode_compute(enc, "ema_apply_scales_opacity",
                        {rast_.scales_raw_buf().binding(),
                         rast_.opacities_buf().binding(),
                         ema_scales_opacity_.binding()},
                        {{&P, sizeof(P)}}, P, 1, 1, 256, 1, 1, false);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);
}

void MetalTrainer::resize_grad_buffers(uint32_t count) {
    flush_async();
    if (count != ema_count_) reset_ema();
    if (count == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t P = static_cast<size_t>(count);
    projected_grads_.resize(dev, P * IGS_PROJ_GRAD_FIELDS * sizeof(float));
    grad_means3D_.resize(dev, P * 3u * sizeof(float));
    grad_scales_.resize(dev, P * 3u * sizeof(float));
    grad_rotations_.resize(dev, P * 4u * sizeof(float));
    grad_opacities_.resize(dev, P * sizeof(float));
    grad_sh_dc_.resize(dev, P * 3u * sizeof(float));
    grad_sh_rest_.resize(dev, P * IGS_SH_REST_VALUES * sizeof(float));
}

TrainStepResult MetalTrainer::train_batch_step_ex(
    const std::vector<CameraParams>& cams,
    const std::vector<const MetalBuffer*>& targets,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    const std::array<float, 3>& bg,
    const LossConfig& loss_cfg,
    const AdamConfig& adam_cfg,
    const BatchOptions& opts) {
    TrainStepResult res{};
    const uint32_t B = static_cast<uint32_t>(cams.size());
    const uint32_t P = rast_.gaussian_count();
    if (B == 0u || P == 0u) return res;

    const bool use_bg = bilagrid_enabled() && opts.view_ids != nullptr && opts.view_ids->size() == B;
    const bool use_app = !use_bg && appearance_enabled() && opts.view_ids != nullptr && opts.view_ids->size() == B;
    const bool use_pose = opts.compute_pose_grads && (opts.out_pose_grads != nullptr || opts.out_pp_grads != nullptr);
    if (use_pose) {
        grad_cam_pose_.resize(ctx_.mtl_device(), 8u * sizeof(float));
        if (opts.out_pose_grads) opts.out_pose_grads->assign(B, std::array<float, 6>{0, 0, 0, 0, 0, 0});
        if (opts.out_pp_grads) opts.out_pp_grads->assign(B, std::array<float, 2>{0, 0});
    }

    if (B == 1u) {
        release_batch_accumulators();
        const uint32_t vw = widths[0], vh = heights[0];
        const MetalBuffer* mask_ptr = (opts.masks && opts.masks->size() == 1u) ? (*opts.masks)[0] : nullptr;
        const MetalBuffer* depth_ptr = (opts.depths && opts.depths->size() == 1u) ? (*opts.depths)[0] : nullptr;
        const bool use_depth = (depth_ptr != nullptr && depth_ptr->valid() && opts.depth_cfg.lambda_depth > 0.0f);
        const bool use_normal = (opts.lambda_normal > 0.0f);
        const bool use_distort = (opts.lambda_distort > 0.0f);
        const bool use_dn = (use_normal || use_distort);
        const uint32_t vp = (opts.valid_pixels && opts.valid_pixels->size() == 1u) ? (*opts.valid_pixels)[0] : 0u;
        const uint32_t denom_px = (mask_ptr && vp > 0u) ? vp : (vw * vh);
        const float distort_w = use_distort ? (opts.lambda_distort / float(std::max(1u, denom_px))) : 0.0f;
        const uint32_t view_id = (use_bg || use_app) ? (*opts.view_ids)[0] : 0u;
        const bool can_fuse_all = opts.fuse_single_view && !opts.post_view_stats;
        const bool ema_needs_sync_init = opts.update_ema && (!ema_initialized_ || ema_count_ != P);
        const bool use_async = opts.async_pipeline && can_fuse_all && !use_pose && !ema_needs_sync_init;

        const uint32_t grid_x = (vw + IGS_BLOCK_X - 1u) / IGS_BLOCK_X;
        const uint32_t grid_y = (vh + IGS_BLOCK_Y - 1u) / IGS_BLOCK_Y;
        const bool use_single_cb_indirect = can_fuse_all && (grid_x * grid_y <= 65535u);

        if (use_single_cb_indirect) {
            const int max_attempts = use_async ? 1 : 2;
            for (int attempt = 0; attempt < max_attempts; ++attempt) {
                flush_async();
                void* cb = ctx_.begin_command_buffer();
                void* enc = ctx_.begin_compute_encoder(cb);
                rast_.encode_training_prepare_and_bin_indirect(enc, cams[0], vw, vh, opts.scale_modifier, pred_chw_);
                if (use_dn) {
                    rast_.encode_compute_projected_normals(enc, cams[0], vw, vh, opts.scale_modifier);
                    rast_.encode_forward_training_render_indirect(enc, vw, vh, bg, pred_chw_, &pred_depth_, &pred_normal_);
                } else {
                    rast_.encode_forward_training_render_indirect(enc, vw, vh, bg, pred_chw_, use_depth ? &pred_depth_ : nullptr);
                }
                if (use_bg) {
                    encode_bilagrid_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
                    encode_loss(enc, pred_app_chw_, *targets[0], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
                    encode_bilagrid_backward(enc, view_id, vw, vh, adam_cfg.bilagrid_tv, pred_chw_, dL_dapp_, dL_dpixels_);
                } else if (use_app) {
                    encode_appearance_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
                    encode_loss(enc, pred_app_chw_, *targets[0], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
                    encode_appearance_backward(enc, view_id, vw, vh, pred_chw_, dL_dapp_, dL_dpixels_);
                } else {
                    encode_loss(enc, pred_chw_, *targets[0], vw, vh, loss_cfg, dL_dpixels_, mask_ptr, vp);
                }
                if (use_depth) {
                    encode_depth_loss(enc, pred_depth_, *depth_ptr, rast_.final_T_buf(), vw, vh,
                                      opts.depth_cfg, dL_ddepth_, mask_ptr);
                }
                if (use_dn) {
                    if (use_normal) {
                        encode_normal_consistency_loss(enc, pred_normal_, pred_depth_, rast_.final_T_buf(), cams[0],
                                                       vw, vh, opts.lambda_normal, use_depth,
                                                       dL_dnormal_, dL_ddepth_, mask_ptr);
                    } else {
                        const size_t px = size_t(vw) * size_t(vh);
                        dL_dnormal_.resize(ctx_.mtl_device(), px * 3u * sizeof(float));
                        ctx_.encode_fill_buffer(enc, dL_dnormal_.binding(), px * 3u * sizeof(float), 0u, false);
                        if (!use_depth) {
                            dL_ddepth_.resize(ctx_.mtl_device(), px * sizeof(float));
                            ctx_.encode_fill_buffer(enc, dL_ddepth_.binding(), px * sizeof(float), 0u, false);
                        }
                    }
                    if (use_pose) {
                        ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
                    }
                    rast_.encode_backward_render_depth_normal(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                                              pred_depth_, dL_dnormal_, projected_grads_,
                                                              grad_depth_proj_, grad_normal_proj_, true,
                                                              distort_w, mask_ptr);
                    rast_.encode_backward_preprocess_indirect(enc, cams[0], vw, vh, opts.scale_modifier,
                                                              projected_grads_, grad_means3D_, grad_scales_,
                                                              grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                              grad_sh_rest_, &grad_depth_proj_,
                                                              use_pose ? &grad_cam_pose_ : nullptr);
                    if (use_normal) {
                        rast_.encode_backward_add_normal_grad(enc, cams[0], vw, vh, opts.scale_modifier,
                                                              grad_normal_proj_, grad_rotations_, true,
                                                              use_pose ? &grad_cam_pose_ : nullptr);
                    }
                } else if (use_depth) {
                    if (use_pose) {
                        ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
                    }
                    rast_.encode_backward_render_depth(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                                       pred_depth_, projected_grads_, grad_depth_proj_, true);
                    rast_.encode_backward_preprocess_indirect(enc, cams[0], vw, vh, opts.scale_modifier,
                                                              projected_grads_, grad_means3D_, grad_scales_,
                                                              grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                              grad_sh_rest_, &grad_depth_proj_,
                                                              use_pose ? &grad_cam_pose_ : nullptr);
                } else {
                    if (use_pose) {
                        ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
                    }
                    rast_.encode_backward_render(enc, vw, vh, bg, dL_dpixels_, projected_grads_, true);
                    rast_.encode_backward_preprocess_indirect(enc, cams[0], vw, vh, opts.scale_modifier,
                                                              projected_grads_, grad_means3D_, grad_scales_,
                                                              grad_rotations_, grad_opacities_, grad_sh_dc_,
                                                              grad_sh_rest_, nullptr,
                                                              use_pose ? &grad_cam_pose_ : nullptr);
                }
                if (opts.encode_step_stats) {
                    active_indirect_state_ = &rast_.indirect_state_buf();
                    opts.encode_step_stats(enc, 0u, vw, vh);
                    active_indirect_state_ = nullptr;
                }
                const bool ema_was_init = ema_initialized_;
                const uint32_t ema_prev_count = ema_count_;
                apply_adam_on_encoder(enc, adam_cfg, &rast_.indirect_state_buf(), true);
                if (use_bg) encode_bilagrid_adam(enc, view_id, adam_cfg, &rast_.indirect_state_buf(), false);
                else if (use_app) encode_appearance_adam(enc, view_id, adam_cfg, &rast_.indirect_state_buf(), false);
                if (opts.update_ema) encode_ema_update(enc, opts.ema_decay, &rast_.indirect_state_buf(), true);
                MetalContext::end_compute_encoder(enc);

                if (use_async) {
                    MetalContext::commit_async(cb);
                    pending_cb2_ = cb;
                    pending_was_indirect_ = true;
                    pending_app_view_ = use_app ? view_id : 0xFFFFFFFFu;
                    pending_bg_view_ = use_bg ? view_id : 0xFFFFFFFFu;
                    pending_retry_.valid = true;
                    pending_retry_.cam = cams[0];
                    pending_retry_.target = targets[0];
                    pending_retry_.mask = mask_ptr;
                    pending_retry_.depth = depth_ptr;
                    pending_retry_.width = vw;
                    pending_retry_.height = vh;
                    pending_retry_.valid_pixels = vp;
                    pending_retry_.bg = bg;
                    pending_retry_.loss_cfg = loss_cfg;
                    pending_retry_.adam_cfg = adam_cfg;
                    pending_retry_.depth_cfg = opts.depth_cfg;
                    pending_retry_.scale_modifier = opts.scale_modifier;
                    pending_retry_.compact_box_mult = rast_.compact_box_mult();
                    pending_retry_.use_app = use_app;
                    pending_retry_.use_bilagrid = use_bg;
                    pending_retry_.use_depth = use_depth;
                    pending_retry_.use_normal = use_normal;
                    pending_retry_.use_distort = use_distort;
                    pending_retry_.lambda_normal = opts.lambda_normal;
                    pending_retry_.lambda_distort = opts.lambda_distort;
                    pending_retry_.view_id = view_id;
                    pending_retry_.update_ema = opts.update_ema;
                    pending_retry_.ema_decay = opts.ema_decay;
                    pending_retry_.encode_step_stats = opts.encode_step_stats;
                    pending_handles_ = std::move(const_cast<BatchOptions&>(opts).pinned_handles);
                    res.loss = last_completed_loss_;
                    res.psnr = last_completed_psnr_;
                    res.pairs = rast_.last_pair_count();
                    res.forward_ms = last_completed_cb2_ms_;
                    res.total_ms = last_completed_cb2_ms_;
                    return res;
                }

                const double cb_ms = MetalContext::commit_and_wait(cb);
                uint32_t total_pairs = 0u;
                const bool overflow = rast_.read_indirect_overflow(total_pairs);
                rast_.record_indirect_pairs(total_pairs);
                res.pairs = total_pairs;
                if (overflow) {
                    if (step_ > 0u) --step_;
                    if (use_app && view_id < app_steps_.size() && app_steps_[view_id] > 0u) --app_steps_[view_id];
                    if (use_bg && view_id < bilagrid_steps_.size() && bilagrid_steps_[view_id] > 0u) --bilagrid_steps_[view_id];
                    if (opts.update_ema) {
                        ema_initialized_ = ema_was_init;
                        ema_count_ = ema_prev_count;
                    }
                    rast_.ensure_indirect_pair_capacity(
                        std::max(total_pairs * 3u / 2u, rast_.indirect_pair_capacity() * 2u));
                    continue;
                }
                last_completed_loss_ = loss_accum_.data_as<float>()[0];
                const float mse = loss_accum_.data_as<float>()[1];
                last_completed_psnr_ = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
                last_completed_cb2_ms_ = cb_ms;
                if (use_pose) {
                    const float* gp = grad_cam_pose_.data_as<float>();
                    if (opts.out_pose_grads) {
                        for (int k = 0; k < 6; ++k) (*opts.out_pose_grads)[0][k] = gp[k];
                    }
                    if (opts.out_pp_grads) {
                        (*opts.out_pp_grads)[0][0] = gp[6];
                        (*opts.out_pp_grads)[0][1] = gp[7];
                    }
                }
                res.loss = last_completed_loss_;
                res.psnr = last_completed_psnr_;
                res.forward_ms = cb_ms;
                res.total_ms = cb_ms;
                return res;
            }
            return res;
        }

        RenderTimings ft{};
        void* cb1 = nullptr;
        if (use_async) {
            cb1 = rast_.forward_training_prepare_submit_async(cams[0], vw, vh, opts.scale_modifier);
            flush_async();
            res.pairs = rast_.forward_training_prepare_finish_async(cb1, vw, vh, pred_chw_, &ft);
        } else {
            flush_async();
            rast_.forward_training_prepare(cams[0], vw, vh, opts.scale_modifier, pred_chw_, &ft, false);
            res.pairs = ft.total_pairs;
        }

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        if (use_dn) {
            rast_.encode_compute_projected_normals(enc, cams[0], vw, vh, opts.scale_modifier);
            rast_.encode_forward_training_render_depth_normal(enc, vw, vh, bg, pred_chw_, pred_depth_, pred_normal_, &ft);
        } else if (use_depth) {
            rast_.encode_forward_training_render_depth(enc, vw, vh, bg, pred_chw_, pred_depth_, &ft);
        } else {
            rast_.encode_forward_training_render(enc, vw, vh, bg, pred_chw_, &ft);
        }
        if (use_bg) {
            encode_bilagrid_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *targets[0], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
            encode_bilagrid_backward(enc, view_id, vw, vh, adam_cfg.bilagrid_tv, pred_chw_, dL_dapp_, dL_dpixels_);
        } else if (use_app) {
            encode_appearance_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *targets[0], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
            encode_appearance_backward(enc, view_id, vw, vh, pred_chw_, dL_dapp_, dL_dpixels_);
        } else {
            encode_loss(enc, pred_chw_, *targets[0], vw, vh, loss_cfg, dL_dpixels_, mask_ptr, vp);
        }
        if (use_depth) {
            encode_depth_loss(enc, pred_depth_, *depth_ptr, rast_.final_T_buf(), vw, vh,
                              opts.depth_cfg, dL_ddepth_, mask_ptr);
        }
        if (use_dn) {
            if (use_normal) {
                encode_normal_consistency_loss(enc, pred_normal_, pred_depth_, rast_.final_T_buf(), cams[0],
                                               vw, vh, opts.lambda_normal, use_depth,
                                               dL_dnormal_, dL_ddepth_, mask_ptr);
            } else {
                const size_t px = size_t(vw) * size_t(vh);
                dL_dnormal_.resize(ctx_.mtl_device(), px * 3u * sizeof(float));
                ctx_.encode_fill_buffer(enc, dL_dnormal_.binding(), px * 3u * sizeof(float), 0u, false);
                if (!use_depth) {
                    dL_ddepth_.resize(ctx_.mtl_device(), px * sizeof(float));
                    ctx_.encode_fill_buffer(enc, dL_ddepth_.binding(), px * sizeof(float), 0u, false);
                }
            }
            if (use_pose) {
                ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
            }
            rast_.encode_backward_render_depth_normal(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                                      pred_depth_, dL_dnormal_, projected_grads_,
                                                      grad_depth_proj_, grad_normal_proj_, false,
                                                      distort_w, mask_ptr);
            rast_.encode_backward_preprocess(enc, cams[0], vw, vh, opts.scale_modifier, projected_grads_,
                                             grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                             grad_sh_dc_, grad_sh_rest_, &grad_depth_proj_,
                                             use_pose ? &grad_cam_pose_ : nullptr);
            if (use_normal) {
                rast_.encode_backward_add_normal_grad(enc, cams[0], vw, vh, opts.scale_modifier,
                                                      grad_normal_proj_, grad_rotations_, false,
                                                      use_pose ? &grad_cam_pose_ : nullptr);
            }
        } else if (use_depth) {
            if (use_pose) {
                ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
            }
            rast_.encode_backward_render_depth(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                               pred_depth_, projected_grads_, grad_depth_proj_);
            rast_.encode_backward_preprocess(enc, cams[0], vw, vh, opts.scale_modifier, projected_grads_,
                                             grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                             grad_sh_dc_, grad_sh_rest_, &grad_depth_proj_,
                                             use_pose ? &grad_cam_pose_ : nullptr);
        } else {
            if (use_pose) {
                ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
            }
            rast_.encode_backward_render(enc, vw, vh, bg, dL_dpixels_, projected_grads_);
            rast_.encode_backward_preprocess(enc, cams[0], vw, vh, opts.scale_modifier, projected_grads_,
                                             grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                             grad_sh_dc_, grad_sh_rest_, nullptr,
                                             use_pose ? &grad_cam_pose_ : nullptr);
        }
        if (opts.encode_step_stats) opts.encode_step_stats(enc, 0u, vw, vh);
        if (can_fuse_all) {
            apply_adam_on_encoder(enc, adam_cfg);
            if (use_bg) encode_bilagrid_adam(enc, view_id, adam_cfg);
            else if (use_app) encode_appearance_adam(enc, view_id, adam_cfg);
            if (opts.update_ema) encode_ema_update(enc, opts.ema_decay, nullptr, true);
        }
        MetalContext::end_compute_encoder(enc);

        if (use_async) {
            MetalContext::commit_async(cb);
            pending_cb2_ = cb;
            pending_handles_ = std::move(const_cast<BatchOptions&>(opts).pinned_handles);
            res.loss = last_completed_loss_;
            res.psnr = last_completed_psnr_;
            res.forward_ms = ft.preprocess_ms + last_completed_cb2_ms_;
            res.total_ms = res.forward_ms;
            return res;
        }

        const double fused_ms = MetalContext::commit_and_wait(cb);
        last_completed_loss_ = loss_accum_.data_as<float>()[0];
        const float mse = loss_accum_.data_as<float>()[1];
        last_completed_psnr_ = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
        last_completed_cb2_ms_ = fused_ms;
        if (use_pose) {
            const float* gp = grad_cam_pose_.data_as<float>();
            if (opts.out_pose_grads) {
                for (int k = 0; k < 6; ++k) (*opts.out_pose_grads)[0][k] = gp[k];
            }
            if (opts.out_pp_grads) {
                (*opts.out_pp_grads)[0][0] = gp[6];
                (*opts.out_pp_grads)[0][1] = gp[7];
            }
        }
        res.loss = last_completed_loss_;
        res.psnr = last_completed_psnr_;
        res.forward_ms = ft.preprocess_ms + fused_ms;

        if (!can_fuse_all) {
            if (opts.post_view_stats) opts.post_view_stats(0u, vw, vh);
            void* cb_a = ctx_.begin_command_buffer();
            void* enc_a = ctx_.begin_compute_encoder(cb_a);
            apply_adam_on_encoder(enc_a, adam_cfg);
            if (use_bg) encode_bilagrid_adam(enc_a, view_id, adam_cfg);
            else if (use_app) encode_appearance_adam(enc_a, view_id, adam_cfg);
            if (opts.update_ema) encode_ema_update(enc_a, opts.ema_decay, nullptr, true);
            MetalContext::end_compute_encoder(enc_a);
            res.adam_ms = MetalContext::commit_and_wait(cb_a);
        }
        res.total_ms = res.forward_ms + res.adam_ms;
        return res;
    }

    flush_async();
    void* dev = ctx_.mtl_device();
    const uint32_t c3 = P * 3u, c4 = P * 4u, c1 = P, c45 = P * IGS_SH_REST_VALUES;
    acc_xyz_.resize(dev, size_t(c3) * sizeof(float));
    acc_sc_.resize(dev, size_t(c3) * sizeof(float));
    acc_rot_.resize(dev, size_t(c4) * sizeof(float));
    acc_op_.resize(dev, size_t(c1) * sizeof(float));
    acc_dc_.resize(dev, size_t(c3) * sizeof(float));
    acc_rest_.resize(dev, size_t(c45) * sizeof(float));

    const float inv_B = 1.0f / float(B);
    double loss_sum = 0.0;
    double mse_sum = 0.0;

    for (uint32_t v = 0; v < B; ++v) {
        const uint32_t vw = widths[v];
        const uint32_t vh = heights[v];
        const MetalBuffer* mask_ptr = (opts.masks && opts.masks->size() == B) ? (*opts.masks)[v] : nullptr;
        const MetalBuffer* depth_ptr = (opts.depths && opts.depths->size() == B) ? (*opts.depths)[v] : nullptr;
        const bool use_depth = (depth_ptr != nullptr && depth_ptr->valid() && opts.depth_cfg.lambda_depth > 0.0f);
        const bool use_normal = (opts.lambda_normal > 0.0f);
        const bool use_distort = (opts.lambda_distort > 0.0f);
        const bool use_dn = (use_normal || use_distort);
        const uint32_t vp = (opts.valid_pixels && opts.valid_pixels->size() == B) ? (*opts.valid_pixels)[v] : 0u;
        const uint32_t denom_px = (mask_ptr && vp > 0u) ? vp : (vw * vh);
        const float distort_w = use_distort ? (opts.lambda_distort / float(std::max(1u, denom_px))) : 0.0f;
        const uint32_t view_id = (use_bg || use_app) ? (*opts.view_ids)[v] : 0u;

        RenderTimings ft{};
        rast_.forward_training_prepare(cams[v], vw, vh, opts.scale_modifier, pred_chw_, &ft, false);
        res.pairs += ft.total_pairs;

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        if (use_dn) {
            rast_.encode_compute_projected_normals(enc, cams[v], vw, vh, opts.scale_modifier);
            rast_.encode_forward_training_render_depth_normal(enc, vw, vh, bg, pred_chw_, pred_depth_, pred_normal_, &ft);
        } else if (use_depth) {
            rast_.encode_forward_training_render_depth(enc, vw, vh, bg, pred_chw_, pred_depth_, &ft);
        } else {
            rast_.encode_forward_training_render(enc, vw, vh, bg, pred_chw_, &ft);
        }
        if (use_bg) {
            encode_bilagrid_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *targets[v], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
            encode_bilagrid_backward(enc, view_id, vw, vh, adam_cfg.bilagrid_tv, pred_chw_, dL_dapp_, dL_dpixels_);
        } else if (use_app) {
            encode_appearance_forward(enc, view_id, vw, vh, pred_chw_, pred_app_chw_);
            encode_loss(enc, pred_app_chw_, *targets[v], vw, vh, loss_cfg, dL_dapp_, mask_ptr, vp);
            encode_appearance_backward(enc, view_id, vw, vh, pred_chw_, dL_dapp_, dL_dpixels_);
        } else {
            encode_loss(enc, pred_chw_, *targets[v], vw, vh, loss_cfg, dL_dpixels_, mask_ptr, vp);
        }
        if (use_depth) {
            encode_depth_loss(enc, pred_depth_, *depth_ptr, rast_.final_T_buf(), vw, vh,
                              opts.depth_cfg, dL_ddepth_, mask_ptr);
        }
        if (use_dn) {
            if (use_normal) {
                encode_normal_consistency_loss(enc, pred_normal_, pred_depth_, rast_.final_T_buf(), cams[v],
                                               vw, vh, opts.lambda_normal, use_depth,
                                               dL_dnormal_, dL_ddepth_, mask_ptr);
            } else {
                const size_t px = size_t(vw) * size_t(vh);
                dL_dnormal_.resize(ctx_.mtl_device(), px * 3u * sizeof(float));
                ctx_.encode_fill_buffer(enc, dL_dnormal_.binding(), px * 3u * sizeof(float), 0u, false);
                if (!use_depth) {
                    dL_ddepth_.resize(ctx_.mtl_device(), px * sizeof(float));
                    ctx_.encode_fill_buffer(enc, dL_ddepth_.binding(), px * sizeof(float), 0u, false);
                }
            }
            rast_.encode_backward_render_depth_normal(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                                      pred_depth_, dL_dnormal_, projected_grads_,
                                                      grad_depth_proj_, grad_normal_proj_, false,
                                                      distort_w, mask_ptr);
        } else if (use_depth) {
            rast_.encode_backward_render_depth(enc, vw, vh, bg, dL_dpixels_, dL_ddepth_,
                                               pred_depth_, projected_grads_, grad_depth_proj_);
        } else {
            rast_.encode_backward_render(enc, vw, vh, bg, dL_dpixels_, projected_grads_);
        }
        const MetalBuffer* dg_ptr = (use_depth || use_dn) ? &grad_depth_proj_ : nullptr;
        if (use_pose) {
            ctx_.encode_fill_buffer(enc, grad_cam_pose_.binding(), 8u * sizeof(float), 0u, false);
        }
        if (v == 0u) {
            rast_.encode_backward_preprocess(enc, cams[v], vw, vh, opts.scale_modifier, projected_grads_,
                                             acc_xyz_, acc_sc_, acc_rot_, acc_op_, acc_dc_, acc_rest_, dg_ptr,
                                             use_pose ? &grad_cam_pose_ : nullptr);
            if (use_normal) {
                rast_.encode_backward_add_normal_grad(enc, cams[v], vw, vh, opts.scale_modifier,
                                                      grad_normal_proj_, acc_rot_, false,
                                                      use_pose ? &grad_cam_pose_ : nullptr);
            }
        } else {
            rast_.encode_backward_preprocess(enc, cams[v], vw, vh, opts.scale_modifier, projected_grads_,
                                             grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                             grad_sh_dc_, grad_sh_rest_, dg_ptr,
                                             use_pose ? &grad_cam_pose_ : nullptr);
            if (use_normal) {
                rast_.encode_backward_add_normal_grad(enc, cams[v], vw, vh, opts.scale_modifier,
                                                      grad_normal_proj_, grad_rotations_, false,
                                                      use_pose ? &grad_cam_pose_ : nullptr);
            }
            auto accum = [&](MetalBuffer& dst, MetalBuffer& src, uint32_t n, bool bar) {
                ctx_.encode_compute(enc, "accumulate_float_buffer",
                                    {dst.binding(), src.binding()},
                                    {{&n, sizeof(n)}}, n, 1, 1, 256, 1, 1, bar);
            };
            accum(acc_xyz_, grad_means3D_, c3, true);
            accum(acc_sc_, grad_scales_, c3, false);
            accum(acc_rot_, grad_rotations_, c4, false);
            accum(acc_op_, grad_opacities_, c1, false);
            accum(acc_dc_, grad_sh_dc_, c3, false);
            accum(acc_rest_, grad_sh_rest_, c45, false);
        }
        if (opts.encode_step_stats) opts.encode_step_stats(enc, v, vw, vh);
        if (use_bg) encode_bilagrid_adam(enc, view_id, adam_cfg);
        else if (use_app) encode_appearance_adam(enc, view_id, adam_cfg);
        MetalContext::end_compute_encoder(enc);
        res.backward_render_ms += ft.preprocess_ms + MetalContext::commit_and_wait(cb);
        if (use_pose) {
            const float* gp = grad_cam_pose_.data_as<float>();
            if (opts.out_pose_grads) {
                for (int k = 0; k < 6; ++k) (*opts.out_pose_grads)[v][k] = gp[k];
            }
            if (opts.out_pp_grads) {
                (*opts.out_pp_grads)[v][0] = gp[6];
                (*opts.out_pp_grads)[v][1] = gp[7];
            }
        }
        loss_sum += static_cast<double>(loss_accum_.data_as<float>()[0]);
        mse_sum += static_cast<double>(loss_accum_.data_as<float>()[1]);
        if (opts.post_view_stats) opts.post_view_stats(v, vw, vh);
    }

    void* cb_step = ctx_.begin_command_buffer();
    void* enc_step = ctx_.begin_compute_encoder(cb_step);
    auto scale_g = [&](MetalBuffer& buf, uint32_t n) {
        ctx_.encode_compute(enc_step, "scale_float_buffer",
                            {buf.binding()},
                            {{&inv_B, sizeof(inv_B)}, {&n, sizeof(n)}},
                            n, 1, 1, 256, 1, 1, false);
    };
    scale_g(acc_xyz_, c3); scale_g(acc_sc_, c3); scale_g(acc_rot_, c4);
    scale_g(acc_op_, c1);  scale_g(acc_dc_, c3); scale_g(acc_rest_, c45);

    std::swap(grad_means3D_, acc_xyz_);
    std::swap(grad_scales_, acc_sc_);
    std::swap(grad_rotations_, acc_rot_);
    std::swap(grad_opacities_, acc_op_);
    std::swap(grad_sh_dc_, acc_dc_);
    std::swap(grad_sh_rest_, acc_rest_);

    apply_adam_on_encoder(enc_step, adam_cfg);
    if (opts.update_ema) encode_ema_update(enc_step, opts.ema_decay, nullptr, true);
    MetalContext::end_compute_encoder(enc_step);
    res.adam_ms = MetalContext::commit_and_wait(cb_step);

    res.loss = static_cast<float>(loss_sum * double(inv_B));
    const double mean_mse = mse_sum * double(inv_B);
    res.psnr = mean_mse > 0.0 ? static_cast<float>(-10.0 * std::log10(mean_mse)) : 99.0f;
    last_completed_loss_ = res.loss;
    last_completed_psnr_ = res.psnr;
    res.total_ms = res.backward_render_ms + res.adam_ms;
    return res;
}

TrainStepResult MetalTrainer::train_batch_multi(
    const std::vector<CameraParams>& cams,
    const std::vector<const MetalBuffer*>& targets,
    const std::vector<uint32_t>& widths,
    const std::vector<uint32_t>& heights,
    const std::array<float, 3>& bg,
    const LossConfig& loss_cfg,
    const AdamConfig& adam_cfg,
    const std::function<void(uint32_t, uint32_t, uint32_t)>& per_view_stats,
    float scale_modifier) {
    BatchOptions opts{};
    opts.scale_modifier = scale_modifier;
    opts.post_view_stats = per_view_stats;
    opts.fuse_single_view = false;
    return train_batch_step_ex(cams, targets, widths, heights, bg, loss_cfg, adam_cfg, opts);
}

void bake_3d_filter_for_export(
    const MetalRasterizer& rast,
    std::vector<float>& out_scales_baked,
    std::vector<float>& out_opacities_baked) {
    const uint32_t P = rast.gaussian_count();
    const bool has_f3d = rast.has_filter_3d();
    const bool is_2dgs = rast.is_2dgs();
    if ((!has_f3d && !is_2dgs) || P == 0u) return;
    const float* sc = const_cast<MetalRasterizer&>(rast).scales_raw_buf().data_as<float>();
    const float* op = const_cast<MetalRasterizer&>(rast).opacities_buf().data_as<float>();
    const float* f3d = has_f3d ? rast.filter_3d_var_buf().data_as<float>() : nullptr;
    out_scales_baked.resize(size_t(P) * 3u);
    if (has_f3d) out_opacities_baked.resize(P);
    for (uint32_t i = 0; i < P; ++i) {
        const float s3d_sq = has_f3d ? std::max(f3d[i], 0.0f) : 0.0f;
        float c3d = 1.0f;
        const uint32_t n_axes = is_2dgs ? 2u : 3u;
        for (uint32_t k = 0; k < n_axes; ++k) {
            const float sr = std::exp(sc[3u * i + k]);
            if (has_f3d && s3d_sq > 0.0f) {
                const float se = std::sqrt(sr * sr + s3d_sq);
                out_scales_baked[3u * i + k] = std::log(std::max(se, 1.0e-12f));
                c3d *= (sr / se);
            } else {
                out_scales_baked[3u * i + k] = sc[3u * i + k];
            }
        }
        if (is_2dgs) {
            out_scales_baked[3u * i + 2u] = std::min(
                -12.0f, std::min(out_scales_baked[3u * i + 0u], out_scales_baked[3u * i + 1u]) - 6.0f);
        }
        if (has_f3d) {
            const float sig = 1.0f / (1.0f + std::exp(-op[i]));
            const float sig_b = std::clamp(sig * c3d, 1.0e-6f, 1.0f - 1.0e-6f);
            out_opacities_baked[i] = std::log(sig_b / (1.0f - sig_b));
        }
    }
}

void MetalTrainer::export_ply(const std::string& path) const {
    flush_async();
    const uint32_t P = rast_.gaussian_count();
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY for writing: " + path);

    f << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << P << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < IGS_SH_REST_VALUES; ++i) {
        f << "property float f_rest_" << i << "\n";
    }
    f << "property float opacity\n"
      << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
      << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
      << "end_header\n";

    std::vector<float> sc_baked, op_baked;
    bake_3d_filter_for_export(rast_, sc_baked, op_baked);
    const float* xyz = rast_.means3D_buf().data_as<float>();
    const float* dc = rast_.sh_dc_buf().data_as<float>();
    const float* rest = rast_.sh_rest_is_float() ? rast_.sh_rest_f_buf().data_as<float>() : nullptr;
    const float* op = op_baked.empty() ? rast_.opacities_buf().data_as<float>() : op_baked.data();
    const float* sc = sc_baked.empty() ? rast_.scales_raw_buf().data_as<float>() : sc_baked.data();
    const float* rot = rast_.rotations_buf().data_as<float>();
    const float zeros[IGS_SH_REST_VALUES] = {};

    for (uint32_t i = 0; i < P; ++i) {
        f.write(reinterpret_cast<const char*>(xyz + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(dc + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(rest ? (rest + IGS_SH_REST_VALUES * i) : zeros),
                IGS_SH_REST_VALUES * sizeof(float));
        f.write(reinterpret_cast<const char*>(op + i), sizeof(float));
        f.write(reinterpret_cast<const char*>(sc + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(rot + 4u * i), 4u * sizeof(float));
    }
    if (!f) throw std::runtime_error("Failed while writing PLY: " + path);
}

namespace {
struct OptimizerCheckpointHeader {
    char magic[4];
    uint32_t version;
    uint32_t step;
    uint32_t count;
    uint32_t fp16_sh_moments;
    uint32_t sh_degree;
    float compact_box_mult;
    uint32_t reserved[5];
};
static_assert(sizeof(OptimizerCheckpointHeader) == 48, "OptimizerCheckpointHeader must be 48 bytes");

struct SavedPoseRecord {
    int32_t id;
    int32_t pad;
    double position[3];
    double rotation[9];
    float viewmatrix[16];
    float campos[3];
    float pad2;
};

struct SavedPoseRecordV2 {
    int32_t id;
    int32_t pad;
    double position[3];
    double rotation[9];
    float viewmatrix[16];
    float campos[3];
    float pad2;
    float cx_offset_frac;
    float cy_offset_frac;
};
static_assert(sizeof(SavedPoseRecordV2) == 192, "SavedPoseRecordV2 size");

struct SavedSceneSig {
    uint32_t num_views;
    uint32_t pad;
    uint64_t hash;
};
static_assert(sizeof(SavedSceneSig) == 16, "SavedSceneSig size");

constexpr uint32_t kTagBilaGrid = 0x42534749u;  // "IGSB"
constexpr uint32_t kTagAppear   = 0x41534749u;  // "IGSA"
constexpr uint32_t kTagRawGeom  = 0x52534749u;  // "IGSR"
constexpr uint32_t kTagPoses    = 0x50534749u;  // "IGSP"
constexpr uint32_t kTagPosesV2  = 0x51534749u;  // "IGSQ"
constexpr uint32_t kTagSceneSig = 0x53534749u;  // "IGSS"

uint64_t compute_scene_signature(const std::vector<ColmapView>& views) {
    uint64_t h = 14695981039346656037ull;  // FNV-1a 64-bit offset basis
    auto mix_bytes = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ull;
        }
    };
    const uint64_t count = static_cast<uint64_t>(views.size());
    mix_bytes(&count, sizeof(count));
    for (const auto& v : views) {
        const int32_t id = v.id;
        const uint32_t w = v.width;
        const uint32_t ht = v.height;
        const uint32_t nlen = static_cast<uint32_t>(v.name.size());
        mix_bytes(&id, sizeof(id));
        mix_bytes(&w, sizeof(w));
        mix_bytes(&ht, sizeof(ht));
        mix_bytes(&nlen, sizeof(nlen));
        if (!v.name.empty()) mix_bytes(v.name.data(), v.name.size());
    }
    return h;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

}  // namespace

void MetalTrainer::save_optimizer_state(
    const std::string& path,
    const std::vector<ColmapView>* opt_poses_views,
    const std::vector<ColmapView>* scene_views) const {
    flush_async();
    const uint32_t P = rast_.gaussian_count();
    const std::filesystem::path target_path(path);
    const std::filesystem::path parent = target_path.parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    const std::filesystem::path tmp_path(
        path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(step_));

    try {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("Failed to open optimizer state for writing: " + tmp_path.string());

        OptimizerCheckpointHeader hdr{};
        std::memcpy(hdr.magic, "IGSO", 4);
        hdr.version = 1u;
        hdr.step = step_;
        hdr.count = P;
        hdr.fp16_sh_moments = fp16_sh_moments_ ? 1u : 0u;
        hdr.sh_degree = rast_.sh_degree();
        hdr.compact_box_mult = rast_.compact_box_mult();
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        auto write_buf = [&](const MetalBuffer& buf, size_t bytes) {
            if (bytes == 0u) return;
            if (!buf.valid() || buf.size_bytes() < bytes) {
                throw std::runtime_error("Optimizer buffer smaller than expected while saving: " + path);
            }
            f.write(static_cast<const char*>(buf.data()), static_cast<std::streamsize>(bytes));
        };

        const size_t p3 = static_cast<size_t>(P) * 3u * sizeof(float);
        const size_t p4 = static_cast<size_t>(P) * 4u * sizeof(float);
        const size_t p1 = static_cast<size_t>(P) * sizeof(float);
        const size_t p45_m = static_cast<size_t>(P) * IGS_SH_REST_VALUES * (fp16_sh_moments_ ? sizeof(uint16_t) : sizeof(float));
        write_buf(m_means3D_, p3);   write_buf(v_means3D_, p3);
        write_buf(m_scales_, p3);    write_buf(v_scales_, p3);
        write_buf(m_rotations_, p4); write_buf(v_rotations_, p4);
        write_buf(m_opacities_, p1); write_buf(v_opacities_, p1);
        write_buf(m_sh_dc_, p3);     write_buf(v_sh_dc_, p3);
        write_buf(m_sh_rest_, p45_m); write_buf(v_sh_rest_, p45_m);

        // Optional appearance or bilateral grid state tags for exact color-compensation resume.
        if (bilagrid_views_ > 0u && bilagrid_grids_.valid()) {
            const uint32_t tag_hdr[2] = {kTagBilaGrid, bilagrid_views_};
            const size_t grid_bytes = static_cast<size_t>(bilagrid_views_) * 16u * 16u * 8u * 12u * sizeof(float);
            f.write(reinterpret_cast<const char*>(tag_hdr), sizeof(tag_hdr));
            f.write(reinterpret_cast<const char*>(bilagrid_steps_.data()),
                    static_cast<std::streamsize>(bilagrid_views_ * sizeof(uint32_t)));
            write_buf(bilagrid_grids_, grid_bytes);
            write_buf(bilagrid_m_, grid_bytes);
            write_buf(bilagrid_v_, grid_bytes);
        } else if (appearance_views_ > 0u && app_params_.valid()) {
            const uint32_t tag_hdr[2] = {kTagAppear, appearance_views_};
            const size_t app_bytes = static_cast<size_t>(appearance_views_) * 12u * sizeof(float);
            f.write(reinterpret_cast<const char*>(tag_hdr), sizeof(tag_hdr));
            f.write(reinterpret_cast<const char*>(app_steps_.data()),
                    static_cast<std::streamsize>(appearance_views_ * sizeof(uint32_t)));
            write_buf(app_params_, app_bytes);
            write_buf(app_m_, app_bytes);
            write_buf(app_v_, app_bytes);
        }

        // Raw unbaked trainable scales & opacities (prevents 3D Mip-Splatting double-bake on resume).
        if (P > 0u && rast_.scales_raw_buf().valid() && rast_.opacities_buf().valid()) {
            const uint32_t tag_hdr[2] = {kTagRawGeom, P};
            f.write(reinterpret_cast<const char*>(tag_hdr), sizeof(tag_hdr));
            write_buf(rast_.scales_raw_buf(), p3);
            write_buf(rast_.opacities_buf(), p1);
        }

        // Optional refined train-view poses & principal points (when trained with --opt_poses / --opt_pp).
        if (opt_poses_views && !opt_poses_views->empty()) {
            const uint32_t nv = static_cast<uint32_t>(opt_poses_views->size());
            const uint32_t tag_hdr[2] = {kTagPosesV2, nv};
            f.write(reinterpret_cast<const char*>(tag_hdr), sizeof(tag_hdr));
            for (const auto& v : *opt_poses_views) {
                SavedPoseRecordV2 rec{};
                rec.id = static_cast<int32_t>(v.id);
                for (int k = 0; k < 3; ++k) rec.position[k] = v.position[k];
                for (int k = 0; k < 9; ++k) rec.rotation[k] = v.rotation[k];
                for (int k = 0; k < 16; ++k) rec.viewmatrix[k] = v.camera.viewmatrix[k];
                for (int k = 0; k < 3; ++k) rec.campos[k] = v.camera.campos[k];
                rec.cx_offset_frac = v.camera.cx_offset_frac;
                rec.cy_offset_frac = v.camera.cy_offset_frac;
                f.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            }
        }

        // Optional scene identity signature to prevent resuming into a mismatched dataset.
        if (scene_views && !scene_views->empty()) {
            const uint32_t tag_hdr[2] = {kTagSceneSig, 1u};
            SavedSceneSig sig{};
            sig.num_views = static_cast<uint32_t>(scene_views->size());
            sig.hash = compute_scene_signature(*scene_views);
            f.write(reinterpret_cast<const char*>(tag_hdr), sizeof(tag_hdr));
            f.write(reinterpret_cast<const char*>(&sig), sizeof(sig));
        }

        f.flush();
        if (!f) throw std::runtime_error("Failed while writing optimizer state: " + path);
        f.close();
        if (!f) throw std::runtime_error("Failed while closing optimizer state: " + path);
        std::filesystem::rename(tmp_path, target_path);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

bool MetalTrainer::load_optimizer_state(
    const std::string& path,
    float* out_compact_box_mult,
    uint32_t* out_sh_degree,
    std::vector<ColmapView>* out_opt_poses_views,
    const std::vector<ColmapView>* scene_views) {
    flush_async();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff total_off = f.tellg();
    if (total_off < static_cast<std::streamoff>(sizeof(OptimizerCheckpointHeader))) return false;
    const uint64_t total_size = static_cast<uint64_t>(total_off);
    f.seekg(0, std::ios::beg);

    OptimizerCheckpointHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "IGSO", 4) != 0 || hdr.version != 1u) return false;
    const uint32_t P = rast_.gaussian_count();
    if (hdr.count != P || hdr.fp16_sh_moments > 1u || hdr.sh_degree > 3u) return false;

    const bool saved_fp16 = (hdr.fp16_sh_moments != 0u);
    const size_t p3 = static_cast<size_t>(P) * 3u * sizeof(float);
    const size_t p4 = static_cast<size_t>(P) * 4u * sizeof(float);
    const size_t p1 = static_cast<size_t>(P) * sizeof(float);
    const size_t p45_m = static_cast<size_t>(P) * IGS_SH_REST_VALUES * (saved_fp16 ? sizeof(uint16_t) : sizeof(float));
    const uint64_t base_payload = 2ull * (uint64_t(p3) + uint64_t(p3) + uint64_t(p4) +
                                          uint64_t(p1) + uint64_t(p3) + uint64_t(p45_m));
    const uint64_t expected_base = sizeof(hdr) + base_payload;
    if (total_size < expected_base) return false;

    // Stage base optimizer moments without mutating any live state.
    std::vector<uint8_t> staged_base(static_cast<size_t>(base_payload));
    if (base_payload > 0u) {
        f.read(reinterpret_cast<char*>(staged_base.data()), static_cast<std::streamsize>(base_payload));
        if (!f) return false;
    }

    // Staged optional sections.
    bool has_bg = false;
    std::vector<uint32_t> bg_steps_tmp;
    std::vector<uint8_t> bg_grids_tmp, bg_m_tmp, bg_v_tmp;

    bool has_app = false;
    std::vector<uint32_t> app_steps_tmp;
    std::vector<uint8_t> app_p_tmp, app_m_tmp, app_v_tmp;

    bool has_raw_geom = false;
    std::vector<uint8_t> raw_scales_tmp, raw_ops_tmp;

    bool has_poses_v1 = false;
    std::vector<SavedPoseRecord> poses_v1_tmp;
    bool has_poses_v2 = false;
    std::vector<SavedPoseRecordV2> poses_v2_tmp;

    auto find_view_in = [](std::vector<ColmapView>& views, size_t hint, int32_t id) -> ColmapView* {
        if (hint < views.size() && views[hint].id == id) return &views[hint];
        for (auto& v : views) {
            if (v.id == id) return &v;
        }
        return nullptr;
    };

    // Validate and stage ALL tagged optional sections before committing anything.
    uint64_t offset = expected_base;
    while (offset < total_size) {
        if (total_size - offset < 8u) return false;  // Truncated tag header.
        uint32_t tag_hdr[2] = {0u, 0u};
        f.read(reinterpret_cast<char*>(tag_hdr), sizeof(tag_hdr));
        if (!f) return false;
        offset += 8u;
        const uint32_t tag = tag_hdr[0];
        const uint32_t count = tag_hdr[1];
        const uint64_t rem = total_size - offset;

        if (tag == kTagBilaGrid) {
            constexpr uint64_t per_view = sizeof(uint32_t) + 3ull * 16u * 16u * 8u * 12u * sizeof(float);
            uint64_t payload = 0u;
            if (!checked_mul_u64(count, per_view, payload) || rem < payload) return false;
            if (bilagrid_views_ > 0u && count != bilagrid_views_) return false;
            if (count == bilagrid_views_ && bilagrid_views_ > 0u) {
                const size_t grid_bytes = static_cast<size_t>(bilagrid_views_) * 16u * 16u * 8u * 12u * sizeof(float);
                bg_steps_tmp.resize(bilagrid_views_);
                bg_grids_tmp.resize(grid_bytes);
                bg_m_tmp.resize(grid_bytes);
                bg_v_tmp.resize(grid_bytes);
                f.read(reinterpret_cast<char*>(bg_steps_tmp.data()),
                       static_cast<std::streamsize>(bilagrid_views_ * sizeof(uint32_t)));
                f.read(reinterpret_cast<char*>(bg_grids_tmp.data()), static_cast<std::streamsize>(grid_bytes));
                f.read(reinterpret_cast<char*>(bg_m_tmp.data()), static_cast<std::streamsize>(grid_bytes));
                f.read(reinterpret_cast<char*>(bg_v_tmp.data()), static_cast<std::streamsize>(grid_bytes));
                if (!f) return false;
                has_bg = true;
            } else {
                f.seekg(static_cast<std::streamoff>(payload), std::ios::cur);
                if (!f) return false;
            }
            offset += payload;
        } else if (tag == kTagAppear) {
            constexpr uint64_t per_view = sizeof(uint32_t) + 3ull * 12u * sizeof(float);
            uint64_t payload = 0u;
            if (!checked_mul_u64(count, per_view, payload) || rem < payload) return false;
            if (appearance_views_ > 0u && count != appearance_views_) return false;
            if (count == appearance_views_ && appearance_views_ > 0u) {
                const size_t app_bytes = static_cast<size_t>(appearance_views_) * 12u * sizeof(float);
                app_steps_tmp.resize(appearance_views_);
                app_p_tmp.resize(app_bytes);
                app_m_tmp.resize(app_bytes);
                app_v_tmp.resize(app_bytes);
                f.read(reinterpret_cast<char*>(app_steps_tmp.data()),
                       static_cast<std::streamsize>(appearance_views_ * sizeof(uint32_t)));
                f.read(reinterpret_cast<char*>(app_p_tmp.data()), static_cast<std::streamsize>(app_bytes));
                f.read(reinterpret_cast<char*>(app_m_tmp.data()), static_cast<std::streamsize>(app_bytes));
                f.read(reinterpret_cast<char*>(app_v_tmp.data()), static_cast<std::streamsize>(app_bytes));
                if (!f) return false;
                has_app = true;
            } else {
                f.seekg(static_cast<std::streamoff>(payload), std::ios::cur);
                if (!f) return false;
            }
            offset += payload;
        } else if (tag == kTagRawGeom) {
            constexpr uint64_t per_splat = 4ull * sizeof(float);
            uint64_t payload = 0u;
            if (!checked_mul_u64(count, per_splat, payload) || rem < payload) return false;
            if (count != P) return false;
            if (P > 0u) {
                if (!rast_.scales_raw_buf().valid() || rast_.scales_raw_buf().size_bytes() < p3 ||
                    !rast_.opacities_buf().valid() || rast_.opacities_buf().size_bytes() < p1) {
                    return false;
                }
                raw_scales_tmp.resize(p3);
                raw_ops_tmp.resize(p1);
                f.read(reinterpret_cast<char*>(raw_scales_tmp.data()), static_cast<std::streamsize>(p3));
                f.read(reinterpret_cast<char*>(raw_ops_tmp.data()), static_cast<std::streamsize>(p1));
                if (!f) return false;
                has_raw_geom = true;
            }
            offset += payload;
        } else if (tag == kTagPoses) {
            uint64_t payload = 0u;
            if (!checked_mul_u64(count, sizeof(SavedPoseRecord), payload) || rem < payload) return false;
            if (out_opt_poses_views && !out_opt_poses_views->empty()) {
                if (count != out_opt_poses_views->size()) return false;
                poses_v1_tmp.resize(count);
                f.read(reinterpret_cast<char*>(poses_v1_tmp.data()), static_cast<std::streamsize>(payload));
                if (!f) return false;
                for (size_t i = 0; i < poses_v1_tmp.size(); ++i) {
                    if (!find_view_in(*out_opt_poses_views, i, poses_v1_tmp[i].id)) return false;
                }
                has_poses_v1 = true;
            } else {
                f.seekg(static_cast<std::streamoff>(payload), std::ios::cur);
                if (!f) return false;
            }
            offset += payload;
        } else if (tag == kTagPosesV2) {
            uint64_t payload = 0u;
            if (!checked_mul_u64(count, sizeof(SavedPoseRecordV2), payload) || rem < payload) return false;
            if (out_opt_poses_views && !out_opt_poses_views->empty()) {
                if (count != out_opt_poses_views->size()) return false;
                poses_v2_tmp.resize(count);
                f.read(reinterpret_cast<char*>(poses_v2_tmp.data()), static_cast<std::streamsize>(payload));
                if (!f) return false;
                for (size_t i = 0; i < poses_v2_tmp.size(); ++i) {
                    if (!find_view_in(*out_opt_poses_views, i, poses_v2_tmp[i].id)) return false;
                }
                has_poses_v2 = true;
            } else {
                f.seekg(static_cast<std::streamoff>(payload), std::ios::cur);
                if (!f) return false;
            }
            offset += payload;
        } else if (tag == kTagSceneSig) {
            if (count != 1u || rem < sizeof(SavedSceneSig)) return false;
            SavedSceneSig sig{};
            f.read(reinterpret_cast<char*>(&sig), sizeof(sig));
            if (!f) return false;
            if (scene_views && !scene_views->empty()) {
                if (sig.num_views != static_cast<uint32_t>(scene_views->size()) ||
                    sig.hash != compute_scene_signature(*scene_views)) {
                    return false;
                }
            }
            offset += sizeof(SavedSceneSig);
        } else {
            return false;  // Reject unknown/corrupt trailing tag.
        }
    }
    if (offset != total_size) return false;

    // Commit phase: all sections validated and staged in memory.
    fp16_sh_moments_ = saved_fp16;
    reset_optimizer();
    step_ = hdr.step;

    size_t base_cursor = 0u;
    auto copy_base = [&](MetalBuffer& buf, size_t bytes) {
        if (bytes == 0u) return;
        std::memcpy(buf.data(), staged_base.data() + base_cursor, bytes);
        base_cursor += bytes;
    };
    copy_base(m_means3D_, p3);    copy_base(v_means3D_, p3);
    copy_base(m_scales_, p3);     copy_base(v_scales_, p3);
    copy_base(m_rotations_, p4);  copy_base(v_rotations_, p4);
    copy_base(m_opacities_, p1);  copy_base(v_opacities_, p1);
    copy_base(m_sh_dc_, p3);      copy_base(v_sh_dc_, p3);
    copy_base(m_sh_rest_, p45_m); copy_base(v_sh_rest_, p45_m);

    if (has_bg) {
        bilagrid_steps_ = std::move(bg_steps_tmp);
        std::memcpy(bilagrid_grids_.data(), bg_grids_tmp.data(), bg_grids_tmp.size());
        std::memcpy(bilagrid_m_.data(), bg_m_tmp.data(), bg_m_tmp.size());
        std::memcpy(bilagrid_v_.data(), bg_v_tmp.data(), bg_v_tmp.size());
    }
    if (has_app) {
        app_steps_ = std::move(app_steps_tmp);
        std::memcpy(app_params_.data(), app_p_tmp.data(), app_p_tmp.size());
        std::memcpy(app_m_.data(), app_m_tmp.data(), app_m_tmp.size());
        std::memcpy(app_v_.data(), app_v_tmp.data(), app_v_tmp.size());
    }
    if (has_raw_geom) {
        std::memcpy(rast_.scales_raw_buf().data(), raw_scales_tmp.data(), raw_scales_tmp.size());
        std::memcpy(rast_.opacities_buf().data(), raw_ops_tmp.data(), raw_ops_tmp.size());
    }
    if (has_poses_v1) {
        for (size_t i = 0; i < poses_v1_tmp.size(); ++i) {
            const auto& rec = poses_v1_tmp[i];
            ColmapView* dst = find_view_in(*out_opt_poses_views, i, rec.id);
            for (int k = 0; k < 3; ++k) dst->position[k] = rec.position[k];
            for (int k = 0; k < 9; ++k) dst->rotation[k] = rec.rotation[k];
            for (int k = 0; k < 16; ++k) dst->camera.viewmatrix[k] = rec.viewmatrix[k];
            for (int k = 0; k < 3; ++k) dst->camera.campos[k] = rec.campos[k];
        }
    }
    if (has_poses_v2) {
        for (size_t i = 0; i < poses_v2_tmp.size(); ++i) {
            const auto& rec = poses_v2_tmp[i];
            ColmapView* dst = find_view_in(*out_opt_poses_views, i, rec.id);
            for (int k = 0; k < 3; ++k) dst->position[k] = rec.position[k];
            for (int k = 0; k < 9; ++k) dst->rotation[k] = rec.rotation[k];
            for (int k = 0; k < 16; ++k) dst->camera.viewmatrix[k] = rec.viewmatrix[k];
            for (int k = 0; k < 3; ++k) dst->camera.campos[k] = rec.campos[k];
            if (std::isfinite(rec.cx_offset_frac)) dst->camera.cx_offset_frac = rec.cx_offset_frac;
            if (std::isfinite(rec.cy_offset_frac)) dst->camera.cy_offset_frac = rec.cy_offset_frac;
        }
    }

    if (out_compact_box_mult && std::isfinite(hdr.compact_box_mult) && hdr.compact_box_mult > 0.0f) {
        *out_compact_box_mult = hdr.compact_box_mult;
    }
    if (out_sh_degree) *out_sh_degree = std::min(3u, hdr.sh_degree);
    return true;
}

void MetalTrainer::export_splat(const std::string& path) const {
    flush_async();
    std::vector<float> sc_baked, op_baked;
    bake_3d_filter_for_export(rast_, sc_baked, op_baked);
    ExportGaussianData d{};
    d.count = rast_.gaussian_count();
    d.sh_degree = rast_.sh_degree();
    d.means3D = rast_.means3D_buf().data_as<float>();
    d.scales_raw = sc_baked.empty() ? rast_.scales_raw_buf().data_as<float>() : sc_baked.data();
    d.rotations = rast_.rotations_buf().data_as<float>();
    d.opacities = op_baked.empty() ? rast_.opacities_buf().data_as<float>() : op_baked.data();
    d.sh_dc = rast_.sh_dc_buf().data_as<float>();
    d.sh_rest_f = rast_.sh_rest_is_float() ? rast_.sh_rest_f_buf().data_as<float>() : nullptr;
    igs_metal::export_splat(path, d);
}

void MetalTrainer::export_spz(const std::string& path, uint8_t fractional_bits) const {
    flush_async();
    std::vector<float> sc_baked, op_baked;
    bake_3d_filter_for_export(rast_, sc_baked, op_baked);
    ExportGaussianData d{};
    d.count = rast_.gaussian_count();
    d.sh_degree = rast_.sh_degree();
    d.means3D = rast_.means3D_buf().data_as<float>();
    d.scales_raw = sc_baked.empty() ? rast_.scales_raw_buf().data_as<float>() : sc_baked.data();
    d.rotations = rast_.rotations_buf().data_as<float>();
    d.opacities = op_baked.empty() ? rast_.opacities_buf().data_as<float>() : op_baked.data();
    d.sh_dc = rast_.sh_dc_buf().data_as<float>();
    d.sh_rest_f = rast_.sh_rest_is_float() ? rast_.sh_rest_f_buf().data_as<float>() : nullptr;
    igs_metal::export_spz(path, d, fractional_bits);
}

void MetalTrainer::export_sog(const std::string& path, uint32_t sh_palette_size) const {
    flush_async();
    std::vector<float> sc_baked, op_baked;
    bake_3d_filter_for_export(rast_, sc_baked, op_baked);
    ExportGaussianData d{};
    d.count = rast_.gaussian_count();
    d.sh_degree = rast_.sh_degree();
    d.means3D = rast_.means3D_buf().data_as<float>();
    d.scales_raw = sc_baked.empty() ? rast_.scales_raw_buf().data_as<float>() : sc_baked.data();
    d.rotations = rast_.rotations_buf().data_as<float>();
    d.opacities = op_baked.empty() ? rast_.opacities_buf().data_as<float>() : op_baked.data();
    d.sh_dc = rast_.sh_dc_buf().data_as<float>();
    d.sh_rest_f = rast_.sh_rest_is_float() ? rast_.sh_rest_f_buf().data_as<float>() : nullptr;
    d.model = rast_.is_2dgs() ? "2dgs" : (rast_.filter_2d_var() > 0.0f ? "antialiased" : "");
    SogExportOptions opts{};
    opts.sh_palette_size = sh_palette_size;
    opts.gpu_ctx = &ctx_;
    igs_metal::export_sog(path, d, opts);
}

}  // namespace igs_metal
