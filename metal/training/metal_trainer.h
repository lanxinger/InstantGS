#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

struct LossConfig {
    float lambda_l1 = 0.8f;
    float lambda_dssim = 0.2f;
    float lambda_l2 = 0.0f;
    float C1 = 0.01f * 0.01f;
    float C2 = 0.03f * 0.03f;
};

struct AdamConfig {
    float lr_xyz = 1.6e-3f;
    float lr_scales = 5.0e-3f;
    float lr_rotations = 1.0e-3f;
    float lr_opacities = 5.0e-2f;
    float lr_sh_dc = 2.5e-3f;
    float lr_sh_rest = 2.5e-3f / 20.0f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1.0e-15f;
    float scale_reg = 0.0f;
};

struct TrainStepResult {
    float loss = 0.0f;
    float psnr = 0.0f;
    double forward_ms = 0.0;
    double loss_ms = 0.0;
    double backward_render_ms = 0.0;
    double backward_preprocess_ms = 0.0;
    double adam_ms = 0.0;
    double total_ms = 0.0;
    uint32_t pairs = 0;
};

// Manages FP32 training state (gradients, Adam moments, loss scratch) on Apple Silicon unified memory.
class MetalTrainer {
public:
    MetalTrainer(MetalContext& ctx, MetalRasterizer& rasterizer);
    ~MetalTrainer() = default;

    // Allocates/zeros gradient and Adam moment buffers for the currently uploaded Gaussian count.
    void reset_optimizer();
    void resize_grad_buffers(uint32_t count);
    uint32_t step() const { return step_; }

    // Phase 4: FP16 scaled sh_rest Adam moments (halves sh_rest optimizer state memory).
    void set_fp16_sh_moments(bool enabled);
    bool fp16_sh_moments() const { return fp16_sh_moments_; }

    // Runs single-pass fused L1 + 3x3 D-SSIM + L2 loss, MSE, & gradient. Returns scalar loss.
    void encode_loss(
        void* encoder,
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        const LossConfig& cfg,
        MetalBuffer& dL_dpixels_out);

    float compute_loss(
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        const LossConfig& cfg,
        MetalBuffer& dL_dpixels_out,
        double* out_ms = nullptr);

    float last_mse() const { return loss_accum_.data_as<float>()[1]; }

    // Evaluates exact PSNR and standard 3DGS 11x11 Gaussian-window SSIM on GPU.
    void eval_psnr_ssim(
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        float& out_psnr,
        float& out_ssim);

    // Executes one complete forward -> loss -> backward -> Adam iteration.
    TrainStepResult train_step(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& target_chw,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        float scale_modifier = 1.0f,
        bool profile_stages = false);

    // Executes one mini-batch iteration supporting mixed per-view resolutions.
    template <typename StatsFn>
    TrainStepResult train_batch_step(
        const std::vector<CameraParams>& cams,
        const std::vector<const MetalBuffer*>& targets,
        const std::vector<uint32_t>& widths,
        const std::vector<uint32_t>& heights,
        const std::array<float, 3>& bg,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        StatsFn&& per_view_stats,
        float scale_modifier = 1.0f) {
        TrainStepResult out{};
        const uint32_t B = static_cast<uint32_t>(cams.size());
        if (B == 0u) return out;
        if (B == 1u) {
            const uint32_t vw = widths[0], vh = heights[0];
            RenderTimings ft{};
            rast_.forward_training_prepare(cams[0], vw, vh, scale_modifier, pred_chw_, &ft, false);
            void* cb = ctx_.begin_command_buffer();
            void* enc = ctx_.begin_compute_encoder(cb);
            rast_.encode_forward_training_render(enc, vw, vh, bg, pred_chw_, &ft);
            encode_loss(enc, pred_chw_, *targets[0], vw, vh, loss_cfg, dL_dpixels_);
            rast_.encode_backward_render(enc, vw, vh, bg, dL_dpixels_, projected_grads_);
            rast_.encode_backward_preprocess(enc, cams[0], vw, vh, scale_modifier, projected_grads_,
                                             grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_,
                                             grad_sh_dc_, grad_sh_rest_);
            MetalContext::end_compute_encoder(enc);
            const double fused_ms = MetalContext::commit_and_wait(cb);
            out.pairs = ft.total_pairs;
            out.loss = loss_accum_.data_as<float>()[0];
            {
                const float mse = loss_accum_.data_as<float>()[1];
                out.psnr = mse > 0.0f ? static_cast<float>(-10.0 * std::log10(static_cast<double>(mse))) : 99.0f;
            }
            out.forward_ms = ft.preprocess_ms + fused_ms;
            per_view_stats(0u, vw, vh);
            out.adam_ms = apply_adam_all(adam_cfg, nullptr);
            out.total_ms = out.forward_ms + out.adam_ms;
            return out;
        }
        return train_batch_multi(cams, targets, widths, heights, bg, loss_cfg, adam_cfg,
                                 [&](uint32_t v, uint32_t w, uint32_t h) { per_view_stats(v, w, h); },
                                 scale_modifier);
    }

    // Convenience uniform-resolution overload (keeps existing callers untouched).
    template <typename StatsFn>
    TrainStepResult train_batch_step(
        const std::vector<CameraParams>& cams,
        const std::vector<const MetalBuffer*>& targets,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        StatsFn&& per_view_stats,
        float scale_modifier = 1.0f) {
        std::vector<uint32_t> ws(cams.size(), width), hs(cams.size(), height);
        return train_batch_step(cams, targets, ws, hs, bg, loss_cfg, adam_cfg,
                                std::forward<StatsFn>(per_view_stats), scale_modifier);
    }

    TrainStepResult train_batch_multi(
        const std::vector<CameraParams>& cams,
        const std::vector<const MetalBuffer*>& targets,
        const std::vector<uint32_t>& widths,
        const std::vector<uint32_t>& heights,
        const std::array<float, 3>& bg,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        const std::function<void(uint32_t, uint32_t, uint32_t)>& per_view_stats,
        float scale_modifier = 1.0f);

    // Direct Adam moment buffer accessors (for compaction & Morton reorder).
    MetalBuffer& m_means3D_buf() { return m_means3D_; }
    MetalBuffer& v_means3D_buf() { return v_means3D_; }
    MetalBuffer& m_scales_buf() { return m_scales_; }
    MetalBuffer& v_scales_buf() { return v_scales_; }
    MetalBuffer& m_rotations_buf() { return m_rotations_; }
    MetalBuffer& v_rotations_buf() { return v_rotations_; }
    MetalBuffer& m_opacities_buf() { return m_opacities_; }
    MetalBuffer& v_opacities_buf() { return v_opacities_; }
    MetalBuffer& m_sh_dc_buf() { return m_sh_dc_; }
    MetalBuffer& v_sh_dc_buf() { return v_sh_dc_; }
    MetalBuffer& m_sh_rest_buf() { return m_sh_rest_; }
    MetalBuffer& v_sh_rest_buf() { return v_sh_rest_; }

    // Writes the current trained Gaussians as a binary little-endian InstantGS PLY file.
    void export_ply(const std::string& path) const;
    // Writes antimatter15 / web-viewer compatible .splat (32 bytes/Gaussian).
    void export_splat(const std::string& path) const;
    // Writes Niantic Scaniverse SPZ v2 gzip-compressed Gaussian Splat format.
    void export_spz(const std::string& path, uint8_t fractional_bits = 12) const;

    // Exposed gradient buffers for finite-difference verification.
    MetalBuffer& pred_buf() { return pred_chw_; }
    MetalBuffer& dL_dpixels_buf() { return dL_dpixels_; }
    MetalBuffer& projected_grads_buf() { return projected_grads_; }
    MetalBuffer& grad_means3D_buf() { return grad_means3D_; }
    MetalBuffer& grad_scales_buf() { return grad_scales_; }
    MetalBuffer& grad_rotations_buf() { return grad_rotations_; }
    MetalBuffer& grad_opacities_buf() { return grad_opacities_; }
    MetalBuffer& grad_sh_dc_buf() { return grad_sh_dc_; }
    MetalBuffer& grad_sh_rest_buf() { return grad_sh_rest_; }

private:
    void apply_adam_on_encoder(void* encoder, const AdamConfig& cfg);
    double apply_adam_all(const AdamConfig& cfg, void* external_cmd_buf = nullptr);

    MetalContext& ctx_;
    MetalRasterizer& rast_;
    uint32_t step_ = 0;
    bool fp16_sh_moments_ = true;

    // Loss scratch buffers.
    MetalBuffer pred_chw_;
    MetalBuffer dL_dpixels_;
    MetalBuffer loss_accum_;  // [0] = loss, [1] = mse

    // Gradient buffers.
    MetalBuffer projected_grads_;
    MetalBuffer grad_means3D_;
    MetalBuffer grad_scales_;
    MetalBuffer grad_rotations_;
    MetalBuffer grad_opacities_;
    MetalBuffer grad_sh_dc_;
    MetalBuffer grad_sh_rest_;

    // Adam moment buffers (m, v) for all 6 parameter groups.
    MetalBuffer m_means3D_, v_means3D_;
    MetalBuffer m_scales_, v_scales_;
    MetalBuffer m_rotations_, v_rotations_;
    MetalBuffer m_opacities_, v_opacities_;
    MetalBuffer m_sh_dc_, v_sh_dc_;
    MetalBuffer m_sh_rest_, v_sh_rest_;

    // Persistent multi-view batch gradient accumulators (avoids per-iter GPU allocations).
    MetalBuffer acc_xyz_, acc_sc_, acc_rot_, acc_op_, acc_dc_, acc_rest_;
};

}  // namespace igs_metal
