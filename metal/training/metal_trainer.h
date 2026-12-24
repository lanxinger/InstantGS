#pragma once

#include <array>
#include <cstdint>
#include <string>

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
    uint32_t step() const { return step_; }

    // Runs fused L1 + 3x3 D-SSIM + L2 loss & gradient. Returns scalar loss.
    float compute_loss(
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        const LossConfig& cfg,
        MetalBuffer& dL_dpixels_out,
        double* out_ms = nullptr);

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

    // Writes the current trained Gaussians as a binary little-endian InstantGS PLY file.
    void export_ply(const std::string& path) const;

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
    double apply_adam_all(const AdamConfig& cfg, void* external_cmd_buf = nullptr);

    MetalContext& ctx_;
    MetalRasterizer& rast_;
    uint32_t step_ = 0;

    // Loss scratch buffers.
    MetalBuffer pred_chw_;
    MetalBuffer dL_dpixels_;
    MetalBuffer dm_mu1_;
    MetalBuffer dm_s11_;
    MetalBuffer dm_s12_;
    MetalBuffer loss_accum_;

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
};

}  // namespace igs_metal
