#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"

namespace igs_metal {

enum class DepthMode : uint32_t {
    Inv = 0,
    Metric = 1,
    Pearson = 2,
    PearsonDisp = 3,
};

struct DepthLossConfig {
    float lambda_depth = 0.0f;
    DepthMode mode = DepthMode::Inv;
    float min_depth = 0.05f;
};

struct LossConfig {
    float lambda_l1 = 0.8f;
    float lambda_dssim = 0.2f;
    float lambda_l2 = 0.0f;
    float C1 = 0.01f * 0.01f;
    float C2 = 0.03f * 0.03f;
    bool ssim_11x11 = false;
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
    float opacity_reg = 0.0f;
    float appearance_lr = 1.0e-3f;
    float appearance_reg = 1.0e-2f;
    float bilagrid_lr = 2.0e-3f;
    float bilagrid_tv = 1.0e-3f;
};

struct BatchOptions {
    const std::vector<const MetalBuffer*>* masks = nullptr;
    const std::vector<uint32_t>* valid_pixels = nullptr;
    const std::vector<uint32_t>* view_ids = nullptr;
    const std::vector<const MetalBuffer*>* depths = nullptr;
    DepthLossConfig depth_cfg{};
    float lambda_normal = 0.0f;
    float lambda_distort = 0.0f;
    float scale_modifier = 1.0f;
    std::function<void(void* encoder, uint32_t v_idx, uint32_t vw, uint32_t vh)> encode_step_stats;
    std::function<void(uint32_t v_idx, uint32_t vw, uint32_t vh)> post_view_stats;
    bool fuse_single_view = true;
    bool async_pipeline = false;
    bool compute_pose_grads = false;
    std::vector<std::array<float, 6>>* out_pose_grads = nullptr;
    std::vector<std::array<float, 2>>* out_pp_grads = nullptr;
    bool update_ema = false;
    float ema_decay = 0.98f;
    std::vector<ViewImageCache::Handle> pinned_handles;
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

// Manages FP32 training state (gradients, Adam moments, loss scratch, optional appearance) on unified memory.
class MetalTrainer {
public:
    MetalTrainer(MetalContext& ctx, MetalRasterizer& rasterizer);
    ~MetalTrainer();

    // Waits for any async-committed B=1 training step to finish and updates last loss/PSNR.
    void flush_async() const;
    float last_completed_loss() const { flush_async(); return last_completed_loss_; }
    float last_completed_psnr() const { flush_async(); return last_completed_psnr_; }
    const MetalBuffer* active_indirect_state() const { return active_indirect_state_; }

    // Allocates/zeros gradient and Adam moment buffers for the currently uploaded Gaussian count.
    void reset_optimizer();
    void resize_grad_buffers(uint32_t count);
    void release_batch_accumulators();
    uint32_t step() const { return step_; }

    // Phase 4: FP16 scaled sh_rest Adam moments (halves sh_rest optimizer state memory).
    void set_fp16_sh_moments(bool enabled);
    bool fp16_sh_moments() const { return fp16_sh_moments_; }

    // Wave 17: Final-quarter EMA averaging of log-scales & opacity logits.
    void reset_ema();
    void update_ema_scales_opacity(float decay);
    void apply_ema_scales_opacity();
    bool ema_initialized() const { return ema_initialized_; }

    // Wave 14: Optimizer state checkpointing for seamless --resume continuity.
    // Persists Adam moments, step, raw unbaked scales/opacities (avoids 3D Mip double-bake),
    // optional BilaGrid/appearance state, and optional refined camera poses.
    void save_optimizer_state(
        const std::string& path,
        const std::vector<ColmapView>* opt_poses_views = nullptr,
        const std::vector<ColmapView>* scene_views = nullptr) const;
    bool load_optimizer_state(
        const std::string& path,
        float* out_compact_box_mult = nullptr,
        uint32_t* out_sh_degree = nullptr,
        std::vector<ColmapView>* out_opt_poses_views = nullptr,
        const std::vector<ColmapView>* scene_views = nullptr);

    // Wave 5: Per-camera 3x4 affine color compensation.
    void init_appearance(uint32_t num_views);
    bool appearance_enabled() const { return appearance_views_ > 0u; }
    uint32_t appearance_view_count() const { return appearance_views_; }
    const MetalBuffer& appearance_params_buf() const { return app_params_; }
    void set_appearance_params(uint32_t view_idx, const float params[12]);
    void get_appearance_params(uint32_t view_idx, float out_params[12]) const;
    void apply_appearance_forward(
        const MetalBuffer& pred_raw_chw,
        uint32_t view_idx,
        uint32_t width, uint32_t height,
        MetalBuffer& pred_app_out);
    void apply_appearance_backward(
        const MetalBuffer& pred_raw_chw,
        const MetalBuffer& dL_dapp_chw,
        uint32_t view_idx,
        uint32_t width, uint32_t height,
        MetalBuffer& dL_draw_out,
        float out_grad_params[12]);

    // Wave 8: Per-camera 3D bilateral grid (16x16x8x12 affine color compensation).
    void init_bilagrid(uint32_t num_views);
    bool bilagrid_enabled() const { return bilagrid_views_ > 0u; }
    uint32_t bilagrid_view_count() const { return bilagrid_views_; }
    MetalBuffer& bilagrid_buf() { return bilagrid_grids_; }
    const MetalBuffer& bilagrid_buf() const { return bilagrid_grids_; }
    void apply_bilagrid_forward(
        const MetalBuffer& pred_raw_chw,
        uint32_t view_idx,
        uint32_t width, uint32_t height,
        MetalBuffer& pred_out);
    void apply_bilagrid_backward(
        const MetalBuffer& pred_raw_chw,
        const MetalBuffer& dL_dout_chw,
        uint32_t view_idx,
        uint32_t width, uint32_t height,
        float tv_weight,
        MetalBuffer& dL_draw_out,
        MetalBuffer& grid_grad_out);

    // Wave 8: Depth-normal consistency loss.
    void encode_normal_consistency_loss(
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
        const MetalBuffer* mask_u8 = nullptr);

    float compute_normal_consistency_loss(
        const MetalBuffer& rendered_normal,
        const MetalBuffer& rendered_depth,
        const MetalBuffer& final_T,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float lambda_normal,
        MetalBuffer& dL_dnormal_out,
        MetalBuffer& dL_ddepth_out,
        const MetalBuffer* mask_u8 = nullptr);

    // Runs single-pass fused L1 + 3x3 D-SSIM + L2 loss, MSE, & gradient (optional binary mask).
    void encode_loss(
        void* encoder,
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        const LossConfig& cfg,
        MetalBuffer& dL_dpixels_out,
        const MetalBuffer* mask_u8 = nullptr,
        uint32_t valid_pixels = 0u);

    float compute_loss(
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        const LossConfig& cfg,
        MetalBuffer& dL_dpixels_out,
        double* out_ms = nullptr,
        const MetalBuffer* mask_u8 = nullptr,
        uint32_t valid_pixels = 0u);

    float last_mse() const { flush_async(); return loss_accum_.data_as<float>()[1]; }

    // Wave 6: Depth supervision losses (inv, metric, pearson, pearson_disp).
    void encode_depth_loss(
        void* encoder,
        const MetalBuffer& pred_depth,
        const MetalBuffer& gt_depth,
        const MetalBuffer& final_T,
        uint32_t width, uint32_t height,
        const DepthLossConfig& cfg,
        MetalBuffer& dL_ddepth_out,
        const MetalBuffer* mask_u8 = nullptr);

    float compute_depth_loss(
        const MetalBuffer& pred_depth,
        const MetalBuffer& gt_depth,
        const MetalBuffer& final_T,
        uint32_t width, uint32_t height,
        const DepthLossConfig& cfg,
        MetalBuffer& dL_ddepth_out,
        const MetalBuffer* mask_u8 = nullptr);

    // Evaluates exact PSNR and standard 3DGS 11x11 Gaussian-window SSIM on GPU (optional mask).
    void eval_psnr_ssim(
        const MetalBuffer& pred_chw,
        const MetalBuffer& target_chw,
        uint32_t width, uint32_t height,
        float& out_psnr,
        float& out_ssim,
        const MetalBuffer* mask_u8 = nullptr,
        uint32_t valid_pixels = 0u);

    // Executes one complete forward -> loss -> backward -> Adam iteration.
    TrainStepResult train_step(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& target_chw,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        float scale_modifier = 1.0f,
        bool profile_stages = false,
        const MetalBuffer* mask_u8 = nullptr,
        uint32_t valid_pixels = 0u);

    // Wave 5 extended mini-batch step supporting masks, appearance, and single-encoder B==1 fusion.
    TrainStepResult train_batch_step_ex(
        const std::vector<CameraParams>& cams,
        const std::vector<const MetalBuffer*>& targets,
        const std::vector<uint32_t>& widths,
        const std::vector<uint32_t>& heights,
        const std::array<float, 3>& bg,
        const LossConfig& loss_cfg,
        const AdamConfig& adam_cfg,
        const BatchOptions& opts);

    // Convenience wrappers preserving existing callers untouched.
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
        BatchOptions opts{};
        opts.scale_modifier = scale_modifier;
        opts.post_view_stats = [&](uint32_t v, uint32_t w, uint32_t h) { per_view_stats(v, w, h); };
        opts.fuse_single_view = false;
        return train_batch_step_ex(cams, targets, widths, heights, bg, loss_cfg, adam_cfg, opts);
    }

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

    void export_ply(const std::string& path) const;
    void export_splat(const std::string& path) const;
    void export_spz(const std::string& path, uint8_t fractional_bits = 12) const;
    void export_sog(const std::string& path, uint32_t sh_palette_size = 0) const;

    MetalBuffer& pred_buf() { return pred_chw_; }
    MetalBuffer& pred_depth_buf() { return pred_depth_; }
    MetalBuffer& dL_dpixels_buf() { return dL_dpixels_; }
    MetalBuffer& dL_ddepth_buf() { return dL_ddepth_; }
    MetalBuffer& grad_depth_proj_buf() { return grad_depth_proj_; }
    MetalBuffer& projected_grads_buf() { return projected_grads_; }
    MetalBuffer& grad_means3D_buf() { return grad_means3D_; }
    MetalBuffer& grad_scales_buf() { return grad_scales_; }
    MetalBuffer& grad_rotations_buf() { return grad_rotations_; }
    MetalBuffer& grad_opacities_buf() { return grad_opacities_; }
    MetalBuffer& grad_sh_dc_buf() { return grad_sh_dc_; }
    MetalBuffer& grad_sh_rest_buf() { return grad_sh_rest_; }

private:
    struct PendingIndirectStep {
        bool valid = false;
        CameraParams cam{};
        const MetalBuffer* target = nullptr;
        const MetalBuffer* mask = nullptr;
        const MetalBuffer* depth = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t valid_pixels = 0;
        std::array<float, 3> bg{};
        LossConfig loss_cfg{};
        AdamConfig adam_cfg{};
        DepthLossConfig depth_cfg{};
        float scale_modifier = 1.0f;
        float compact_box_mult = 0.25f;
        bool use_app = false;
        bool use_bilagrid = false;
        bool use_depth = false;
        bool use_normal = false;
        bool use_distort = false;
        bool update_ema = false;
        float ema_decay = 0.98f;
        float lambda_normal = 0.0f;
        float lambda_distort = 0.0f;
        uint32_t view_id = 0;
        std::function<void(void* encoder, uint32_t v_idx, uint32_t vw, uint32_t vh)> encode_step_stats;
    };

    void flush_async_impl(bool allow_replay) const;
    uint32_t replay_indirect_b1_sync(const PendingIndirectStep& st, double& out_ms);

    void encode_bilagrid_forward(void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
                                 const MetalBuffer& pred_raw, MetalBuffer& pred_out);
    void encode_bilagrid_backward(void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
                                  float tv_weight, const MetalBuffer& pred_raw, const MetalBuffer& dL_dout,
                                  MetalBuffer& dL_draw);
    void encode_bilagrid_adam(void* encoder, uint32_t view_idx, const AdamConfig& cfg,
                              const MetalBuffer* indirect_state = nullptr, bool barrier_before = true);

    void encode_appearance_forward(void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
                                   const MetalBuffer& pred_raw, MetalBuffer& pred_app);
    void encode_appearance_backward(void* encoder, uint32_t view_idx, uint32_t width, uint32_t height,
                                    const MetalBuffer& pred_raw, const MetalBuffer& dL_dapp,
                                    MetalBuffer& dL_draw);
    void encode_appearance_adam(void* encoder, uint32_t view_idx, const AdamConfig& cfg,
                                const MetalBuffer* indirect_state = nullptr, bool barrier_before = true);
    void apply_adam_on_encoder(void* encoder, const AdamConfig& cfg,
                               const MetalBuffer* indirect_state = nullptr, bool barrier_before = true);
    void encode_ema_update(void* encoder, float decay,
                           const MetalBuffer* indirect_state = nullptr,
                           bool barrier_before = false);
    double apply_adam_all(const AdamConfig& cfg, void* external_cmd_buf = nullptr);

    MetalContext& ctx_;
    MetalRasterizer& rast_;
    // Wave 6/7: Step counter (mutable only to roll back Adam step on rare indirect overflow).
    mutable uint32_t step_ = 0;
    bool fp16_sh_moments_ = true;

    MetalBuffer pred_chw_;
    MetalBuffer pred_depth_;
    MetalBuffer pred_app_chw_;
    MetalBuffer dL_dpixels_;
    MetalBuffer dL_ddepth_;
    MetalBuffer grad_depth_proj_;
    MetalBuffer depth_stats_buf_;
    MetalBuffer dummy_mask_buf_;
    MetalBuffer dL_dapp_;
    MetalBuffer ssim_dm_;
    MetalBuffer loss_accum_;  // [0] = loss, [1] = mse

    MetalBuffer projected_grads_;
    MetalBuffer grad_means3D_;
    MetalBuffer grad_scales_;
    MetalBuffer grad_rotations_;
    MetalBuffer grad_opacities_;
    MetalBuffer grad_sh_dc_;
    MetalBuffer grad_sh_rest_;

    MetalBuffer m_means3D_, v_means3D_;
    MetalBuffer m_scales_, v_scales_;
    MetalBuffer m_rotations_, v_rotations_;
    MetalBuffer m_opacities_, v_opacities_;
    MetalBuffer m_sh_dc_, v_sh_dc_;
    MetalBuffer m_sh_rest_, v_sh_rest_;

    MetalBuffer acc_xyz_, acc_sc_, acc_rot_, acc_op_, acc_dc_, acc_rest_;

    // Wave 5: per-camera 3x4 affine appearance state.
    uint32_t appearance_views_ = 0;
    MetalBuffer app_params_;
    MetalBuffer app_m_;
    MetalBuffer app_v_;
    MetalBuffer app_grad_;
    mutable std::vector<uint32_t> app_steps_;

    // Wave 8: per-camera bilateral grid & normal consistency state.
    uint32_t bilagrid_views_ = 0;
    MetalBuffer bilagrid_grids_;
    MetalBuffer bilagrid_m_;
    MetalBuffer bilagrid_v_;
    MetalBuffer bilagrid_grad_;
    mutable std::vector<uint32_t> bilagrid_steps_;
    MetalBuffer pred_normal_;
    MetalBuffer dL_dnormal_;
    MetalBuffer grad_normal_proj_;
    MetalBuffer normal_valid_count_;
    MetalBuffer grad_cam_pose_;
    MetalBuffer ema_scales_opacity_;
    bool ema_initialized_ = false;
    uint32_t ema_count_ = 0;

    // Wave 6/7: async B=1 in-flight command buffer state.
    mutable void* pending_cb2_ = nullptr;
    mutable bool pending_was_indirect_ = false;
    mutable uint32_t pending_app_view_ = 0xFFFFFFFFu;
    mutable uint32_t pending_bg_view_ = 0xFFFFFFFFu;
    mutable PendingIndirectStep pending_retry_{};
    mutable const MetalBuffer* active_indirect_state_ = nullptr;
    mutable std::vector<ViewImageCache::Handle> pending_handles_;
    mutable float last_completed_loss_ = 0.0f;
    mutable float last_completed_psnr_ = 0.0f;
    mutable double last_completed_cb2_ms_ = 0.0;
};

}  // namespace igs_metal
