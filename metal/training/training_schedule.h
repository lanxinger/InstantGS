#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace igs_metal {

// Mirrors arguments/__init__.py defaults for InstantGS Apple Silicon training.
struct TrainConfig {
    uint32_t iterations = 1000;
    std::array<uint32_t, 3> sh_degree_iterations = {150, 350, 550};
    uint32_t max_sh_degree = 3;

    // Learning rates (position, scaling, rotation use exponential decay).
    float position_lr_init = 0.00016f;
    float position_lr_final = 5.0e-6f;
    float feature_lr = 0.0025f;
    float feature_rest_lr = 0.00065f;
    float opacity_lr = 0.05f;
    float scaling_lr_init = 0.04f;
    float scaling_lr_final = 0.01f;
    float rotation_lr_init = 0.004f;
    float rotation_lr_final = 0.002f;

    // Adam.
    float adam_beta1 = 0.6f;
    float adam_beta2 = 0.9985f;
    float adam_eps = 1.0e-8f;
    float lambda_scale_reg = 1.0e-7f;

    // Loss & regularization.
    float lambda_l1 = 0.8f;
    float lambda_dssim = 0.2f;
    float lambda_l2 = 0.0f;
    float lambda_opacity_reg = 0.0f;

    // Optional per-camera affine appearance compensation.
    bool use_appearance = false;
    float appearance_lr = 1.0e-3f;
    float appearance_reg = 1.0e-2f;

    // Wave 6: Mip-Splatting anti-aliasing, depth supervision, and async GPU pipelining.
    bool use_mip_splatting = false;
    float mip_3d_filter_size = 0.2f;
    float filter_2d_var = 0.1f;

    float lambda_depth = 0.0f;
    float depth_decay = 0.1f;   // final weight = lambda_depth * depth_decay
    uint32_t depth_mode = 0u;   // 0=inv, 1=metric, 2=pearson, 3=pearson_disp
    float depth_min = 0.05f;

    bool async_pipeline = true;

    // Wave 8: Bilateral grid, 2DGS & depth-normal consistency.
    bool use_bilagrid = false;
    float bilagrid_lr = 2.0e-3f;
    float bilagrid_tv = 1.0e-3f;
    bool use_2dgs = false;
    float lambda_normal = 0.0f;
    uint32_t normal_from_iter = 300;
    float lambda_distort = 0.0f;
    uint32_t distort_from_iter = 300;

    // Wave 9: 3DGS-MCMC budget-controlled relocation & noise injection.
    bool use_mcmc = false;
    uint32_t mcmc_cap = 500000;
    float mcmc_noise_lr = 5.0e3f;
    float mcmc_min_opacity = 0.005f;
    uint32_t mcmc_interval = 50;
    float mcmc_grad_weight = 1.0f;

    // Wave 12: Joint camera SE(3) pose refinement (--opt_poses).
    bool opt_poses = false;
    float pose_lr_init = 1.0e-4f;
    float pose_lr_final = 1.0e-6f;
    uint32_t pose_from_iter = 100;
    float pose_reg = 1.0e-4f;

    // Densification & pruning.
    uint32_t densify_from_iter = 60;
    uint32_t densify_until_iter = 700;
    uint32_t densification_interval = 40;
    uint32_t structure_densification_interval = 200;
    uint32_t opacity_reset_after_structure_densify = 50;
    float opacity_reset_decay = 0.9f;

    float densify_grad_abs_threshold = 0.0005f;
    float densify_grad_consistency_mult = 1.5f;
    float densify_prune_min_opacity = 0.005f;
    float densify_child_shrink = 0.45f;
    float densify_child_offset = 1.0f;
    float densify_child_opacity_scale = 0.8f;

    float structure_grad_threshold = 0.0002f;
    float structure_grad_abs_threshold = 0.0002f;
    float percent_dense = 0.001f;
    float importance_score_threshold = 0.5f;
    float split_ratio_threshold = 0.8f;
    float split_ratio_grad_threshold = 1.0e-5f;
    float structure_child_scale_power = 1.0f;
    float structure_child_opacity_scale = 1.0f;

    float prune_ratio_threshold = 0.8f;
    float prune_min_opacity = 0.05f;
    float prune_max_scale = 0.0f;
    std::vector<uint32_t> prune_iterations = {500, 750};

    // Frequency stats.
    uint32_t freq_stats_interval = 20;
    float freq_opacity_threshold = 0.4f;
    float freq_grad_threshold = 0.0f;
    float eta_high_threshold = 0.75f;
    float eta_low_threshold = 0.1f;

    // Scene settings.
    float compact_box_mult = 0.25f;
    float pcd_init_opacity = 0.2f;
    uint32_t max_gaussians = 2000000;
    bool white_background = false;
    uint32_t batch_size = 1;
};

inline float exp_lr_decay(uint32_t step, uint32_t max_steps, float lr_init, float lr_final) {
    if (lr_init <= 0.0f || lr_final <= 0.0f || max_steps == 0u) return lr_init;
    const float t = std::clamp(static_cast<float>(step) / static_cast<float>(max_steps), 0.0f, 1.0f);
    return std::exp(std::log(lr_init) * (1.0f - t) + std::log(lr_final) * t);
}

inline uint32_t sh_degree_at_iter(uint32_t iter, const TrainConfig& cfg) {
    uint32_t deg = 0u;
    for (uint32_t d = 0; d < 3u && d < cfg.max_sh_degree; ++d) {
        if (iter >= cfg.sh_degree_iterations[d]) deg = d + 1u;
    }
    return deg;
}

}  // namespace igs_metal
