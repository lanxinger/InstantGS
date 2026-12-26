#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace igs_metal {

enum class QualityPreset : uint32_t {
    Auto = 0,
    Fast = 1,
    Quality = 2,
};

struct ScheduleOverrides {
    bool densify_until_explicit = false;
    bool compact_box_mult_explicit = false;
    bool no_anneal_cbm = false;
    bool opacity_reg_explicit = false;
    bool mip_explicit = false;
    bool bg_noise_explicit = false;
    bool ssim_explicit = false;
};

// Mirrors arguments/__init__.py defaults for InstantGS Apple Silicon training.
struct TrainConfig {
    uint32_t iterations = 1000;
    std::array<uint32_t, 3> sh_degree_iterations = {150, 350, 550};
    uint32_t max_sh_degree = 3;

    // Wave 13: Quality preset, 11x11 Gaussian D-SSIM, background noise & tail annealing.
    QualityPreset quality_preset = QualityPreset::Auto;
    bool use_ssim_11x11 = true;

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
    float mip_freeze_fraction = 0.90f;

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
    float gravity_reg = 0.0f;        // Wave 19: SO(3) gravity prior weight when gravity is present

    // Wave 17: Gossamer-inspired quality & calibration upgrades.
    bool opt_pp = false;             // Per-camera principal point (cx, cy) refinement
    float pp_lr_init = 0.25f;        // px/step at start
    float pp_lr_final = 0.01f;       // px/step at end
    bool ema_final = false;          // Final-quarter EMA averaging of log-scales & opacity logits
    float ema_decay = 0.98f;
    float ema_start_fraction = 0.75f;
    bool color_match = false;        // Linear-light IRLS exposure & WB pre-pass
    // Wave 23: Visual-hull floater culling & iOS EXIF exposure compensation.
    bool visual_hull_cull = false;
    uint32_t visual_hull_every = 500;
    float visual_hull_ratio = 0.25f;
    float visual_hull_margin_px = 4.0f;
    bool exif_exposure = false;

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

    // Wave 13: Brush-style refinement upgrades.
    float split_screen_extent_threshold = 0.0f;
    bool mass_conserving_split = false;
    bool replace_dead_splats = false;
    bool continuous_opacity_decay = false;
    float max_growth_ratio_per_step = 0.0f;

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
    float compact_box_mult_final = 0.25f;
    float compact_box_anneal_start = 0.80f;
    float compact_box_anneal_end = 0.95f;
    float bg_noise = 0.0f;
    float pcd_init_opacity = 0.2f;
    uint32_t max_gaussians = 2000000;
    bool white_background = false;
    uint32_t batch_size = 1;
};

inline bool effective_quality_mode(const TrainConfig& cfg) {
    if (cfg.quality_preset == QualityPreset::Quality) return true;
    if (cfg.quality_preset == QualityPreset::Fast) return false;
    return cfg.iterations >= 2500u;
}

inline void apply_training_schedule(TrainConfig& cfg, const ScheduleOverrides& ov = {}) {
    const uint32_t iters = std::max(1u, cfg.iterations);
    const bool quality = effective_quality_mode(cfg);

    if (!quality) {
        if (!ov.densify_until_explicit) {
            cfg.densify_until_iter = std::min(700u, (iters * 7u) / 10u);
        }
        if (ov.compact_box_mult_explicit || ov.no_anneal_cbm) {
            cfg.compact_box_mult_final = cfg.compact_box_mult;
        } else if (iters >= 2000u && cfg.quality_preset != QualityPreset::Fast) {
            cfg.compact_box_mult_final = 1.0f;
        } else {
            cfg.compact_box_mult_final = cfg.compact_box_mult;
        }
        return;
    }

    // Quality profile: calmer Brush-inspired Adam defaults & scaled schedule.
    cfg.adam_beta1 = 0.9f;
    cfg.adam_beta2 = 0.999f;
    cfg.adam_eps = 1.0e-8f;
    cfg.position_lr_init = 1.6e-4f;
    cfg.position_lr_final = 1.6e-6f;
    cfg.scaling_lr_init = 0.005f;
    cfg.scaling_lr_final = 0.002f;
    cfg.rotation_lr_init = 0.002f;
    cfg.rotation_lr_final = 0.001f;
    cfg.opacity_lr = 0.025f;
    cfg.feature_lr = 0.0025f;
    cfg.feature_rest_lr = 0.00025f;

    cfg.densify_from_iter = std::clamp(iters / 20u, 100u, 500u);
    if (!ov.densify_until_explicit) {
        cfg.densify_until_iter = std::min((iters * 6u) / 10u, 15000u);
    }
    cfg.densification_interval = (iters > 8000u) ? 200u : ((iters >= 5000u) ? 100u : 60u);
    cfg.structure_densification_interval = (iters > 8000u)
        ? std::max(500u, ((cfg.densify_until_iter / 9u) / 100u) * 100u)
        : ((iters >= 5000u) ? 500u : 300u);
    cfg.freq_stats_interval = (iters > 8000u) ? 100u : ((iters >= 5000u) ? 50u : 25u);

    const uint32_t sh_step = std::clamp(iters / 8u, 250u, 1000u);
    cfg.sh_degree_iterations = {sh_step, sh_step * 2u, sh_step * 3u};

    const uint32_t p0 = (iters * 35u) / 100u;
    const uint32_t p1 = (iters * 55u) / 100u;
    const uint32_t p2_cap = (iters > 300u) ? (iters - 200u) : iters;
    const uint32_t p2 = std::min(cfg.densify_until_iter + std::max(100u, iters / 20u), p2_cap);
    std::vector<uint32_t> prunes;
    for (uint32_t p : {p0, p1, p2}) {
        if (p > cfg.densify_from_iter && p < iters &&
            (prunes.empty() || prunes.back() != p)) {
            prunes.push_back(p);
        }
    }
    std::sort(prunes.begin(), prunes.end());
    prunes.erase(std::unique(prunes.begin(), prunes.end()), prunes.end());
    cfg.prune_iterations = std::move(prunes);

    cfg.opacity_reset_after_structure_densify = 0u;
    cfg.continuous_opacity_decay = true;
    cfg.max_growth_ratio_per_step = (iters > 8000u) ? 0.25f : 0.35f;
    cfg.prune_min_opacity = 0.01f;
    if (!ov.opacity_reg_explicit && !cfg.use_mcmc) {
        cfg.lambda_opacity_reg = 0.08f;
    }

    if (!ov.mip_explicit) {
        cfg.use_mip_splatting = true;
    }
    cfg.mass_conserving_split = true;
    cfg.densify_child_shrink = 0.70710678f;
    cfg.densify_child_offset = 0.5f;
    cfg.replace_dead_splats = true;
    cfg.split_screen_extent_threshold = 0.5f;

    if (!ov.bg_noise_explicit) {
        cfg.bg_noise = 0.05f;
    }
    if (ov.compact_box_mult_explicit || ov.no_anneal_cbm) {
        cfg.compact_box_mult_final = cfg.compact_box_mult;
    } else {
        cfg.compact_box_mult_final = 1.0f;
    }
}

inline float compact_box_mult_at_iter(uint32_t iter, const TrainConfig& cfg) {
    if (cfg.compact_box_mult_final == cfg.compact_box_mult) return cfg.compact_box_mult;
    const float t = std::clamp(float(iter) / float(std::max(1u, cfg.iterations)), 0.0f, 1.0f);
    if (t <= cfg.compact_box_anneal_start) return cfg.compact_box_mult;
    if (t >= cfg.compact_box_anneal_end) return cfg.compact_box_mult_final;
    const float span = std::max(1.0e-5f, cfg.compact_box_anneal_end - cfg.compact_box_anneal_start);
    const float u = (t - cfg.compact_box_anneal_start) / span;
    return cfg.compact_box_mult + (cfg.compact_box_mult_final - cfg.compact_box_mult) * u;
}

inline void progressive_mip_ends(uint32_t iterations, uint32_t& quarter_end, uint32_t& half_end) {
    quarter_end = std::min((iterations * 4u) / 10u, 600u);
    half_end = std::min((iterations * 6u) / 10u, 1200u);
}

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
