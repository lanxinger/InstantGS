#include "metal/training/live_train_session.h"
#include "metal/training/metal_knn.h"
#include "metal/training/metal_structure_tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace igs_metal {
namespace {
constexpr float kShC0 = 0.28209479177387814f;
}  // namespace

LiveTrainSession::LiveTrainSession(
    MetalContext& ctx,
    MetalRasterizer& rast,
    ColmapScene&& scene,
    const TrainConfig& cfg,
    bool progressive,
    bool fp16_sh_moments,
    bool eval_split,
    bool batch_size_explicit)
    : ctx_(ctx),
      rast_(rast),
      scene_(std::move(scene)),
      cfg_(cfg),
      progressive_(progressive),
      eval_split_(eval_split),
      batch_size_explicit_(batch_size_explicit),
      rng_(42),
      view_dist_(0, scene_.train_views.empty() ? 0 : scene_.train_views.size() - 1) {
    const uint32_t init_P = static_cast<uint32_t>(scene_.points_xyz.size() / 3u);
    if (init_P == 0u || scene_.train_views.empty()) {
        throw std::runtime_error("COLMAP scene must have at least 1 SfM point and 1 training view");
    }

    // Initialize Gaussian scales from GPU 3-NN distances.
    std::vector<float> dist2;
    compute_knn3_mean_dist2(ctx_, rast_, scene_.points_xyz.data(), init_P, dist2);

    std::vector<float> scales(3u * init_P), rots(4u * init_P, 0.0f), ops(init_P),
                       dc(3u * init_P), rest(45u * init_P, 0.0f);
    const float init_logit = std::log(cfg_.pcd_init_opacity / (1.0f - cfg_.pcd_init_opacity));
    for (uint32_t i = 0; i < init_P; ++i) {
        const float log_s = std::log(std::sqrt(std::max(dist2[i], 1.0e-7f)));
        scales[3u * i + 0u] = log_s;
        scales[3u * i + 1u] = log_s;
        scales[3u * i + 2u] = log_s;
        rots[4u * i + 0u] = 1.0f;
        ops[i] = init_logit;
        dc[3u * i + 0u] = (scene_.points_rgb[3u * i + 0u] - 0.5f) / kShC0;
        dc[3u * i + 1u] = (scene_.points_rgb[3u * i + 1u] - 0.5f) / kShC0;
        dc[3u * i + 2u] = (scene_.points_rgb[3u * i + 2u] - 0.5f) / kShC0;
    }

    GaussianScene gs{};
    gs.count = init_P;
    gs.sh_degree = 0u;
    gs.compact_box_mult = cfg_.compact_box_mult;
    gs.means3D = scene_.points_xyz.data();
    gs.scales_raw = scales.data();
    gs.rotations = rots.data();
    gs.opacities = ops.data();
    gs.sh_dc = dc.data();
    gs.sh_rest_f = rest.data();
    rast_.upload_gaussians(gs);

    trainer_ = std::make_unique<MetalTrainer>(ctx_, rast_);
    trainer_->set_fp16_sh_moments(fp16_sh_moments);
    density_ = std::make_unique<DensityManager>(ctx_, rast_, *trainer_);

    bg_ = cfg_.white_background ? std::array<float, 3>{1, 1, 1} : std::array<float, 3>{0, 0, 0};
    loss_cfg_ = LossConfig{cfg_.lambda_l1, cfg_.lambda_dssim, cfg_.lambda_l2, 1e-4f, 9e-4f};
}

void LiveTrainSession::ensure_st_level(int lvl) {
    if (!st_maps_[lvl].empty()) return;
    st_maps_[lvl].resize(scene_.train_views.size());
    for (size_t i = 0; i < scene_.train_views.size(); ++i) {
        const auto& v = scene_.train_views[i];
        const auto& img = (lvl == 0) ? v.image_chw : (lvl == 1) ? v.image_chw_half : v.image_chw_quarter;
        const uint32_t vw = (lvl == 0) ? v.width : (lvl == 1) ? v.width_half : v.width_quarter;
        const uint32_t vh = (lvl == 0) ? v.height : (lvl == 1) ? v.height_half : v.height_quarter;
        compute_structure_tensor_map(ctx_, img, vw, vh, st_maps_[lvl][i]);
    }
}

bool LiveTrainSession::step(uint32_t num_steps) {
    if (iter_ >= cfg_.iterations) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t quarter_end = cfg_.iterations * 4u / 10u;
    const uint32_t half_end = cfg_.iterations * 6u / 10u;

    for (uint32_t s = 0; s < num_steps && iter_ < cfg_.iterations; ++s) {
        const uint32_t iter = ++iter_;
        rast_.set_sh_degree(sh_degree_at_iter(iter, cfg_));

        int lvl = 0;
        uint32_t B = cfg_.batch_size;
        if (progressive_) {
            if (iter <= quarter_end) {
                lvl = 2;
                if (!batch_size_explicit_) B = 4u;
            } else if (iter <= half_end) {
                lvl = 1;
                if (!batch_size_explicit_) B = 2u;
            } else {
                lvl = 0;
                if (!batch_size_explicit_) B = 1u;
            }
        }
        B = std::min<uint32_t>(B, static_cast<uint32_t>(scene_.train_views.size()));
        last_lvl_ = lvl;
        last_bs_ = B;
        if (progressive_ && lvl < 2 && !st_maps_[2].empty()) {
            st_maps_[2].clear(); st_maps_[2].shrink_to_fit();
        }
        if (progressive_ && lvl < 1 && !st_maps_[1].empty()) {
            st_maps_[1].clear(); st_maps_[1].shrink_to_fit();
        }
        if (iter > cfg_.densify_until_iter) {
            for (auto& st : st_maps_) {
                if (!st.empty()) { st.clear(); st.shrink_to_fit(); }
            }
        }

        AdamConfig ac{};
        ac.lr_xyz = exp_lr_decay(iter, cfg_.iterations, cfg_.position_lr_init, cfg_.position_lr_final)
                  * static_cast<float>(scene_.cameras_extent);
        ac.lr_scales = exp_lr_decay(iter, cfg_.iterations, cfg_.scaling_lr_init, cfg_.scaling_lr_final);
        ac.lr_rotations = exp_lr_decay(iter, cfg_.iterations, cfg_.rotation_lr_init, cfg_.rotation_lr_final);
        ac.lr_opacities = cfg_.opacity_lr;
        ac.lr_sh_dc = cfg_.feature_lr;
        ac.lr_sh_rest = cfg_.feature_rest_lr;
        ac.beta1 = cfg_.adam_beta1;
        ac.beta2 = cfg_.adam_beta2;
        ac.eps = cfg_.adam_eps;
        ac.scale_reg = (iter <= cfg_.densify_until_iter) ? cfg_.lambda_scale_reg : 0.0f;

        std::vector<size_t> batch_ids;
        std::vector<CameraParams> batch_cams;
        std::vector<const MetalBuffer*> batch_targets;
        std::vector<uint32_t> batch_w, batch_h;
        batch_ids.reserve(B);
        batch_cams.reserve(B);
        batch_targets.reserve(B);
        batch_w.reserve(B);
        batch_h.reserve(B);
        for (uint32_t b = 0; b < B; ++b) {
            const size_t vi = view_dist_(rng_);
            const auto& v = scene_.train_views[vi];
            batch_ids.push_back(vi);
            batch_cams.push_back(v.camera);
            if (lvl == 2) {
                batch_targets.push_back(&v.image_chw_quarter);
                batch_w.push_back(v.width_quarter);
                batch_h.push_back(v.height_quarter);
            } else if (lvl == 1) {
                batch_targets.push_back(&v.image_chw_half);
                batch_w.push_back(v.width_half);
                batch_h.push_back(v.height_half);
            } else {
                batch_targets.push_back(&v.image_chw);
                batch_w.push_back(v.width);
                batch_h.push_back(v.height);
            }
        }

        const bool record_freq = (iter <= cfg_.densify_until_iter && iter % cfg_.freq_stats_interval == 0);
        if (record_freq) ensure_st_level(lvl);

        const auto res = trainer_->train_batch_step(
            batch_cams, batch_targets, batch_w, batch_h, bg_, loss_cfg_, ac,
            [&](uint32_t bv, uint32_t vw, uint32_t vh) {
                if (iter <= cfg_.densify_until_iter) {
                    density_->accumulate_step_stats(vw, vh);
                }
                if (record_freq) {
                    const size_t vi = batch_ids[bv];
                    density_->accumulate_freq_stats(batch_cams[bv], vw, vh, st_maps_[lvl][vi], cfg_,
                                                    iter * 31u + bv * 7u);
                }
            });
        last_loss_ = res.loss;
        last_psnr_ = res.psnr;

        const bool in_density = (iter >= cfg_.densify_from_iter && iter <= cfg_.densify_until_iter);
        if (in_density && iter % cfg_.structure_densification_interval == 0) {
            const auto ds = density_->run_structure_densify(cfg_, static_cast<float>(scene_.cameras_extent));
            if (ds.cloned || ds.split_children || ds.pruned) density_->reorder_morton();
        } else if (in_density && iter % cfg_.densification_interval == 0) {
            const auto ds = density_->run_long_axis_split(cfg_, static_cast<float>(scene_.cameras_extent), true, true);
            if (ds.split_children || ds.pruned) density_->reorder_morton();
        }
        if (in_density && cfg_.opacity_reset_after_structure_densify > 0 &&
            iter > cfg_.opacity_reset_after_structure_densify &&
            (iter - cfg_.opacity_reset_after_structure_densify) % cfg_.structure_densification_interval == 0) {
            density_->apply_opacity_decay(cfg_.opacity_reset_decay);
        }
        if (std::find(cfg_.prune_iterations.begin(), cfg_.prune_iterations.end(), iter) != cfg_.prune_iterations.end()) {
            density_->run_prune(cfg_.prune_min_opacity,
                                cfg_.prune_max_scale > 0.0f ? cfg_.prune_max_scale * float(scene_.cameras_extent) : 0.0f);
            density_->reorder_morton();
        }
    }

    train_elapsed_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return iter_ < cfg_.iterations;
}

void LiveTrainSession::save_checkpoint(const std::string& model_dir) const {
    save_instantgs_metadata(model_dir, scene_, cfg_.compact_box_mult, cfg_.white_background, eval_split_);
    const std::string ply_out = model_dir + "/point_cloud/iteration_" + std::to_string(iter_) + "/point_cloud.ply";
    trainer_->export_ply(ply_out);
}

void LiveTrainSession::export_splat(const std::string& path) const {
    trainer_->export_splat(path);
}

void LiveTrainSession::export_spz(const std::string& path, uint8_t fractional_bits) const {
    trainer_->export_spz(path, fractional_bits);
}

}  // namespace igs_metal
