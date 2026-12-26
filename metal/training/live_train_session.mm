#include "metal/cli/color_match.h"
#include "metal/common/exporters.h"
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
    bool batch_size_explicit,
    size_t image_cache_mb,
    const std::string& resume_path,
    bool save_resume,
    uint32_t eval_every)
    : ctx_(ctx),
      rast_(rast),
      scene_(std::move(scene)),
      cfg_(cfg),
      progressive_(progressive),
      eval_split_(eval_split),
      batch_size_explicit_(batch_size_explicit),
      save_resume_(save_resume),
      eval_every_(eval_every),
      img_cache_(image_cache_mb > 0 ? (image_cache_mb * 1024ull * 1024ull) : (384ull * 1024ull * 1024ull)),
      rng_(42),
      view_dist_(0, scene_.train_views.empty() ? 0 : scene_.train_views.size() - 1) {
    if (scene_.train_views.empty()) {
        throw std::runtime_error("Scene must have at least 1 training view");
    }
    if (cfg_.exif_exposure) {
        apply_exif_exposure_normalization(scene_);
    }
    if (cfg_.color_match) {
        apply_linear_color_match(scene_);
    }

    rast_.set_filter_2d_var(cfg_.filter_2d_var);
    rast_.set_2dgs(cfg_.use_2dgs);

    std::string res_ply, res_opt;
    uint32_t res_iter = 0u;
    bool loaded_resume = false;
    float res_cbm = cfg_.compact_box_mult;
    uint32_t res_sh = 0u;
    if (!resume_path.empty()) {
        if (!resolve_resume_checkpoint(resume_path, res_ply, res_opt, res_iter)) {
            throw std::runtime_error("Could not locate point_cloud.ply in resume path: " + resume_path);
        }
        OwnedGaussianData loaded;
        load_ply_gaussians(res_ply, loaded);
        if (loaded.count == 0u) {
            throw std::runtime_error("Resume PLY contains 0 Gaussians: " + res_ply);
        }
        GaussianScene gs{};
        gs.count = loaded.count;
        gs.sh_degree = loaded.sh_degree;
        gs.compact_box_mult = cfg_.compact_box_mult;
        gs.means3D = loaded.means3D.data();
        gs.scales_raw = loaded.scales_raw.data();
        gs.rotations = loaded.rotations.data();
        gs.opacities = loaded.opacities.data();
        gs.sh_dc = loaded.sh_dc.data();
        gs.sh_rest_f = loaded.sh_rest_f.empty() ? nullptr : loaded.sh_rest_f.data();
        rast_.upload_gaussians(gs);
        loaded_resume = true;
        resumed_ = true;
        res_sh = loaded.sh_degree;
    } else {
        const uint32_t init_P = static_cast<uint32_t>(scene_.points_xyz.size() / 3u);
        if (init_P == 0u) {
            throw std::runtime_error("Scene must have at least 1 init point and 1 training view");
        }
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
    }

    trainer_ = std::make_unique<MetalTrainer>(ctx_, rast_);
    trainer_->set_fp16_sh_moments(fp16_sh_moments);
    if (cfg_.use_bilagrid) {
        trainer_->init_bilagrid(static_cast<uint32_t>(scene_.train_views.size()));
    } else if (cfg_.use_appearance) {
        trainer_->init_appearance(static_cast<uint32_t>(scene_.train_views.size()));
    }
    if (loaded_resume) {
        // Restore moments, raw unbaked scales/opacities (IGSR), and refined camera poses (IGSP)
        // BEFORE building all_train_cams_, calling recompute_3d_filter(), or initializing pose_opt_.
        if (!res_opt.empty()) {
            if (!trainer_->load_optimizer_state(res_opt, &res_cbm, &res_sh, &scene_.train_views, &scene_.train_views)) {
                throw std::runtime_error("Corrupt, truncated, or mismatched optimizer checkpoint: " + res_opt);
            }
            rast_.set_compact_box_mult(res_cbm);
            rast_.set_sh_degree(std::min(res_sh, cfg_.max_sh_degree));
            if (res_iter == 0u) res_iter = trainer_->step();
        }
        if (cfg_.iterations <= res_iter) {
            throw std::runtime_error(
                "Resume checkpoint is already at iteration " + std::to_string(res_iter) +
                ", which is >= target iterations " + std::to_string(cfg_.iterations) + ".");
        }
        iter_ = res_iter;
        start_iter_ = res_iter;
        // Skip stale progressive mips and advance RNG deterministically past resumed steps.
        uint32_t quarter_end = 0u, half_end = 0u;
        progressive_mip_ends(cfg_.iterations, quarter_end, half_end);
        if (progressive_ && iter_ >= quarter_end) {
            for (auto& v : scene_.train_views) {
                v.image_chw_quarter = MetalBuffer{};
                v.mask_chw_quarter = MetalBuffer{};
                v.depth_f32_quarter = MetalBuffer{};
            }
            released_q_ = true;
        }
        if (progressive_ && iter_ >= half_end) {
            for (auto& v : scene_.train_views) {
                v.image_chw_half = MetalBuffer{};
                v.mask_chw_half = MetalBuffer{};
                v.depth_f32_half = MetalBuffer{};
            }
            released_h_ = true;
        }
        if (iter_ >= cfg_.densify_until_iter) {
            released_st_ = true;
        }
        rng_.seed(42u + iter_ * 2654435761u);
    }

    all_train_cams_.reserve(scene_.train_views.size());
    all_train_w_.reserve(scene_.train_views.size());
    all_train_h_.reserve(scene_.train_views.size());
    for (const auto& v : scene_.train_views) {
        all_train_cams_.push_back(v.camera);
        all_train_w_.push_back(v.width);
        all_train_h_.push_back(v.height);
    }
    recompute_3d_filter();

    density_ = std::make_unique<DensityManager>(ctx_, rast_, *trainer_);
    if (cfg_.opt_poses || cfg_.opt_pp) {
        pose_opt_.init(scene_.train_views);
    }

    bg_ = cfg_.white_background ? std::array<float, 3>{1, 1, 1} : std::array<float, 3>{0, 0, 0};
    loss_cfg_ = LossConfig{cfg_.lambda_l1, cfg_.lambda_dssim, cfg_.lambda_l2, 1e-4f, 9e-4f, cfg_.use_ssim_11x11};
}

void LiveTrainSession::recompute_3d_filter() {
    if (cfg_.use_mip_splatting) {
        rast_.compute_3d_filter(all_train_cams_, all_train_w_, all_train_h_, cfg_.mip_3d_filter_size);
    }
}

void LiveTrainSession::ensure_st_view(int lvl, size_t vi, const MetalBuffer& img_buf,
                                      uint32_t vw, uint32_t vh, const MetalBuffer* mask_buf) {
    if (st_maps_[lvl].empty()) st_maps_[lvl].resize(scene_.train_views.size());
    if (st_maps_[lvl][vi].valid()) return;
    compute_structure_tensor_map(ctx_, img_buf, vw, vh, st_maps_[lvl][vi], mask_buf);
}

bool LiveTrainSession::step(uint32_t num_steps) {
    if (iter_ >= cfg_.iterations) return false;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t quarter_end = 0u, half_end = 0u;
    progressive_mip_ends(cfg_.iterations, quarter_end, half_end);
    const uint32_t mip_freeze_iter = static_cast<uint32_t>(float(cfg_.iterations) * cfg_.mip_freeze_fraction);
    std::uniform_real_distribution<float> bg_jitter(-1.0f, 1.0f);

    for (uint32_t s = 0; s < num_steps && iter_ < cfg_.iterations; ++s) @autoreleasepool {
        const uint32_t iter = ++iter_;
        rast_.set_sh_degree(sh_degree_at_iter(iter, cfg_));
        rast_.set_compact_box_mult(compact_box_mult_at_iter(iter, cfg_));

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
        if (progressive_ && lvl < 2 && !released_q_) {
            trainer_->flush_async();
            for (auto& v : scene_.train_views) {
                v.image_chw_quarter = MetalBuffer{};
                v.mask_chw_quarter = MetalBuffer{};
                v.depth_f32_quarter = MetalBuffer{};
            }
            st_maps_[2].clear();
            st_maps_[2].shrink_to_fit();
            released_q_ = true;
        }
        if (progressive_ && lvl < 1 && !released_h_) {
            trainer_->flush_async();
            for (auto& v : scene_.train_views) {
                v.image_chw_half = MetalBuffer{};
                v.mask_chw_half = MetalBuffer{};
                v.depth_f32_half = MetalBuffer{};
            }
            st_maps_[1].clear();
            st_maps_[1].shrink_to_fit();
            released_h_ = true;
        }
        if (!released_st_ && iter > cfg_.densify_until_iter) {
            trainer_->flush_async();
            for (auto& st : st_maps_) {
                if (!st.empty()) { st.clear(); st.shrink_to_fit(); }
            }
            released_st_ = true;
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
        if (cfg_.continuous_opacity_decay && cfg_.lambda_opacity_reg > 0.0f) {
            const float decay_t = (cfg_.densify_until_iter > 0u)
                ? std::clamp(float(iter) / float(cfg_.densify_until_iter), 0.0f, 1.0f) : 1.0f;
            ac.opacity_reg = (iter <= cfg_.densify_until_iter)
                ? (cfg_.lambda_opacity_reg * (1.0f - decay_t)) : 0.0f;
        } else {
            ac.opacity_reg = cfg_.lambda_opacity_reg;
        }
        ac.appearance_lr = cfg_.appearance_lr;
        ac.appearance_reg = cfg_.appearance_reg;
        ac.bilagrid_lr = cfg_.bilagrid_lr;
        ac.bilagrid_tv = cfg_.bilagrid_tv;

        std::vector<size_t> batch_ids;
        std::vector<uint32_t> view_ids_u32;
        std::vector<CameraParams> batch_cams;
        std::vector<ViewImageCache::Handle> batch_handles;
        std::vector<const MetalBuffer*> batch_targets;
        std::vector<const MetalBuffer*> batch_masks;
        std::vector<const MetalBuffer*> batch_depths;
        std::vector<uint32_t> batch_vp;
        std::vector<uint32_t> batch_w, batch_h;
        batch_ids.reserve(B); view_ids_u32.reserve(B); batch_cams.reserve(B);
        batch_handles.reserve(B);
        batch_targets.reserve(B); batch_masks.reserve(B); batch_depths.reserve(B);
        batch_vp.reserve(B);
        batch_w.reserve(B); batch_h.reserve(B);

        const bool use_depth_iter = (cfg_.lambda_depth > 0.0f && scene_.depth_view_count > 0u);
        const bool record_freq = (iter <= cfg_.densify_until_iter && iter % cfg_.freq_stats_interval == 0);
        if (record_freq) trainer_->flush_async();
        for (uint32_t b = 0; b < B; ++b) {
            const size_t vi = view_dist_(rng_);
            const auto& v = scene_.train_views[vi];
            batch_ids.push_back(vi);
            view_ids_u32.push_back(static_cast<uint32_t>(vi));
            batch_cams.push_back(v.camera);
            if (lvl == 2) {
                batch_targets.push_back(&v.image_chw_quarter);
                batch_masks.push_back(v.has_mask ? &v.mask_chw_quarter : nullptr);
                batch_depths.push_back((use_depth_iter && v.has_depth) ? &v.depth_f32_quarter : nullptr);
                batch_vp.push_back(v.valid_pixels_quarter);
                batch_w.push_back(v.width_quarter);
                batch_h.push_back(v.height_quarter);
            } else if (lvl == 1) {
                batch_targets.push_back(&v.image_chw_half);
                batch_masks.push_back(v.has_mask ? &v.mask_chw_half : nullptr);
                batch_depths.push_back((use_depth_iter && v.has_depth) ? &v.depth_f32_half : nullptr);
                batch_vp.push_back(v.valid_pixels_half);
                batch_w.push_back(v.width_half);
                batch_h.push_back(v.height_half);
            } else {
                batch_handles.push_back(img_cache_.acquire_full_res(ctx_, v));
                const auto& h = batch_handles.back();
                batch_targets.push_back(h.img);
                batch_masks.push_back(h.mask);
                batch_depths.push_back(use_depth_iter ? h.depth : nullptr);
                batch_vp.push_back(h.valid_pixels);
                batch_w.push_back(v.width);
                batch_h.push_back(v.height);
            }
            if (record_freq) ensure_st_view(lvl, vi, *batch_targets.back(), batch_w.back(), batch_h.back(), batch_masks.back());
        }

        BatchOptions opts{};
        opts.masks = &batch_masks;
        opts.depths = use_depth_iter ? &batch_depths : nullptr;
        if (use_depth_iter) {
            opts.depth_cfg.lambda_depth = (cfg_.depth_decay < 1.0f && cfg_.depth_decay > 0.0f)
                ? exp_lr_decay(iter, cfg_.iterations, cfg_.lambda_depth, cfg_.lambda_depth * cfg_.depth_decay)
                : cfg_.lambda_depth;
            opts.depth_cfg.mode = static_cast<DepthMode>(cfg_.depth_mode);
            opts.depth_cfg.min_depth = cfg_.depth_min;
        }
        opts.valid_pixels = &batch_vp;
        opts.view_ids = (cfg_.use_bilagrid || cfg_.use_appearance) ? &view_ids_u32 : nullptr;
        opts.lambda_normal = (cfg_.lambda_normal > 0.0f && iter >= cfg_.normal_from_iter) ? cfg_.lambda_normal : 0.0f;
        opts.lambda_distort = (cfg_.lambda_distort > 0.0f && iter >= cfg_.distort_from_iter) ? cfg_.lambda_distort : 0.0f;
        const bool use_pose_iter = (cfg_.opt_poses || cfg_.opt_pp) && pose_opt_.initialized() && iter >= cfg_.pose_from_iter;
        std::vector<std::array<float, 6>> pose_grads;
        std::vector<std::array<float, 2>> pp_grads;
        opts.compute_pose_grads = use_pose_iter;
        opts.out_pose_grads = (use_pose_iter && cfg_.opt_poses) ? &pose_grads : nullptr;
        opts.out_pp_grads = (use_pose_iter && cfg_.opt_pp) ? &pp_grads : nullptr;
        const uint32_t ema_start_iter = static_cast<uint32_t>(std::ceil(double(cfg_.iterations) * double(cfg_.ema_start_fraction)));
        opts.update_ema = cfg_.ema_final && iter > cfg_.densify_until_iter && iter >= ema_start_iter;
        opts.ema_decay = cfg_.ema_decay;
        opts.fuse_single_view = !record_freq;
        opts.async_pipeline = cfg_.async_pipeline && !record_freq && !use_pose_iter;
        if (opts.async_pipeline) opts.pinned_handles = std::move(batch_handles);
        if (iter <= cfg_.densify_until_iter) {
            opts.encode_step_stats = [&](void* enc, uint32_t /*bv*/, uint32_t vw, uint32_t vh) {
                density_->encode_accumulate_step_stats(enc, vw, vh, trainer_->active_indirect_state());
            };
        }
        if (record_freq) {
            opts.post_view_stats = [&](uint32_t bv, uint32_t vw, uint32_t vh) {
                const size_t vi = batch_ids[bv];
                density_->accumulate_freq_stats(batch_cams[bv], vw, vh, st_maps_[lvl][vi], cfg_,
                                                iter * 31u + bv * 7u, 1.0f, batch_masks[bv]);
            };
        }

        std::array<float, 3> bg_iter = bg_;
        if (cfg_.bg_noise > 0.0f) {
            for (int k = 0; k < 3; ++k) {
                bg_iter[k] = std::clamp(bg_[k] + bg_jitter(rng_) * cfg_.bg_noise, 0.0f, 1.0f);
            }
        }
        const auto res = trainer_->train_batch_step_ex(
            batch_cams, batch_targets, batch_w, batch_h, bg_iter, loss_cfg_, ac, opts);
        last_loss_ = res.loss;
        last_psnr_ = res.psnr;

        if (use_pose_iter && ((cfg_.opt_poses && pose_grads.size() == batch_ids.size()) ||
                              (cfg_.opt_pp && pp_grads.size() == batch_ids.size()))) {
            const float pose_lr = cfg_.opt_poses ? exp_lr_decay(
                iter - cfg_.pose_from_iter + 1u,
                std::max(1u, cfg_.iterations - cfg_.pose_from_iter + 1u),
                cfg_.pose_lr_init, cfg_.pose_lr_final) : 0.0f;
            const float lr_trans = pose_lr * static_cast<float>(scene_.cameras_extent);
            const float pp_lr = cfg_.opt_pp ? exp_lr_decay(
                iter - cfg_.pose_from_iter + 1u,
                std::max(1u, cfg_.iterations - cfg_.pose_from_iter + 1u),
                cfg_.pp_lr_init, cfg_.pp_lr_final) : 0.0f;
            const std::array<float, 6> zero_pg{};
            for (size_t b = 0; b < batch_ids.size(); ++b) {
                const uint32_t vi = static_cast<uint32_t>(batch_ids[b]);
                auto& tv = scene_.train_views[vi];
                std::array<float, 2> scaled_pp{};
                const std::array<float, 2>* pp_ptr = nullptr;
                if (cfg_.opt_pp && b < pp_grads.size() && tv.width > 0u && tv.height > 0u) {
                    scaled_pp[0] = pp_grads[b][0] * (float(batch_w[b]) / float(tv.width));
                    scaled_pp[1] = pp_grads[b][1] * (float(batch_h[b]) / float(tv.height));
                    pp_ptr = &scaled_pp;
                }
                pose_opt_.step_view(vi, cfg_.opt_poses ? pose_grads[b] : zero_pg,
                                    pose_lr, lr_trans, cfg_.pose_reg,
                                    tv, all_train_cams_[vi], pp_ptr, pp_lr,
                                    cfg_.gravity_reg, &scene_.world_gravity);
            }
        }

        const bool in_density = (iter >= cfg_.densify_from_iter && iter <= cfg_.densify_until_iter);
        bool topology_changed = false;
        if (cfg_.use_mcmc) {
            if (in_density && iter % cfg_.mcmc_interval == 0) {
                trainer_->flush_async();
                const auto ds = density_->run_mcmc_step(cfg_, iter * 7919u + 13u);
                if (ds.cloned) { density_->reorder_morton(); topology_changed = true; }
            }
            if (iter <= cfg_.densify_until_iter && cfg_.mcmc_noise_lr > 0.0f) {
                trainer_->flush_async();
                density_->inject_mcmc_noise(ac.lr_xyz, cfg_.mcmc_noise_lr, iter * 104729u + 17u, cfg_.mcmc_min_opacity);
            }
        } else {
            if (in_density && iter % cfg_.structure_densification_interval == 0) {
                trainer_->flush_async();
                const auto ds = density_->run_structure_densify(cfg_, static_cast<float>(scene_.cameras_extent));
                if (ds.cloned || ds.split_children || ds.pruned) { density_->reorder_morton(); topology_changed = true; }
            } else if (in_density && iter % cfg_.densification_interval == 0) {
                trainer_->flush_async();
                if (cfg_.replace_dead_splats) {
                    density_->replace_dead_splats_step(cfg_, iter * 4099u + 7u);
                }
                const auto ds = density_->run_long_axis_split(cfg_, static_cast<float>(scene_.cameras_extent), true, true);
                if (ds.split_children || ds.pruned) { density_->reorder_morton(); topology_changed = true; }
            }
            if (in_density && cfg_.opacity_reset_after_structure_densify > 0 &&
                iter > cfg_.opacity_reset_after_structure_densify &&
                (iter - cfg_.opacity_reset_after_structure_densify) % cfg_.structure_densification_interval == 0) {
                trainer_->flush_async();
                density_->apply_opacity_decay(cfg_.opacity_reset_decay);
            }
            if (std::find(cfg_.prune_iterations.begin(), cfg_.prune_iterations.end(), iter) != cfg_.prune_iterations.end()) {
                trainer_->flush_async();
                density_->run_prune(cfg_.prune_min_opacity,
                                    cfg_.prune_max_scale > 0.0f ? cfg_.prune_max_scale * float(scene_.cameras_extent) : 0.0f);
                density_->reorder_morton();
                topology_changed = true;
            }
        }
        if (cfg_.visual_hull_cull && cfg_.visual_hull_every > 0u &&
            scene_.masked_view_count >= 2u &&
            ((iter >= 300u && iter <= cfg_.densify_until_iter && iter % cfg_.visual_hull_every == 0u) ||
             (iter == static_cast<uint32_t>(float(cfg_.iterations) * 0.90f)))) {
            trainer_->flush_async();
            const auto vh = density_->run_visual_hull_prune(
                scene_.train_views, &img_cache_, 24u, cfg_.visual_hull_ratio, cfg_.visual_hull_margin_px);
            if (vh.pruned > 0u) {
                density_->reorder_morton();
                topology_changed = true;
            }
        }
        if (cfg_.use_mip_splatting &&
            (topology_changed || (iter <= mip_freeze_iter && iter <= cfg_.densify_until_iter && iter % 100 == 0))) {
            trainer_->flush_async();
            recompute_3d_filter();
        }
        if (cfg_.ema_final && iter == cfg_.iterations && trainer_->ema_initialized()) {
            trainer_->apply_ema_scales_opacity();
        }
        if (eval_every_ > 0u && !scene_.test_views.empty() &&
            (iter % eval_every_ == 0u || iter == cfg_.iterations)) {
            run_periodic_eval();
        }
    }

    trainer_->flush_async();
    last_loss_ = trainer_->last_completed_loss();
    last_psnr_ = trainer_->last_completed_psnr();
    train_elapsed_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return iter_ < cfg_.iterations;
}

void LiveTrainSession::run_periodic_eval() {
    trainer_->flush_async();
    rast_.flush_pending_texture();
    double sum_psnr = 0.0, sum_ssim = 0.0;
    size_t count = 0;
    for (const auto& v : scene_.test_views) {
        @autoreleasepool {
            auto h = img_cache_.acquire_full_res(ctx_, v);
            if (!h.img || !h.img->valid()) continue;
            const MetalBuffer* mask_p = (h.mask && h.mask->valid()) ? h.mask : nullptr;
            if (mask_p && h.valid_pixels == 0u) continue;
            rast_.forward_training(v.camera, v.width, v.height, bg_, 1.0f, trainer_->pred_buf());
            float p = 0.0f, s = 0.0f;
            trainer_->eval_psnr_ssim(trainer_->pred_buf(), *h.img, v.width, v.height, p, s, mask_p, h.valid_pixels);
            sum_psnr += double(p);
            sum_ssim += double(s);
            ++count;
        }
    }
    if (count > 0u) {
        eval_history_.push_back({
            iter_,
            static_cast<float>(sum_psnr / double(count)),
            static_cast<float>(sum_ssim / double(count)),
            count,
        });
    }
}

void LiveTrainSession::save_checkpoint(const std::string& model_dir) const {
    save_instantgs_metadata(model_dir, scene_, rast_.compact_box_mult(), cfg_.white_background, eval_split_);
    const std::string iter_dir = model_dir + "/point_cloud/iteration_" + std::to_string(iter_);
    const std::string ply_out = iter_dir + "/point_cloud.ply";
    trainer_->export_ply(ply_out);
    if (save_resume_) {
        trainer_->save_optimizer_state(iter_dir + "/optimizer.bin", (cfg_.opt_poses || cfg_.opt_pp) ? &scene_.train_views : nullptr, &scene_.train_views);
    }
}

void LiveTrainSession::export_splat(const std::string& path) const {
    trainer_->export_splat(path);
}

void LiveTrainSession::export_spz(const std::string& path, uint8_t fractional_bits) const {
    trainer_->export_spz(path, fractional_bits);
}

void LiveTrainSession::export_sog(const std::string& path, uint32_t sh_palette_size) const {
    trainer_->export_sog(path, sh_palette_size);
}

}  // namespace igs_metal
