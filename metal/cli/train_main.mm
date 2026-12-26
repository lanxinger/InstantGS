#include "metal/cli/colmap_loader.h"
#include "metal/cli/color_match.h"
#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_knn.h"
#include "metal/training/metal_structure_tensor.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "instantgs-train -s SOURCE_PATH -m MODEL_PATH [-i images] [-r RES] "
    "[--iterations N] [--quality | --fast_preset] [--fast_ssim] [--no_anneal_cbm] [--bg_noise F] "
    "[--eval] [--white_background] [--compact_box_mult M] "
    "[--lambda_dssim D] [--lambda_opacity_reg F] [--lambda_scale_reg F] "
    "[--max_gaussians K] [--prune_max_scale F] [--densify_until_iter N] "
    "[--batch_size B] [--progressive | --no_progressive] [--fp32_sh_moments] [--sh_degree D] "
    "[--masks DIR|none] [--alpha_masks] [--invert_masks] [--no_undistort] [--no_gpu_image_prep] [--native_pp] "
    "[--eval_every N] [--resume DIR|PLY] [--save_resume] "
    "[--appearance] [--appearance_lr F] [--appearance_reg F] "
    "[--mip_splatting | --no_mip_splatting] [--mip_3d_filter_size F] [--filter_2d_var F] "
    "[--depths DIR|none] [--depth_mode inv|metric|pearson|pearson_disp] "
    "[--lambda_depth F] [--depth_decay F] [--depth_scale F] "
    "[--async_pipeline | --no_async_pipeline] [--no_tile_slicing] "
    "[--bilagrid] [--bilagrid_lr F] [--bilagrid_tv F] "
    "[--2dgs] [--lambda_normal F] [--normal_from_iter N] [--lambda_distort F] [--distort_from_iter N] "
    "[--mcmc] [--mcmc_cap N] [--mcmc_noise_lr F] [--mcmc_grad_weight F] "
    "[--opt_poses] [--pose_lr F] [--pose_lr_final F] [--pose_from_iter N] [--pose_reg F] [--gravity_reg F] "
    "[--opt_pp] [--pp_lr F] [--ema_final] [--color_match] [--exif_exposure] "
    "[--visual_hull_cull] [--visual_hull_every N] "
    "[--low_vram] [--image_cache_mb N] "
    "[--export_splat PATH] [--export_spz PATH] [--export_sog PATH] [--sog_palette N] [--decimate N] "
    "[--export_mesh PATH] [--export_usdz PATH] [--mesh_res N] [--mesh_views N] "
    "[--mesh_faces N] [--mesh_texture] [--mesh_atlas_res N] [--no_photo_bake]";

constexpr float kShC0 = 0.28209479177387814f;

double peak_rss_mb() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

struct EvalMetrics {
    float psnr = 0.0f;
    float ssim = 0.0f;
    size_t evaluated_views = 0;
};

EvalMetrics eval_views_metrics(
    igs_metal::MetalContext& ctx,
    igs_metal::MetalRasterizer& rast,
    igs_metal::MetalTrainer& trainer,
    igs_metal::ViewImageCache& cache,
    const std::vector<igs_metal::ColmapView>& views,
    const std::array<float, 3>& bg) {
    if (views.empty()) return {};
    double sum_psnr = 0.0, sum_ssim = 0.0;
    size_t count = 0;
    for (const auto& v : views) {
        @autoreleasepool {
            const igs_metal::MetalBuffer* img_p = nullptr;
            const igs_metal::MetalBuffer* mask_p = nullptr;
            uint32_t vp = 0u;
            cache.get_full_res(ctx, v, img_p, mask_p, vp);
            if (mask_p != nullptr && vp == 0u) continue;
            rast.forward_training(v.camera, v.width, v.height, bg, 1.0f, trainer.pred_buf());
            float psnr = 0.0f, ssim = 0.0f;
            trainer.eval_psnr_ssim(trainer.pred_buf(), *img_p, v.width, v.height, psnr, ssim, mask_p, vp);
            sum_psnr += double(psnr);
            sum_ssim += double(ssim);
            ++count;
        }
    }
    if (count == 0u) return {};
    return {
        static_cast<float>(sum_psnr / double(count)),
        static_cast<float>(sum_ssim / double(count)),
        count,
    };
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string source_path, model_path, resume_path;
        std::string export_splat_path, export_spz_path, export_sog_path, export_mesh_path, export_usdz_path;
        uint32_t eval_every = 0u;
        bool save_resume = false;
        uint32_t sog_palette = 0;
        uint32_t decimate_count = 0;
        uint32_t mesh_res = 256;
        uint32_t mesh_views = 64;
        uint32_t mesh_faces = 0;
        bool mesh_texture = false;
        bool no_photo_bake = false;
        uint32_t mesh_atlas_res = 2048;
        bool lambda_normal_explicit = false;
        bool lambda_distort_explicit = false;
        igs_metal::ScheduleOverrides sched_ov{};
        igs_metal::SceneLoadOptions load_opts{};
        int progressive_override = -1;
        bool batch_size_explicit = false;
        bool fp16_sh = true;
        bool tile_slicing = true;
        bool lambda_depth_explicit = false;
        bool depths_flag_explicit = false;
        bool gravity_reg_explicit = false;
        igs_metal::TrainConfig cfg;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> const char* {
                if (++i >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[i];
            };
            if (a == "-h" || a == "--help") {
                std::cout << kUsage << "\n";
                return 0;
            } else if (a == "-s" || a == "--source_path") {
                source_path = next();
            } else if (a == "-m" || a == "--model_path") {
                model_path = next();
            } else if (a == "-i" || a == "--images") {
                load_opts.images_dir = next();
            } else if (a == "-r" || a == "--resolution") {
                load_opts.resolution = std::stoi(next());
            } else if (a == "--masks") {
                load_opts.masks_dir = next();
            } else if (a == "--alpha_masks") {
                load_opts.alpha_masks = true;
            } else if (a == "--invert_masks") {
                load_opts.invert_masks = true;
            } else if (a == "--no_undistort") {
                load_opts.undistort = false;
            } else if (a == "--no_gpu_image_prep") {
                load_opts.gpu_image_prep = false;
            } else if (a == "--native_pp") {
                load_opts.native_principal_point = true;
            } else if (a == "--eval_every") {
                eval_every = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--resume") {
                resume_path = next();
            } else if (a == "--save_resume") {
                save_resume = true;
            } else if (a == "--low_vram") {
                load_opts.image_cache_mb = 384;
            } else if (a == "--image_cache_mb") {
                load_opts.image_cache_mb = static_cast<size_t>(std::max(0, std::stoi(next())));
            } else if (a == "--iterations") {
                cfg.iterations = static_cast<uint32_t>(std::max(1, std::stoi(next())));
            } else if (a == "--quality") {
                cfg.quality_preset = igs_metal::QualityPreset::Quality;
            } else if (a == "--fast_preset") {
                cfg.quality_preset = igs_metal::QualityPreset::Fast;
            } else if (a == "--fast_ssim") {
                cfg.use_ssim_11x11 = false;
                sched_ov.ssim_explicit = true;
            } else if (a == "--no_anneal_cbm") {
                sched_ov.no_anneal_cbm = true;
            } else if (a == "--bg_noise") {
                cfg.bg_noise = std::clamp(std::stof(next()), 0.0f, 0.5f);
                sched_ov.bg_noise_explicit = true;
            } else if (a == "--densify_until_iter") {
                cfg.densify_until_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
                sched_ov.densify_until_explicit = true;
            } else if (a == "--eval") {
                load_opts.eval_split = true;
            } else if (a == "--white_background" || a == "-w") {
                cfg.white_background = true;
            } else if (a == "--compact_box_mult") {
                cfg.compact_box_mult = std::stof(next());
                sched_ov.compact_box_mult_explicit = true;
            } else if (a == "--lambda_dssim") {
                cfg.lambda_dssim = std::stof(next());
                cfg.lambda_l1 = 1.0f - cfg.lambda_dssim;
            } else if (a == "--lambda_opacity_reg") {
                cfg.lambda_opacity_reg = std::max(0.0f, std::stof(next()));
                sched_ov.opacity_reg_explicit = true;
            } else if (a == "--lambda_scale_reg") {
                cfg.lambda_scale_reg = std::max(0.0f, std::stof(next()));
            } else if (a == "--prune_max_scale") {
                cfg.prune_max_scale = std::max(0.0f, std::stof(next()));
            } else if (a == "--appearance") {
                cfg.use_appearance = true;
            } else if (a == "--appearance_lr") {
                cfg.appearance_lr = std::max(0.0f, std::stof(next()));
            } else if (a == "--appearance_reg") {
                cfg.appearance_reg = std::max(0.0f, std::stof(next()));
            } else if (a == "--mip_splatting") {
                cfg.use_mip_splatting = true;
                sched_ov.mip_explicit = true;
            } else if (a == "--no_mip_splatting") {
                cfg.use_mip_splatting = false;
                sched_ov.mip_explicit = true;
            } else if (a == "--mip_3d_filter_size") {
                cfg.mip_3d_filter_size = std::max(0.0f, std::stof(next()));
            } else if (a == "--filter_2d_var") {
                cfg.filter_2d_var = std::max(0.0f, std::stof(next()));
            } else if (a == "--depths") {
                load_opts.depths_dir = next();
                depths_flag_explicit = (load_opts.depths_dir != "none");
            } else if (a == "--depth_mode") {
                const std::string dm = next();
                if (dm == "inv") cfg.depth_mode = 0u;
                else if (dm == "metric") cfg.depth_mode = 1u;
                else if (dm == "pearson") cfg.depth_mode = 2u;
                else if (dm == "pearson_disp") cfg.depth_mode = 3u;
                else throw std::runtime_error("Unknown --depth_mode (expected inv|metric|pearson|pearson_disp): " + dm);
            } else if (a == "--lambda_depth") {
                cfg.lambda_depth = std::max(0.0f, std::stof(next()));
                lambda_depth_explicit = true;
            } else if (a == "--depth_decay") {
                cfg.depth_decay = std::clamp(std::stof(next()), 0.0f, 1.0f);
            } else if (a == "--depth_scale") {
                load_opts.depth_scale = std::max(0.0f, std::stof(next()));
            } else if (a == "--async_pipeline") {
                cfg.async_pipeline = true;
            } else if (a == "--no_async_pipeline") {
                cfg.async_pipeline = false;
            } else if (a == "--no_tile_slicing") {
                tile_slicing = false;
            } else if (a == "--max_gaussians") {
                cfg.max_gaussians = static_cast<uint32_t>(std::max(1, std::stoi(next())));
            } else if (a == "--batch_size") {
                cfg.batch_size = static_cast<uint32_t>(std::clamp(std::stoi(next()), 1, 8));
                batch_size_explicit = true;
            } else if (a == "--progressive") {
                progressive_override = 1;
            } else if (a == "--no_progressive") {
                progressive_override = 0;
            } else if (a == "--fp32_sh_moments") {
                fp16_sh = false;
            } else if (a == "--sh_degree") {
                cfg.max_sh_degree = static_cast<uint32_t>(std::clamp(std::stoi(next()), 0, 3));
            } else if (a == "--export_splat") {
                export_splat_path = next();
            } else if (a == "--export_spz") {
                export_spz_path = next();
            } else if (a == "--export_sog") {
                export_sog_path = next();
            } else if (a == "--sog_palette") {
                sog_palette = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--decimate") {
                decimate_count = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--bilagrid") {
                cfg.use_bilagrid = true;
            } else if (a == "--bilagrid_lr") {
                cfg.bilagrid_lr = std::max(0.0f, std::stof(next()));
            } else if (a == "--bilagrid_tv") {
                cfg.bilagrid_tv = std::max(0.0f, std::stof(next()));
            } else if (a == "--2dgs") {
                cfg.use_2dgs = true;
            } else if (a == "--lambda_normal") {
                cfg.lambda_normal = std::max(0.0f, std::stof(next()));
                lambda_normal_explicit = true;
            } else if (a == "--normal_from_iter") {
                cfg.normal_from_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--lambda_distort") {
                cfg.lambda_distort = std::max(0.0f, std::stof(next()));
                lambda_distort_explicit = true;
            } else if (a == "--distort_from_iter") {
                cfg.distort_from_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--mcmc") {
                cfg.use_mcmc = true;
            } else if (a == "--mcmc_cap") {
                cfg.mcmc_cap = static_cast<uint32_t>(std::max(1, std::stoi(next())));
            } else if (a == "--mcmc_noise_lr") {
                cfg.mcmc_noise_lr = std::max(0.0f, std::stof(next()));
            } else if (a == "--mcmc_grad_weight") {
                cfg.mcmc_grad_weight = std::max(0.0f, std::stof(next()));
            } else if (a == "--opt_poses" || a == "--opt-poses") {
                cfg.opt_poses = true;
            } else if (a == "--pose_lr" || a == "--pose-lr") {
                cfg.pose_lr_init = std::max(0.0f, std::stof(next()));
            } else if (a == "--pose_lr_final") {
                cfg.pose_lr_final = std::max(0.0f, std::stof(next()));
            } else if (a == "--pose_from_iter") {
                cfg.pose_from_iter = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--pose_reg") {
                cfg.pose_reg = std::max(0.0f, std::stof(next()));
            } else if (a == "--gravity_reg" || a == "--gravity-reg") {
                cfg.gravity_reg = std::max(0.0f, std::stof(next()));
                gravity_reg_explicit = true;
            } else if (a == "--opt_pp") {
                cfg.opt_pp = true;
            } else if (a == "--pp_lr") {
                cfg.pp_lr_init = std::max(0.0f, std::stof(next()));
            } else if (a == "--ema_final") {
                cfg.ema_final = true;
            } else if (a == "--color_match") {
                cfg.color_match = true;
            } else if (a == "--exif_exposure") {
                cfg.exif_exposure = true;
            } else if (a == "--visual_hull_cull") {
                cfg.visual_hull_cull = true;
            } else if (a == "--visual_hull_every") {
                cfg.visual_hull_every = std::max(50u, static_cast<uint32_t>(std::stoul(next())));
            } else if (a == "--export_mesh") {
                export_mesh_path = next();
            } else if (a == "--export_usdz") {
                export_usdz_path = next();
            } else if (a == "--mesh_res") {
                mesh_res = static_cast<uint32_t>(std::clamp(std::stoi(next()), 16, 512));
            } else if (a == "--mesh_views") {
                mesh_views = static_cast<uint32_t>(std::clamp(std::stoi(next()), 1, 256));
            } else if (a == "--mesh_faces") {
                mesh_faces = static_cast<uint32_t>(std::max(0, std::stoi(next())));
            } else if (a == "--mesh_texture") {
                mesh_texture = true;
            } else if (a == "--no_photo_bake") {
                no_photo_bake = true;
            } else if (a == "--mesh_atlas_res") {
                mesh_atlas_res = static_cast<uint32_t>(std::clamp(std::stoi(next()), 256, 4096));
            } else {
                throw std::runtime_error("Unrecognized argument: " + a);
            }
        }
        if (source_path.empty() || model_path.empty()) {
            std::cerr << kUsage << "\n";
            return 2;
        }

        if (depths_flag_explicit && !lambda_depth_explicit) {
            cfg.lambda_depth = 0.1f;
        }
        if (cfg.use_2dgs && !lambda_normal_explicit) {
            cfg.lambda_normal = 0.05f;
        }
        if (cfg.use_2dgs && !lambda_distort_explicit) {
            cfg.lambda_distort = 2.0f;
        }
        if (cfg.use_mcmc) {
            if (!sched_ov.opacity_reg_explicit) cfg.lambda_opacity_reg = 5.0e-4f;
        }
        igs_metal::apply_training_schedule(cfg, sched_ov);
        if (cfg.use_bilagrid && cfg.use_appearance) {
            std::cerr << "Note: both --bilagrid and --appearance set; using --bilagrid.\n";
            cfg.use_appearance = false;
        }
        // Only decode depth files if depth supervision is actually enabled.
        if (cfg.lambda_depth <= 0.0f && load_opts.depths_dir.empty()) {
            load_opts.depths_dir = "none";
        }
        const bool progressive = (progressive_override == 1) ||
                                 (progressive_override == -1 && cfg.iterations >= 800u);

        const auto t_start = std::chrono::steady_clock::now();
        igs_metal::MetalContext ctx;
        igs_metal::MetalRasterizer rast(ctx);
        rast.set_filter_2d_var(cfg.filter_2d_var);
        rast.set_2dgs(cfg.use_2dgs);
        rast.set_tile_slicing(tile_slicing);

        std::printf("InstantGS Metal Trainer on %s\n", ctx.device_name().c_str());
        auto scene = igs_metal::load_scene(ctx, source_path, load_opts);
        if (cfg.opt_poses && scene.gravity_view_count > 0 && !gravity_reg_explicit) {
            cfg.gravity_reg = 0.02f;
        }
        if (cfg.exif_exposure) {
            const auto ex = igs_metal::apply_exif_exposure_normalization(scene);
            if (ex.applied) {
                std::printf("  EXIF Exposure: normalized %zu views (ref EV100=%.2f, gain range %.3fx..%.3fx)\n",
                            ex.views_with_ev, ex.ref_ev100, ex.min_gain, ex.max_gain);
            } else {
                std::printf("  EXIF Exposure: skipped (views_with_ev=%zu)\n", ex.views_with_ev);
            }
        }
        if (cfg.color_match) {
            if (load_opts.image_cache_mb > 0u) {
                std::cerr << "Warning: --color_match adjusts in-memory images; with --low_vram / --image_cache_mb > 0, "
                          << "re-decoded full-res images will not receive the color-match LUT.\n";
            }
            const auto cm = igs_metal::apply_linear_color_match(scene);
            if (cm.applied) {
                std::printf("  ColorMatch: matched %zu tracks (gain range %.3fx..%.3fx)\n",
                            cm.tracks_used, cm.min_gain, cm.max_gain);
            } else {
                std::printf("  ColorMatch: skipped (tracks=%zu, already balanced or insufficient views)\n",
                            cm.tracks_used);
            }
        }
        const auto t_loaded = std::chrono::steady_clock::now();
        const uint32_t init_P = static_cast<uint32_t>(scene.points_xyz.size() / 3u);
        std::printf("Loaded %s scene: %zu train, %zu test, %u pts, extent=%.3f "
                    "(preset=%s, ssim=%s, cbm=%.2f->%.2f, bg_noise=%.2f, densify_until=%u, "
                    "masked=%zu, depths=%zu, gravity=%zu, undistorted=%zu, progressive=%s, fp16_sh=%s, "
                    "app=%s, bilagrid=%s, 2dgs=%s, ln=%.3f, mip=%s, f2d=%.2f, async=%s, cache=%zuMB)\n",
                    scene.dataset_type.c_str(),
                    scene.train_views.size(), scene.test_views.size(), init_P, scene.cameras_extent,
                    igs_metal::effective_quality_mode(cfg) ? "quality" : "fast",
                    cfg.use_ssim_11x11 ? "11x11" : "3x3",
                    cfg.compact_box_mult, cfg.compact_box_mult_final, cfg.bg_noise, cfg.densify_until_iter,
                    scene.masked_view_count, scene.depth_view_count, scene.gravity_view_count, scene.undistorted_view_count,
                    progressive ? "on" : "off", fp16_sh ? "on" : "off",
                    cfg.use_appearance ? "on" : "off",
                    cfg.use_bilagrid ? "on" : "off",
                    cfg.use_2dgs ? "on" : "off", cfg.lambda_normal,
                    cfg.use_mip_splatting ? "on" : "off", cfg.filter_2d_var,
                    cfg.async_pipeline ? "on" : "off", load_opts.image_cache_mb);
        if (!scene.train_views.empty()) {
            std::printf("  Base resolution (view 0): %ux%u (half %ux%u, quarter %ux%u)\n",
                        scene.train_views[0].width, scene.train_views[0].height,
                        scene.train_views[0].width_half, scene.train_views[0].height_half,
                        scene.train_views[0].width_quarter, scene.train_views[0].height_quarter);
        }

        if (scene.train_views.empty() || (resume_path.empty() && init_P == 0u)) {
            throw std::runtime_error("Scene must have at least 1 init point and 1 training view");
        }

        igs_metal::ViewImageCache img_cache(
            load_opts.image_cache_mb > 0 ? (load_opts.image_cache_mb * 1024ull * 1024ull)
                                         : (384ull * 1024ull * 1024ull));

        // Lazy per-view structure tensor cache (0=full, 1=half, 2=quarter).
        std::array<std::vector<igs_metal::MetalBuffer>, 3> st_maps;
        auto ensure_st_view = [&](int lvl, size_t vi, const igs_metal::MetalBuffer& img_buf,
                                  uint32_t vw, uint32_t vh, const igs_metal::MetalBuffer* mask_buf) {
            if (st_maps[lvl].empty()) st_maps[lvl].resize(scene.train_views.size());
            if (st_maps[lvl][vi].valid()) return;
            igs_metal::compute_structure_tensor_map(ctx, img_buf, vw, vh, st_maps[lvl][vi], mask_buf);
        };

        std::string res_ply, res_opt;
        uint32_t res_iter = 0u;
        float res_cbm = cfg.compact_box_mult;
        uint32_t res_sh = 0u;
        if (!resume_path.empty()) {
            if (!igs_metal::resolve_resume_checkpoint(resume_path, res_ply, res_opt, res_iter)) {
                throw std::runtime_error("Could not locate point_cloud.ply in --resume path: " + resume_path);
            }
            igs_metal::OwnedGaussianData loaded;
            igs_metal::load_ply_gaussians(res_ply, loaded);
            if (loaded.count == 0u) {
                throw std::runtime_error("Resume PLY contains 0 Gaussians: " + res_ply);
            }
            igs_metal::GaussianScene gs{};
            gs.count = loaded.count;
            gs.sh_degree = loaded.sh_degree;
            gs.compact_box_mult = cfg.compact_box_mult;
            gs.means3D = loaded.means3D.data();
            gs.scales_raw = loaded.scales_raw.data();
            gs.rotations = loaded.rotations.data();
            gs.opacities = loaded.opacities.data();
            gs.sh_dc = loaded.sh_dc.data();
            gs.sh_rest_f = loaded.sh_rest_f.empty() ? nullptr : loaded.sh_rest_f.data();
            rast.upload_gaussians(gs);
            res_sh = loaded.sh_degree;
        } else {
            std::vector<float> dist2;
            igs_metal::compute_knn3_mean_dist2(ctx, rast, scene.points_xyz.data(), init_P, dist2);

            std::vector<float> scales(3u * init_P), rots(4u * init_P), ops(init_P),
                               dc(3u * init_P), rest(45u * init_P, 0.0f);
            const float init_logit = std::log(cfg.pcd_init_opacity / (1.0f - cfg.pcd_init_opacity));
            for (uint32_t i = 0; i < init_P; ++i) {
                const float log_s = std::log(std::sqrt(std::max(dist2[i], 1.0e-7f)));
                scales[3u * i + 0u] = log_s;
                scales[3u * i + 1u] = log_s;
                scales[3u * i + 2u] = log_s;
                rots[4u * i + 0u] = 1.0f;
                ops[i] = init_logit;
                dc[3u * i + 0u] = (scene.points_rgb[3u * i + 0u] - 0.5f) / kShC0;
                dc[3u * i + 1u] = (scene.points_rgb[3u * i + 1u] - 0.5f) / kShC0;
                dc[3u * i + 2u] = (scene.points_rgb[3u * i + 2u] - 0.5f) / kShC0;
            }

            igs_metal::GaussianScene gs{};
            gs.count = init_P;
            gs.sh_degree = 0u;
            gs.compact_box_mult = cfg.compact_box_mult;
            gs.means3D = scene.points_xyz.data();
            gs.scales_raw = scales.data();
            gs.rotations = rots.data();
            gs.opacities = ops.data();
            gs.sh_dc = dc.data();
            gs.sh_rest_f = rest.data();
            rast.upload_gaussians(gs);
        }

        igs_metal::MetalTrainer trainer(ctx, rast);
        trainer.set_fp16_sh_moments(fp16_sh);
        if (cfg.use_bilagrid) {
            trainer.init_bilagrid(static_cast<uint32_t>(scene.train_views.size()));
        } else if (cfg.use_appearance) {
            trainer.init_appearance(static_cast<uint32_t>(scene.train_views.size()));
        }
        bool loaded_opt = false;
        if (!resume_path.empty()) {
            // Restore moments, raw unbaked scales/opacities (IGSR), and refined camera poses (IGSP)
            // BEFORE building all_train_cams, calling recompute_3d_filter(), or initializing pose_opt.
            if (!res_opt.empty()) {
                loaded_opt = trainer.load_optimizer_state(res_opt, &res_cbm, &res_sh, &scene.train_views, &scene.train_views);
                if (!loaded_opt) {
                    throw std::runtime_error("Corrupt, truncated, or mismatched optimizer checkpoint: " + res_opt);
                }
                rast.set_compact_box_mult(res_cbm);
                rast.set_sh_degree(std::min(res_sh, cfg.max_sh_degree));
                if (res_iter == 0u) res_iter = trainer.step();
            }
            if (cfg.iterations <= res_iter) {
                throw std::runtime_error(
                    "Resume checkpoint is already at iteration " + std::to_string(res_iter) +
                    ", which is >= target --iterations " + std::to_string(cfg.iterations) +
                    ". Pass a larger --iterations value to continue training.");
            }
            std::printf("Resumed from %s at iter %u (gaussians=%u, sh=%u, opt=%s)\n",
                        res_ply.c_str(), res_iter, rast.gaussian_count(), rast.sh_degree(),
                        loaded_opt ? "restored" : "reset");
        }

        std::vector<igs_metal::CameraParams> all_train_cams;
        std::vector<uint32_t> all_train_w, all_train_h;
        all_train_cams.reserve(scene.train_views.size());
        all_train_w.reserve(scene.train_views.size());
        all_train_h.reserve(scene.train_views.size());
        for (const auto& v : scene.train_views) {
            all_train_cams.push_back(v.camera);
            all_train_w.push_back(v.width);
            all_train_h.push_back(v.height);
        }
        auto recompute_3d_filter = [&]() {
            if (cfg.use_mip_splatting) {
                rast.compute_3d_filter(all_train_cams, all_train_w, all_train_h, cfg.mip_3d_filter_size);
            }
        };
        recompute_3d_filter();

        igs_metal::DensityManager density(ctx, rast, trainer);
        igs_metal::CameraPoseOptimizer pose_opt;
        if (cfg.opt_poses || cfg.opt_pp) {
            pose_opt.init(scene.train_views);
        }
        const std::array<float, 3> bg = cfg.white_background ? std::array<float, 3>{1, 1, 1}
                                                             : std::array<float, 3>{0, 0, 0};
        igs_metal::LossConfig loss_cfg{cfg.lambda_l1, cfg.lambda_dssim, cfg.lambda_l2, 1e-4f, 9e-4f, cfg.use_ssim_11x11};

        const auto t_init = std::chrono::steady_clock::now();
        std::mt19937 rng(42u + res_iter * 2654435761u);
        std::uniform_int_distribution<size_t> view_dist(0, scene.train_views.size() - 1);
        std::uniform_real_distribution<float> bg_jitter(-1.0f, 1.0f);

        uint32_t quarter_end = 0u, half_end = 0u;
        igs_metal::progressive_mip_ends(cfg.iterations, quarter_end, half_end);
        const uint32_t mip_freeze_iter = static_cast<uint32_t>(float(cfg.iterations) * cfg.mip_freeze_fraction);
        int prev_lvl = -1;
        bool released_q = false, released_h = false, released_st = false;
        if (!resume_path.empty()) {
            if (progressive && res_iter >= quarter_end) {
                for (auto& v : scene.train_views) {
                    v.image_chw_quarter = igs_metal::MetalBuffer{};
                    v.mask_chw_quarter = igs_metal::MetalBuffer{};
                    v.depth_f32_quarter = igs_metal::MetalBuffer{};
                }
                released_q = true;
            }
            if (progressive && res_iter >= half_end) {
                for (auto& v : scene.train_views) {
                    v.image_chw_half = igs_metal::MetalBuffer{};
                    v.mask_chw_half = igs_metal::MetalBuffer{};
                    v.depth_f32_half = igs_metal::MetalBuffer{};
                }
                released_h = true;
            }
            if (res_iter >= cfg.densify_until_iter) {
                released_st = true;
            }
        }

        const uint32_t start_iter = resume_path.empty() ? 1u : (res_iter + 1u);
        for (uint32_t iter = start_iter; iter <= cfg.iterations; ++iter) @autoreleasepool {
            rast.set_sh_degree(igs_metal::sh_degree_at_iter(iter, cfg));
            rast.set_compact_box_mult(igs_metal::compact_box_mult_at_iter(iter, cfg));

            int lvl = 0;
            uint32_t B = cfg.batch_size;
            if (progressive) {
                if (iter <= quarter_end) {
                    lvl = 2;
                    if (!batch_size_explicit) B = 4u;
                } else if (iter <= half_end) {
                    lvl = 1;
                    if (!batch_size_explicit) B = 2u;
                } else {
                    lvl = 0;
                    if (!batch_size_explicit) B = 1u;
                }
            }
            if (prev_lvl != -1 && prev_lvl != lvl) {
                trainer.flush_async();
                st_maps[prev_lvl].clear();
                st_maps[prev_lvl].shrink_to_fit();
            }
            prev_lvl = lvl;
            if (progressive && !released_q && iter > quarter_end) {
                trainer.flush_async();
                for (auto& v : scene.train_views) {
                    v.image_chw_quarter = igs_metal::MetalBuffer{};
                    v.mask_chw_quarter = igs_metal::MetalBuffer{};
                    v.depth_f32_quarter = igs_metal::MetalBuffer{};
                }
                released_q = true;
            }
            if (progressive && !released_h && iter > half_end) {
                trainer.flush_async();
                for (auto& v : scene.train_views) {
                    v.image_chw_half = igs_metal::MetalBuffer{};
                    v.mask_chw_half = igs_metal::MetalBuffer{};
                    v.depth_f32_half = igs_metal::MetalBuffer{};
                }
                released_h = true;
            }
            if (!released_st && iter > cfg.densify_until_iter) {
                trainer.flush_async();
                for (auto& st : st_maps) { st.clear(); st.shrink_to_fit(); }
                released_st = true;
            }
            B = std::min<uint32_t>(B, static_cast<uint32_t>(scene.train_views.size()));
            if (B == 1u) trainer.release_batch_accumulators();

            igs_metal::AdamConfig ac{};
            ac.lr_xyz = igs_metal::exp_lr_decay(iter, cfg.iterations, cfg.position_lr_init, cfg.position_lr_final)
                      * static_cast<float>(scene.cameras_extent);
            ac.lr_scales = igs_metal::exp_lr_decay(iter, cfg.iterations, cfg.scaling_lr_init, cfg.scaling_lr_final);
            ac.lr_rotations = igs_metal::exp_lr_decay(iter, cfg.iterations, cfg.rotation_lr_init, cfg.rotation_lr_final);
            ac.lr_opacities = cfg.opacity_lr;
            ac.lr_sh_dc = cfg.feature_lr;
            ac.lr_sh_rest = cfg.feature_rest_lr;
            ac.beta1 = cfg.adam_beta1;
            ac.beta2 = cfg.adam_beta2;
            ac.eps = cfg.adam_eps;
            ac.scale_reg = (iter <= cfg.densify_until_iter) ? cfg.lambda_scale_reg : 0.0f;
            if (cfg.continuous_opacity_decay && cfg.lambda_opacity_reg > 0.0f) {
                const float decay_t = (cfg.densify_until_iter > 0u)
                    ? std::clamp(float(iter) / float(cfg.densify_until_iter), 0.0f, 1.0f) : 1.0f;
                ac.opacity_reg = (iter <= cfg.densify_until_iter)
                    ? (cfg.lambda_opacity_reg * (1.0f - decay_t)) : 0.0f;
            } else {
                ac.opacity_reg = cfg.lambda_opacity_reg;
            }
            ac.appearance_lr = cfg.appearance_lr;
            ac.appearance_reg = cfg.appearance_reg;
            ac.bilagrid_lr = cfg.bilagrid_lr;
            ac.bilagrid_tv = cfg.bilagrid_tv;

            std::vector<size_t> batch_ids;
            std::vector<uint32_t> view_ids_u32;
            std::vector<igs_metal::CameraParams> batch_cams;
            std::vector<igs_metal::ViewImageCache::Handle> batch_handles;
            std::vector<const igs_metal::MetalBuffer*> batch_targets;
            std::vector<const igs_metal::MetalBuffer*> batch_masks;
            std::vector<const igs_metal::MetalBuffer*> batch_depths;
            std::vector<uint32_t> batch_vp;
            std::vector<uint32_t> batch_w, batch_h;
            batch_ids.reserve(B); view_ids_u32.reserve(B); batch_cams.reserve(B);
            batch_handles.reserve(B);
            batch_targets.reserve(B); batch_masks.reserve(B); batch_depths.reserve(B);
            batch_vp.reserve(B);
            batch_w.reserve(B); batch_h.reserve(B);

            const bool use_depth_iter = (cfg.lambda_depth > 0.0f && scene.depth_view_count > 0u);
            const bool record_freq = (iter <= cfg.densify_until_iter && iter % cfg.freq_stats_interval == 0);
            if (record_freq) trainer.flush_async();
            for (uint32_t b = 0; b < B; ++b) {
                const size_t vi = view_dist(rng);
                const auto& v = scene.train_views[vi];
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
                    batch_handles.push_back(img_cache.acquire_full_res(ctx, v));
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

            igs_metal::BatchOptions opts{};
            opts.masks = &batch_masks;
            opts.depths = use_depth_iter ? &batch_depths : nullptr;
            if (use_depth_iter) {
                opts.depth_cfg.lambda_depth = (cfg.depth_decay < 1.0f && cfg.depth_decay > 0.0f)
                    ? igs_metal::exp_lr_decay(iter, cfg.iterations, cfg.lambda_depth, cfg.lambda_depth * cfg.depth_decay)
                    : cfg.lambda_depth;
                opts.depth_cfg.mode = static_cast<igs_metal::DepthMode>(cfg.depth_mode);
                opts.depth_cfg.min_depth = cfg.depth_min;
            }
            opts.valid_pixels = &batch_vp;
            opts.view_ids = (cfg.use_bilagrid || cfg.use_appearance) ? &view_ids_u32 : nullptr;
            opts.lambda_normal = (cfg.lambda_normal > 0.0f && iter >= cfg.normal_from_iter) ? cfg.lambda_normal : 0.0f;
            opts.lambda_distort = (cfg.lambda_distort > 0.0f && iter >= cfg.distort_from_iter) ? cfg.lambda_distort : 0.0f;
            const bool use_pose_iter = (cfg.opt_poses || cfg.opt_pp) && pose_opt.initialized() && iter >= cfg.pose_from_iter;
            std::vector<std::array<float, 6>> pose_grads;
            std::vector<std::array<float, 2>> pp_grads;
            opts.compute_pose_grads = use_pose_iter;
            opts.out_pose_grads = (use_pose_iter && cfg.opt_poses) ? &pose_grads : nullptr;
            opts.out_pp_grads = (use_pose_iter && cfg.opt_pp) ? &pp_grads : nullptr;
            const uint32_t ema_start_iter = static_cast<uint32_t>(std::ceil(double(cfg.iterations) * double(cfg.ema_start_fraction)));
            opts.update_ema = cfg.ema_final && iter > cfg.densify_until_iter && iter >= ema_start_iter;
            opts.ema_decay = cfg.ema_decay;
            opts.fuse_single_view = !record_freq;
            opts.async_pipeline = cfg.async_pipeline && !record_freq && !use_pose_iter;
            if (opts.async_pipeline) opts.pinned_handles = std::move(batch_handles);
            if (iter <= cfg.densify_until_iter) {
                opts.encode_step_stats = [&](void* enc, uint32_t /*bv*/, uint32_t vw, uint32_t vh) {
                    density.encode_accumulate_step_stats(enc, vw, vh, trainer.active_indirect_state());
                };
            }
            if (record_freq) {
                opts.post_view_stats = [&](uint32_t bv, uint32_t vw, uint32_t vh) {
                    const size_t vi = batch_ids[bv];
                    density.accumulate_freq_stats(batch_cams[bv], vw, vh, st_maps[lvl][vi], cfg,
                                                  iter * 31u + bv * 7u, 1.0f, batch_masks[bv]);
                };
            }

            std::array<float, 3> bg_iter = bg;
            if (cfg.bg_noise > 0.0f) {
                for (int k = 0; k < 3; ++k) {
                    bg_iter[k] = std::clamp(bg[k] + bg_jitter(rng) * cfg.bg_noise, 0.0f, 1.0f);
                }
            }
            const auto res = trainer.train_batch_step_ex(
                batch_cams, batch_targets, batch_w, batch_h, bg_iter, loss_cfg, ac, opts);

            if (use_pose_iter && ((cfg.opt_poses && pose_grads.size() == batch_ids.size()) ||
                                  (cfg.opt_pp && pp_grads.size() == batch_ids.size()))) {
                const float pose_lr = cfg.opt_poses ? igs_metal::exp_lr_decay(
                    iter - cfg.pose_from_iter + 1u,
                    std::max(1u, cfg.iterations - cfg.pose_from_iter + 1u),
                    cfg.pose_lr_init, cfg.pose_lr_final) : 0.0f;
                const float lr_trans = pose_lr * static_cast<float>(scene.cameras_extent);
                const float pp_lr = cfg.opt_pp ? igs_metal::exp_lr_decay(
                    iter - cfg.pose_from_iter + 1u,
                    std::max(1u, cfg.iterations - cfg.pose_from_iter + 1u),
                    cfg.pp_lr_init, cfg.pp_lr_final) : 0.0f;
                const std::array<float, 6> zero_pg{};
                for (size_t b = 0; b < batch_ids.size(); ++b) {
                    const uint32_t vi = static_cast<uint32_t>(batch_ids[b]);
                    auto& tv = scene.train_views[vi];
                    std::array<float, 2> scaled_pp{};
                    const std::array<float, 2>* pp_ptr = nullptr;
                    if (cfg.opt_pp && b < pp_grads.size() && tv.width > 0u && tv.height > 0u) {
                        scaled_pp[0] = pp_grads[b][0] * (float(batch_w[b]) / float(tv.width));
                        scaled_pp[1] = pp_grads[b][1] * (float(batch_h[b]) / float(tv.height));
                        pp_ptr = &scaled_pp;
                    }
                    pose_opt.step_view(vi, cfg.opt_poses ? pose_grads[b] : zero_pg,
                                       pose_lr, lr_trans, cfg.pose_reg,
                                       tv, all_train_cams[vi], pp_ptr, pp_lr,
                                       cfg.gravity_reg, &scene.world_gravity);
                }
            }

            const bool in_density = (iter >= cfg.densify_from_iter && iter <= cfg.densify_until_iter);
            bool topology_changed = false;
            if (cfg.use_mcmc) {
                if (in_density && iter % cfg.mcmc_interval == 0) {
                    trainer.flush_async();
                    const auto ds = density.run_mcmc_step(cfg, iter * 7919u + 13u);
                    if (ds.cloned) { density.reorder_morton(); topology_changed = true; }
                }
                if (iter <= cfg.densify_until_iter && cfg.mcmc_noise_lr > 0.0f) {
                    trainer.flush_async();
                    density.inject_mcmc_noise(ac.lr_xyz, cfg.mcmc_noise_lr, iter * 104729u + 17u, cfg.mcmc_min_opacity);
                }
            } else {
                if (in_density && iter % cfg.structure_densification_interval == 0) {
                    trainer.flush_async();
                    const auto ds = density.run_structure_densify(cfg, static_cast<float>(scene.cameras_extent));
                    if (ds.cloned || ds.split_children || ds.pruned) { density.reorder_morton(); topology_changed = true; }
                } else if (in_density && iter % cfg.densification_interval == 0) {
                    trainer.flush_async();
                    if (cfg.replace_dead_splats) {
                        density.replace_dead_splats_step(cfg, iter * 4099u + 7u);
                    }
                    const auto ds = density.run_long_axis_split(cfg, static_cast<float>(scene.cameras_extent), true, true);
                    if (ds.split_children || ds.pruned) { density.reorder_morton(); topology_changed = true; }
                }
                if (in_density && cfg.opacity_reset_after_structure_densify > 0 &&
                    iter > cfg.opacity_reset_after_structure_densify &&
                    (iter - cfg.opacity_reset_after_structure_densify) % cfg.structure_densification_interval == 0) {
                    trainer.flush_async();
                    density.apply_opacity_decay(cfg.opacity_reset_decay);
                }
                if (std::find(cfg.prune_iterations.begin(), cfg.prune_iterations.end(), iter) != cfg.prune_iterations.end()) {
                    trainer.flush_async();
                    density.run_prune(cfg.prune_min_opacity,
                                      cfg.prune_max_scale > 0.0f ? cfg.prune_max_scale * float(scene.cameras_extent) : 0.0f);
                    density.reorder_morton();
                    topology_changed = true;
                }
            }
            if (cfg.visual_hull_cull && cfg.visual_hull_every > 0u &&
                scene.masked_view_count >= 2u &&
                ((iter >= 300u && iter <= cfg.densify_until_iter && iter % cfg.visual_hull_every == 0u) ||
                 (iter == static_cast<uint32_t>(float(cfg.iterations) * 0.90f)))) {
                trainer.flush_async();
                const auto vh = density.run_visual_hull_prune(
                    scene.train_views, &img_cache, 24u, cfg.visual_hull_ratio, cfg.visual_hull_margin_px);
                if (vh.pruned > 0u) {
                    density.reorder_morton();
                    topology_changed = true;
                    std::printf("  [VisualHull iter=%u] pruned %u background floaters -> %u\n",
                                iter, vh.pruned, vh.count_after);
                }
            }
            if (cfg.use_mip_splatting &&
                (topology_changed || (iter <= mip_freeze_iter && iter <= cfg.densify_until_iter && iter % 100 == 0))) {
                trainer.flush_async();
                recompute_3d_filter();
            }

            if (iter == start_iter || iter % 100 == 0 || iter == cfg.iterations) {
                trainer.flush_async();
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_init).count();
                std::printf("[%4u/%4u] loss=%.5f  gaussians=%u  sh=%u  cbm=%.2f  lvl=%d  bs=%u  train_t=%.2fs\n",
                            iter, cfg.iterations, trainer.last_completed_loss(),
                            rast.gaussian_count(), rast.sh_degree(), rast.compact_box_mult(),
                            lvl, B, elapsed);
                (void)res;
            }
            if (eval_every > 0u && !scene.test_views.empty() &&
                (iter % eval_every == 0u || iter == cfg.iterations)) {
                trainer.flush_async();
                const EvalMetrics em = eval_views_metrics(ctx, rast, trainer, img_cache, scene.test_views, bg);
                std::printf("  [EVAL iter=%u] test_PSNR=%.2f dB  test_SSIM=%.4f (%zu views)\n",
                            iter, em.psnr, em.ssim, em.evaluated_views);
                std::fflush(stdout);
            }
        }

        trainer.flush_async();
        if (cfg.ema_final && trainer.ema_initialized()) {
            trainer.apply_ema_scales_opacity();
        }
        const auto t_trained = std::chrono::steady_clock::now();
        const EvalMetrics train_m = eval_views_metrics(ctx, rast, trainer, img_cache, scene.train_views, bg);
        const EvalMetrics test_m = eval_views_metrics(ctx, rast, trainer, img_cache, scene.test_views, bg);

        const double load_s = std::chrono::duration<double>(t_loaded - t_start).count();
        const double init_s = std::chrono::duration<double>(t_init - t_loaded).count();
        const double train_s = std::chrono::duration<double>(t_trained - t_init).count();
        const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        std::printf("\nTraining complete (final gaussians=%u, peak_rss=%.1f MB)\n",
                    rast.gaussian_count(), peak_rss_mb());
        const double train_iters_run = (cfg.iterations >= start_iter) ? double(cfg.iterations - start_iter + 1u) : 0.0;
        std::printf("  Timings   : load=%.2fs  init=%.2fs  train=%.2fs (%.1f it/s)  total=%.2fs\n",
                    load_s, init_s, train_s, train_s > 0.0 ? train_iters_run / train_s : 0.0, total_s);
        std::printf("  Train     : PSNR=%.2f dB  SSIM=%.4f (%zu views)\n",
                    train_m.psnr, train_m.ssim, train_m.evaluated_views);
        if (!scene.test_views.empty()) {
            std::printf("  Test      : PSNR=%.2f dB  SSIM=%.4f (%zu views)\n",
                        test_m.psnr, test_m.ssim, test_m.evaluated_views);
            if (rast.sh_degree() > 0u && rast.sh_rest_is_float()) {
                rast.switch_to_quantized_sh_rest();
                const EvalMetrics q_test_m = eval_views_metrics(ctx, rast, trainer, img_cache, scene.test_views, bg);
                const double fp32_mb = double(rast.gaussian_count()) * 180.0 / (1024.0 * 1024.0);
                const double q_mb = double(rast.sh_rest_q_bytes()) / (1024.0 * 1024.0);
                std::printf("  Quant SH  : PSNR=%.2f dB  SSIM=%.4f  (%.1f MB -> %.1f MB, %.2fx)\n",
                            q_test_m.psnr, q_test_m.ssim, fp32_mb, q_mb, q_mb > 0.0 ? fp32_mb / q_mb : 0.0);
                rast.switch_to_float_sh_rest();
            }
        }

        igs_metal::save_instantgs_metadata(model_path, scene, rast.compact_box_mult(), cfg.white_background, load_opts.eval_split);
        const std::string iter_dir = model_path + "/point_cloud/iteration_" + std::to_string(cfg.iterations);
        const std::string ply_out = iter_dir + "/point_cloud.ply";
        trainer.export_ply(ply_out);
        const double ply_mb = double(std::filesystem::file_size(ply_out)) / (1024.0 * 1024.0);
        std::printf("Saved checkpoint to %s (%.2f MB)\n", ply_out.c_str(), ply_mb);
        if (save_resume) {
            const std::string opt_out = iter_dir + "/optimizer.bin";
            trainer.save_optimizer_state(opt_out, (cfg.opt_poses || cfg.opt_pp) ? &scene.train_views : nullptr, &scene.train_views);
            const double opt_mb = double(std::filesystem::file_size(opt_out)) / (1024.0 * 1024.0);
            std::printf("Saved optimizer state to %s (%.2f MB)\n", opt_out.c_str(), opt_mb);
        }
        igs_metal::OwnedGaussianData decimated_data;
        igs_metal::ExportGaussianData decimated_view{};
        const bool use_decimated = (decimate_count > 0u && decimate_count < rast.gaussian_count());
        if (use_decimated && (!export_splat_path.empty() || !export_spz_path.empty() || !export_sog_path.empty())) {
            const auto t_d0 = std::chrono::steady_clock::now();
            const uint32_t P = rast.gaussian_count();
            const bool has_f3d = rast.has_filter_3d();
            const bool is_2dgs = rast.is_2dgs();
            std::vector<float> sc_baked, op_baked;
            if (has_f3d || is_2dgs) {
                const float* sc_raw = rast.scales_raw_buf().data_as<float>();
                const float* op_raw = rast.opacities_buf().data_as<float>();
                const float* f3d = has_f3d ? rast.filter_3d_var_buf().data_as<float>() : nullptr;
                sc_baked.resize(size_t(P) * 3u);
                if (has_f3d) op_baked.resize(P);
                for (uint32_t i = 0; i < P; ++i) {
                    const float s3d_sq = has_f3d ? std::max(f3d[i], 0.0f) : 0.0f;
                    float c3d = 1.0f;
                    const uint32_t n_axes = is_2dgs ? 2u : 3u;
                    for (uint32_t k = 0; k < n_axes; ++k) {
                        const float sr = std::exp(sc_raw[3u * i + k]);
                        if (has_f3d && s3d_sq > 0.0f) {
                            const float se = std::sqrt(sr * sr + s3d_sq);
                            sc_baked[3u * i + k] = std::log(std::max(se, 1.0e-12f));
                            c3d *= (sr / se);
                        } else {
                            sc_baked[3u * i + k] = sc_raw[3u * i + k];
                        }
                    }
                    if (is_2dgs) {
                        sc_baked[3u * i + 2u] = std::min(
                            -12.0f, std::min(sc_baked[3u * i + 0u], sc_baked[3u * i + 1u]) - 6.0f);
                    }
                    if (has_f3d) {
                        const float sig = 1.0f / (1.0f + std::exp(-op_raw[i]));
                        const float sig_b = std::clamp(sig * c3d, 1.0e-6f, 1.0f - 1.0e-6f);
                        op_baked[i] = std::log(sig_b / (1.0f - sig_b));
                    }
                }
            }
            igs_metal::ExportGaussianData src{};
            src.count = P;
            src.sh_degree = rast.sh_degree();
            src.means3D = rast.means3D_buf().data_as<float>();
            src.scales_raw = sc_baked.empty() ? rast.scales_raw_buf().data_as<float>() : sc_baked.data();
            src.rotations = rast.rotations_buf().data_as<float>();
            src.opacities = op_baked.empty() ? rast.opacities_buf().data_as<float>() : op_baked.data();
            src.sh_dc = rast.sh_dc_buf().data_as<float>();
            src.sh_rest_f = (rast.sh_rest_is_float() && rast.sh_degree() > 0u) ? rast.sh_rest_f_buf().data_as<float>() : nullptr;
            src.model = cfg.use_2dgs ? "2dgs" : (cfg.use_mip_splatting ? "antialiased" : "");
            igs_metal::decimate_gaussians(src, decimate_count, decimated_data, &ctx);
            size_t over_unity = 0;
            for (float a : decimated_data.opacity_linear) {
                if (a > 1.0f) ++over_unity;
            }
            decimated_view.count = decimated_data.count;
            decimated_view.sh_degree = decimated_data.sh_degree;
            decimated_view.means3D = decimated_data.means3D.data();
            decimated_view.scales_raw = decimated_data.scales_raw.data();
            decimated_view.rotations = decimated_data.rotations.data();
            decimated_view.opacities = decimated_data.opacities.data();
            decimated_view.opacity_linear = decimated_data.opacity_linear.empty() ? nullptr : decimated_data.opacity_linear.data();
            decimated_view.sh_dc = decimated_data.sh_dc.data();
            decimated_view.sh_rest_f = decimated_data.sh_rest_f.empty() ? nullptr : decimated_data.sh_rest_f.data();
            decimated_view.model = decimated_data.model;
            const double d_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count();
            std::printf("Decimated Gaussians: %u -> %u (over-unity A>1: %zu) in %.2fs\n",
                        src.count, decimated_data.count, over_unity, d_s);
        }

        if (!export_splat_path.empty()) {
            if (use_decimated) igs_metal::export_splat(export_splat_path, decimated_view);
            else trainer.export_splat(export_splat_path);
            const double mb = double(std::filesystem::file_size(export_splat_path)) / (1024.0 * 1024.0);
            std::printf("Exported .splat to %s (%.2f MB, %.2fx vs PLY)\n",
                        export_splat_path.c_str(), mb, mb > 0.0 ? ply_mb / mb : 0.0);
        }
        if (!export_spz_path.empty()) {
            if (use_decimated) igs_metal::export_spz(export_spz_path, decimated_view);
            else trainer.export_spz(export_spz_path);
            const double mb = double(std::filesystem::file_size(export_spz_path)) / (1024.0 * 1024.0);
            std::printf("Exported .spz to %s (%.2f MB, %.2fx vs PLY)\n",
                        export_spz_path.c_str(), mb, mb > 0.0 ? ply_mb / mb : 0.0);
        }
        if (!export_sog_path.empty()) {
            const auto t_s0 = std::chrono::steady_clock::now();
            if (use_decimated) {
                igs_metal::SogExportOptions sopts{};
                sopts.sh_palette_size = sog_palette;
                sopts.gpu_ctx = &ctx;
                igs_metal::export_sog(export_sog_path, decimated_view, sopts);
            } else {
                trainer.export_sog(export_sog_path, sog_palette);
            }
            const double s_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s0).count();
            double bytes = 0.0;
            if (std::filesystem::is_directory(export_sog_path)) {
                for (const auto& entry : std::filesystem::directory_iterator(export_sog_path)) {
                    if (entry.is_regular_file()) bytes += double(entry.file_size());
                }
            } else if (std::filesystem::is_regular_file(export_sog_path)) {
                bytes = double(std::filesystem::file_size(export_sog_path));
            }
            const double mb = bytes / (1024.0 * 1024.0);
            std::printf("Exported .sog (v3) to %s (%.2f MB, %.2fx vs PLY) in %.2fs\n",
                        export_sog_path.c_str(), mb, mb > 0.0 ? ply_mb / mb : 0.0, s_s);
        }
        if (!export_mesh_path.empty() || !export_usdz_path.empty()) {
            igs_metal::TSDFExtractConfig mcfg{};
            mcfg.resolution = mesh_res;
            mcfg.max_views = mesh_views;
            mcfg.target_faces = (mesh_faces > 0u) ? mesh_faces : (mesh_texture ? 50000u : 0u);
            mcfg.bake_texture = mesh_texture;
            mcfg.atlas_res = mesh_atlas_res;
            mcfg.photo_project = !no_photo_bake;
            mcfg.bg = bg;
            std::vector<igs_metal::ViewImageCache::Handle> pv_handles;
            std::vector<igs_metal::PhotoBakeView> pviews;
            if (mcfg.bake_texture && mcfg.photo_project && !scene.train_views.empty()) {
                const uint32_t nv = static_cast<uint32_t>(scene.train_views.size());
                const uint32_t ns = std::min(nv, std::max(1u, mcfg.photo_views));
                pv_handles.reserve(ns);
                pviews.reserve(ns);
                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t vi = (ns == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (nv - 1u)) / (ns - 1u));
                    const auto& tv = scene.train_views[vi];
                    auto h = img_cache.acquire_full_res(ctx, tv);
                    if (!h.img || !h.img->valid()) continue;
                    igs_metal::PhotoBakeView pv{};
                    pv.cam = tv.camera;
                    pv.width = tv.width;
                    pv.height = tv.height;
                    pv.rgb_chw_u8 = h.img->data_as<uint8_t>();
                    pv.mask_u8 = (h.mask && h.mask->valid()) ? h.mask->data_as<uint8_t>() : nullptr;
                    pv_handles.push_back(std::move(h));
                    pviews.push_back(pv);
                }
            }
            const auto t_m0 = std::chrono::steady_clock::now();
            const auto mesh = igs_metal::extract_tsdf_mesh(
                ctx, rast, all_train_cams, all_train_w, all_train_h, mcfg,
                pviews.empty() ? nullptr : &pviews);
            pv_handles.clear();
            const double m_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_m0).count();
            std::printf("Extracted TSDF mesh (res=%u, views=%u%s%s): %zu verts, %zu tris in %.2fs\n",
                        mesh_res, std::min<uint32_t>(mesh_views, uint32_t(all_train_cams.size())),
                        mcfg.target_faces > 0u ? (", qem=" + std::to_string(mcfg.target_faces)).c_str() : "",
                        mcfg.bake_texture ? (", atlas=" + std::to_string(mcfg.atlas_res)).c_str() : "",
                        mesh.positions.size(), mesh.faces.size(), m_s);
            if (!export_mesh_path.empty()) {
                igs_metal::export_mesh_auto(export_mesh_path, mesh);
                const double mb = double(std::filesystem::file_size(export_mesh_path)) / (1024.0 * 1024.0);
                std::printf("Exported mesh to %s (%.2f MB)\n", export_mesh_path.c_str(), mb);
            }
            if (!export_usdz_path.empty()) {
                igs_metal::export_mesh_usdz(export_usdz_path, mesh);
                const double mb = double(std::filesystem::file_size(export_usdz_path)) / (1024.0 * 1024.0);
                std::printf("Exported .usdz to %s (%.2f MB)\n", export_usdz_path.c_str(), mb);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "instantgs-train: " << e.what() << "\n";
        return 1;
    }
}
