#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_knn.h"
#include "metal/training/metal_structure_tensor.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "instantgs-train -s SOURCE_PATH -m MODEL_PATH [-i images] [-r RES] "
    "[--iterations N] [--eval] [--white_background] [--compact_box_mult M] "
    "[--lambda_dssim D] [--max_gaussians K] [--batch_size B]";

constexpr float kShC0 = 0.28209479177387814f;

float eval_views_psnr(
    igs_metal::MetalRasterizer& rast,
    igs_metal::MetalTrainer& trainer,
    const std::vector<igs_metal::ColmapView>& views,
    const std::array<float, 3>& bg) {
    if (views.empty()) return 0.0f;
    double sum_psnr = 0.0;
    for (const auto& v : views) {
        rast.forward_training(v.camera, v.width, v.height, bg, 1.0f, trainer.pred_buf());
        const size_t N = static_cast<size_t>(v.width) * v.height * 3u;
        const float* p = trainer.pred_buf().data_as<float>();
        const float* t = v.image_chw.data_as<float>();
        double mse = 0.0;
        for (size_t i = 0; i < N; ++i) {
            const double d = double(p[i]) - double(t[i]);
            mse += d * d;
        }
        mse /= double(N);
        sum_psnr += mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
    }
    return static_cast<float>(sum_psnr / double(views.size()));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string source_path, model_path, images_dir = "images";
        int resolution = -1;
        bool eval_split = false;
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
                images_dir = next();
            } else if (a == "-r" || a == "--resolution") {
                resolution = std::stoi(next());
            } else if (a == "--iterations") {
                cfg.iterations = static_cast<uint32_t>(std::stoi(next()));
            } else if (a == "--eval") {
                eval_split = true;
            } else if (a == "--white_background" || a == "-w") {
                cfg.white_background = true;
            } else if (a == "--compact_box_mult") {
                cfg.compact_box_mult = std::stof(next());
            } else if (a == "--lambda_dssim") {
                cfg.lambda_dssim = std::stof(next());
                cfg.lambda_l1 = 1.0f - cfg.lambda_dssim;
            } else if (a == "--max_gaussians") {
                cfg.max_gaussians = static_cast<uint32_t>(std::stoi(next()));
            } else if (a == "--batch_size") {
                cfg.batch_size = static_cast<uint32_t>(std::clamp(std::stoi(next()), 1, 8));
            } else {
                throw std::runtime_error("Unrecognized argument: " + a);
            }
        }
        if (source_path.empty() || model_path.empty()) {
            std::cerr << kUsage << "\n";
            return 2;
        }

        const auto t_start = std::chrono::steady_clock::now();
        igs_metal::MetalContext ctx;
        igs_metal::MetalRasterizer rast(ctx);

        std::printf("InstantGS Metal Trainer on %s\n", ctx.device_name().c_str());
        auto scene = igs_metal::load_colmap_scene(ctx, source_path, images_dir, resolution, eval_split);
        const uint32_t init_P = static_cast<uint32_t>(scene.points_xyz.size() / 3u);
        std::printf("Loaded COLMAP scene: %zu train views, %zu test views, %u SfM points, extent=%.3f\n",
                    scene.train_views.size(), scene.test_views.size(), init_P, scene.cameras_extent);

        if (init_P == 0u || scene.train_views.empty()) {
            throw std::runtime_error("COLMAP scene must have at least 1 SfM point and 1 training view");
        }

        // Precompute multi-scale structure tensor maps for training views.
        std::vector<igs_metal::MetalBuffer> st_maps(scene.train_views.size());
        for (size_t i = 0; i < scene.train_views.size(); ++i) {
            const auto& v = scene.train_views[i];
            igs_metal::compute_structure_tensor_map(ctx, v.image_chw, v.width, v.height, st_maps[i]);
        }

        // Initialize Gaussian scales from GPU 3-NN distances.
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

        igs_metal::MetalTrainer trainer(ctx, rast);
        igs_metal::DensityManager density(ctx, rast, trainer);
        const std::array<float, 3> bg = cfg.white_background ? std::array<float, 3>{1, 1, 1}
                                                             : std::array<float, 3>{0, 0, 0};
        igs_metal::LossConfig loss_cfg{cfg.lambda_l1, cfg.lambda_dssim, cfg.lambda_l2, 1e-4f, 9e-4f};

        std::mt19937 rng(42);
        std::uniform_int_distribution<size_t> view_dist(0, scene.train_views.size() - 1);

        const uint32_t W = scene.train_views[0].width;
        const uint32_t H = scene.train_views[0].height;
        const uint32_t B = std::min<uint32_t>(cfg.batch_size, static_cast<uint32_t>(scene.train_views.size()));

        for (uint32_t iter = 1; iter <= cfg.iterations; ++iter) {
            rast.set_sh_degree(igs_metal::sh_degree_at_iter(iter, cfg));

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

            std::vector<size_t> batch_ids;
            std::vector<igs_metal::CameraParams> batch_cams;
            std::vector<const igs_metal::MetalBuffer*> batch_targets;
            batch_ids.reserve(B);
            for (uint32_t b = 0; b < B; ++b) {
                const size_t vi = view_dist(rng);
                batch_ids.push_back(vi);
                batch_cams.push_back(scene.train_views[vi].camera);
                batch_targets.push_back(&scene.train_views[vi].image_chw);
            }

            const bool record_freq = (iter <= cfg.densify_until_iter && iter % cfg.freq_stats_interval == 0);
            const auto res = trainer.train_batch_step(
                batch_cams, batch_targets, W, H, bg, loss_cfg, ac,
                [&](uint32_t bv, uint32_t vw, uint32_t vh) {
                    if (iter <= cfg.densify_until_iter) {
                        density.accumulate_step_stats(vw, vh);
                    }
                    if (record_freq) {
                        const size_t vi = batch_ids[bv];
                        density.accumulate_freq_stats(batch_cams[bv], vw, vh, st_maps[vi], cfg,
                                                      iter * 31u + bv * 7u);
                    }
                });

            // Scheduled densification, opacity decay, pruning & Morton reordering.
            const bool in_density = (iter >= cfg.densify_from_iter && iter <= cfg.densify_until_iter);
            if (in_density && iter % cfg.structure_densification_interval == 0) {
                const auto ds = density.run_structure_densify(cfg, static_cast<float>(scene.cameras_extent));
                if (ds.cloned || ds.split_children || ds.pruned) density.reorder_morton();
            } else if (in_density && iter % cfg.densification_interval == 0) {
                const auto ds = density.run_long_axis_split(cfg, static_cast<float>(scene.cameras_extent), true, true);
                if (ds.split_children || ds.pruned) density.reorder_morton();
            }
            if (in_density && cfg.opacity_reset_after_structure_densify > 0 &&
                iter > cfg.opacity_reset_after_structure_densify &&
                (iter - cfg.opacity_reset_after_structure_densify) % cfg.structure_densification_interval == 0) {
                density.apply_opacity_decay(cfg.opacity_reset_decay);
            }
            if (std::find(cfg.prune_iterations.begin(), cfg.prune_iterations.end(), iter) != cfg.prune_iterations.end()) {
                density.run_prune(cfg.prune_min_opacity,
                                  cfg.prune_max_scale > 0.0f ? cfg.prune_max_scale * float(scene.cameras_extent) : 0.0f);
                density.reorder_morton();
            }

            if (iter == 1 || iter % 100 == 0 || iter == cfg.iterations) {
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::printf("[%4u/%4u] loss=%.5f  gaussians=%u  sh=%u  elapsed=%.2fs\n",
                            iter, cfg.iterations, res.loss, rast.gaussian_count(), rast.sh_degree(), elapsed);
            }
        }

        const float train_psnr = eval_views_psnr(rast, trainer, scene.train_views, bg);
        const float test_psnr = eval_views_psnr(rast, trainer, scene.test_views, bg);
        const double total_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();

        std::printf("\nTraining complete in %.2fs  (final gaussians=%u)\n", total_s, rast.gaussian_count());
        std::printf("  Train PSNR: %.2f dB (%zu views)\n", train_psnr, scene.train_views.size());
        if (!scene.test_views.empty()) {
            std::printf("  Test  PSNR: %.2f dB (%zu views)\n", test_psnr, scene.test_views.size());
        }

        igs_metal::save_instantgs_metadata(model_path, scene, cfg.compact_box_mult, cfg.white_background, eval_split);
        const std::string ply_out = model_path + "/point_cloud/iteration_" + std::to_string(cfg.iterations) + "/point_cloud.ply";
        trainer.export_ply(ply_out);
        std::printf("Saved checkpoint to %s\n", ply_out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "instantgs-train: " << e.what() << "\n";
        return 1;
    }
}
