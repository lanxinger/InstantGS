#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/camera_pose_optimizer.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

namespace igs_metal {

// Encapsulates a zero-copy unified-memory training session shared directly with
// MetalRasterizer so instantgs-viewer can render live progress with zero copies.
class LiveTrainSession {
public:
    struct EvalSample {
        uint32_t iteration = 0;
        float test_psnr = 0.0f;
        float test_ssim = 0.0f;
        size_t test_views = 0;
    };

    LiveTrainSession(
        MetalContext& ctx,
        MetalRasterizer& rast,
        ColmapScene&& scene,
        const TrainConfig& cfg,
        bool progressive = true,
        bool fp16_sh_moments = true,
        bool eval_split = false,
        bool batch_size_explicit = false,
        size_t image_cache_mb = 0,
        const std::string& resume_path = "",
        bool save_resume = false,
        uint32_t eval_every = 0);

    bool step(uint32_t num_steps = 1);

    void save_checkpoint(const std::string& model_dir) const;
    void export_splat(const std::string& path) const;
    void export_spz(const std::string& path, uint8_t fractional_bits = 12) const;
    void export_sog(const std::string& path, uint32_t sh_palette_size = 0) const;

    const ColmapScene& scene() const { return scene_; }
    const TrainConfig& config() const { return cfg_; }
    const std::array<float, 3>& background() const { return bg_; }
    uint32_t iteration() const { return iter_; }
    uint32_t max_iterations() const { return cfg_.iterations; }
    uint32_t gaussian_count() const { return rast_.gaussian_count(); }
    uint32_t sh_degree() const { return rast_.sh_degree(); }
    int last_level() const { return last_lvl_; }
    uint32_t last_batch_size() const { return last_bs_; }
    float last_loss() const { return last_loss_; }
    float last_psnr() const { return last_psnr_; }
    bool resumed() const { return resumed_; }
    bool save_resume() const { return save_resume_; }
    uint32_t start_iteration() const { return start_iter_; }
    const std::vector<EvalSample>& eval_history() const { return eval_history_; }
    double train_elapsed_s() const { return train_elapsed_s_; }
    bool is_finished() const { return iter_ >= cfg_.iterations; }
    MetalTrainer& trainer() { return *trainer_; }
    ViewImageCache& image_cache() { return img_cache_; }

private:
    void ensure_st_view(int lvl, size_t vi, const MetalBuffer& img_buf, uint32_t vw, uint32_t vh,
                        const MetalBuffer* mask_buf);
    void recompute_3d_filter();
    void run_periodic_eval();

    MetalContext& ctx_;
    MetalRasterizer& rast_;
    ColmapScene scene_;
    TrainConfig cfg_;
    bool progressive_ = true;
    bool eval_split_ = false;
    bool batch_size_explicit_ = false;
    bool save_resume_ = false;
    bool resumed_ = false;
    uint32_t start_iter_ = 0;
    uint32_t eval_every_ = 0;
    std::vector<EvalSample> eval_history_;
    ViewImageCache img_cache_;
    std::vector<CameraParams> all_train_cams_;
    std::vector<uint32_t> all_train_w_;
    std::vector<uint32_t> all_train_h_;

    std::array<float, 3> bg_{0.0f, 0.0f, 0.0f};
    LossConfig loss_cfg_{};
    std::unique_ptr<MetalTrainer> trainer_;
    std::unique_ptr<DensityManager> density_;
    CameraPoseOptimizer pose_opt_;
    std::array<std::vector<MetalBuffer>, 3> st_maps_;
    std::mt19937 rng_;
    std::uniform_int_distribution<size_t> view_dist_;

    uint32_t iter_ = 0;
    int last_lvl_ = 0;
    uint32_t last_bs_ = 1;
    float last_loss_ = 0.0f;
    float last_psnr_ = 0.0f;
    double train_elapsed_s_ = 0.0;
    bool released_q_ = false;
    bool released_h_ = false;
    bool released_st_ = false;
};

}  // namespace igs_metal
