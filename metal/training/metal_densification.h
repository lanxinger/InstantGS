#pragma once

#include <cstdint>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

namespace igs_metal {

struct DensityEventStats {
    uint32_t count_before = 0;
    uint32_t count_after = 0;
    uint32_t cloned = 0;
    uint32_t split_children = 0;
    uint32_t pruned = 0;
};

// Manages evidence-guided densification, long-axis splitting, pruning, opacity decay,
// dynamic Adam-preserving compaction, and 63-bit Morton reordering on Apple Silicon.
class DensityManager {
public:
    DensityManager(MetalContext& ctx, MetalRasterizer& rast, MetalTrainer& trainer);
    ~DensityManager() = default;

    void reset_stats();
    void reset_freq_stats();

    void encode_accumulate_step_stats(void* encoder, uint32_t width, uint32_t height,
                                      const MetalBuffer* indirect_state = nullptr);
    void accumulate_step_stats(uint32_t width, uint32_t height, void* external_cmd_buf = nullptr);
    void accumulate_freq_stats(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const MetalBuffer& st_map,
        const TrainConfig& cfg,
        uint32_t seed,
        float scale_modifier = 1.0f,
        const MetalBuffer* mask_u8 = nullptr);

    DensityEventStats run_long_axis_split(
        const TrainConfig& cfg,
        float scene_extent,
        bool opacity_gate,
        bool prune_after = true);

    DensityEventStats run_structure_densify(
        const TrainConfig& cfg,
        float scene_extent);

    DensityEventStats run_prune(
        float min_opacity,
        float max_scale_world);

    // Wave 23: Projects Gaussians into sampled masked views and prunes background floaters outside silhouette.
    DensityEventStats run_visual_hull_prune(
        const std::vector<ColmapView>& views,
        ViewImageCache* cache = nullptr,
        uint32_t max_views = 24,
        float outside_ratio = 0.25f,
        float margin_px = 4.0f);

    void apply_opacity_decay(float decay);
    void reorder_morton();
    // Wave 9: 3DGS-MCMC dead-splat relocation, budget-controlled growth & opacity-gated noise.
    DensityEventStats run_mcmc_step(const TrainConfig& cfg, uint32_t seed);
    void inject_mcmc_noise(float lr_xyz, float noise_lr, uint32_t seed,
                           float opacity_thresh = 0.005f, float sharpness = 100.0f);
    // Wave 13: Brush-style dead-splat slot replacement via mass-conserving 2-way splits.
    DensityEventStats replace_dead_splats_step(const TrainConfig& cfg, uint32_t seed);
    const MetalBuffer& densification_stats_buf() const { return densification_stats_; }

private:
    void ensure_capacity(uint32_t cap);
    uint32_t compact_all(
        uint32_t total_count,
        const MetalBuffer& keep_flags,
        const MetalBuffer& reset_moment_mask,
        bool apply_zero_mask);

    MetalContext& ctx_;
    MetalRasterizer& rast_;
    MetalTrainer& trainer_;

    uint32_t stats_capacity_ = 0;
    MetalBuffer densification_stats_;
    MetalBuffer freq_stats_;
    MetalBuffer flags_a_;
    MetalBuffer flags_b_;
    MetalBuffer flags_c_;
    MetalBuffer offsets_a_;
    MetalBuffer offsets_b_;
    MetalBuffer reset_mask_;
    MetalBuffer morton_codes_;
    MetalBuffer morton_indices_;
    MetalBuffer dummy_mask_;
};

}  // namespace igs_metal
