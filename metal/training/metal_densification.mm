#include "metal/training/metal_densification.h"
#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace igs_metal {
namespace {

void zero_buf(void* dev, MetalBuffer& buf, size_t bytes) {
    buf.resize(dev, bytes);
    if (bytes > 0) std::memset(buf.data(), 0, bytes);
}

void compact_one_pair_enc(
    MetalContext& ctx, void* enc,
    MetalBuffer& param, MetalBuffer& tmp,
    const MetalBuffer& keep_flags, const MetalBuffer& keep_offs, const MetalBuffer& zero_mask,
    uint32_t src_count, uint32_t dst_count, uint32_t stride, bool apply_zero, bool is_u16 = false) {
    const size_t elem_sz = is_u16 ? sizeof(uint16_t) : sizeof(float);
    tmp.resize(ctx.mtl_device(), static_cast<size_t>(dst_count) * stride * elem_sz);
    const uint32_t az_u32 = apply_zero ? 1u : 0u;
    ctx.encode_compute(enc, is_u16 ? "compact_group_u16" : "compact_group_floats",
                       {{param.mtl_buffer(), 0},
                        {tmp.mtl_buffer(), 0},
                        {keep_flags.mtl_buffer(), 0},
                        {keep_offs.mtl_buffer(), 0},
                        {zero_mask.mtl_buffer(), 0}},
                       {{&src_count, sizeof(src_count)},
                        {&stride, sizeof(stride)},
                        {&az_u32, sizeof(az_u32)}},
                       src_count, 1, 1, 128, 1, 1, false);
}

void compact_one_pair(
    MetalContext& ctx, void* cb,
    MetalBuffer& param, MetalBuffer& tmp,
    const MetalBuffer& keep_flags, const MetalBuffer& keep_offs, const MetalBuffer& zero_mask,
    uint32_t src_count, uint32_t dst_count, uint32_t stride, bool apply_zero, bool is_u16 = false) {
    void* enc = ctx.begin_compute_encoder(cb);
    compact_one_pair_enc(ctx, enc, param, tmp, keep_flags, keep_offs, zero_mask,
                         src_count, dst_count, stride, apply_zero, is_u16);
    MetalContext::end_compute_encoder(enc);
}

void gather_one_enc(
    MetalContext& ctx, void* enc,
    MetalBuffer& src, MetalBuffer& dst,
    const MetalBuffer& order, uint32_t count, uint32_t stride, bool is_u16 = false) {
    const size_t elem_sz = is_u16 ? sizeof(uint16_t) : sizeof(float);
    dst.resize(ctx.mtl_device(), static_cast<size_t>(count) * stride * elem_sz);
    ctx.encode_compute(enc, is_u16 ? "gather_group_u16" : "gather_group_floats",
                       {{src.mtl_buffer(), 0}, {dst.mtl_buffer(), 0}, {order.mtl_buffer(), 0}},
                       {{&count, sizeof(count)}, {&stride, sizeof(stride)}},
                       count, 1, 1, 128, 1, 1, false);
}

void gather_one(
    MetalContext& ctx, void* cb,
    MetalBuffer& src, MetalBuffer& dst,
    const MetalBuffer& order, uint32_t count, uint32_t stride, bool is_u16 = false) {
    void* enc = ctx.begin_compute_encoder(cb);
    gather_one_enc(ctx, enc, src, dst, order, count, stride, is_u16);
    MetalContext::end_compute_encoder(enc);
}

}  // namespace

DensityManager::DensityManager(MetalContext& ctx, MetalRasterizer& rast, MetalTrainer& trainer)
    : ctx_(ctx), rast_(rast), trainer_(trainer) {
    dummy_mask_ = ctx_.make_buffer(4u);
    std::memset(dummy_mask_.data(), 255, 4u);
    reset_stats();
    reset_freq_stats();
}

void DensityManager::ensure_capacity(uint32_t cap) {
    if (cap <= stats_capacity_) return;
    void* dev = ctx_.mtl_device();
    densification_stats_.reserve(dev, static_cast<size_t>(cap) * sizeof(DensificationStats));
    freq_stats_.reserve(dev, static_cast<size_t>(cap) * sizeof(FreqStats));
    flags_a_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    flags_b_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    flags_c_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    offsets_a_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    offsets_b_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    reset_mask_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint8_t));
    morton_codes_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint64_t));
    morton_indices_.reserve(dev, static_cast<size_t>(cap) * sizeof(uint32_t));
    stats_capacity_ = cap;
}

void DensityManager::reset_stats() {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ensure_capacity(P);
    zero_buf(ctx_.mtl_device(), densification_stats_, static_cast<size_t>(P) * sizeof(DensificationStats));
}

void DensityManager::reset_freq_stats() {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ensure_capacity(P);
    zero_buf(ctx_.mtl_device(), freq_stats_, static_cast<size_t>(P) * sizeof(FreqStats));
}

void DensityManager::encode_accumulate_step_stats(
    void* encoder, uint32_t width, uint32_t height, const MetalBuffer* indirect_state) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ensure_capacity(P);
    densification_stats_.resize(ctx_.mtl_device(), static_cast<size_t>(P) * sizeof(DensificationStats));
    DensityStatsUniforms u{P, width, height, 0u};
    if (indirect_state != nullptr && indirect_state->valid()) {
        ctx_.encode_compute_indirect(
            encoder, "accumulate_densification_stats",
            {{rast_.visible_mask_buf().mtl_buffer(), 0},
             {trainer_.projected_grads_buf().mtl_buffer(), 0},
             {densification_stats_.mtl_buffer(), 0}},
            {{&u, sizeof(u)}},
            indirect_state->binding(offsetof(IndirectPipelineState, args_bwd_prep)),
            128, 1, 1, true);
    } else {
        ctx_.encode_compute(encoder, "accumulate_densification_stats",
                            {{rast_.visible_mask_buf().mtl_buffer(), 0},
                             {trainer_.projected_grads_buf().mtl_buffer(), 0},
                             {densification_stats_.mtl_buffer(), 0}},
                            {{&u, sizeof(u)}},
                            P, 1, 1, 128, 1, 1);
    }
}

void DensityManager::accumulate_step_stats(uint32_t width, uint32_t height, void* external_cmd_buf) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ensure_capacity(P);
    densification_stats_.resize(ctx_.mtl_device(), static_cast<size_t>(P) * sizeof(DensificationStats));
    DensityStatsUniforms u{P, width, height, 0u};

    void* cb = external_cmd_buf ? external_cmd_buf : ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "accumulate_densification_stats",
                          {{rast_.visible_mask_buf().mtl_buffer(), 0},
                           {trainer_.projected_grads_buf().mtl_buffer(), 0},
                           {densification_stats_.mtl_buffer(), 0}},
                          {{&u, sizeof(u)}},
                          P, 1, 1, 128, 1, 1);
    if (!external_cmd_buf) MetalContext::commit_and_wait(cb);
}

void DensityManager::accumulate_freq_stats(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const MetalBuffer& st_map,
    const TrainConfig& cfg,
    uint32_t seed,
    float scale_modifier,
    const MetalBuffer* mask_u8) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    ensure_capacity(P);
    freq_stats_.resize(ctx_.mtl_device(), static_cast<size_t>(P) * sizeof(FreqStats));

    const bool use_mask = (mask_u8 != nullptr && mask_u8->valid());
    FreqStatsUniforms u{};
    std::memcpy(u.viewmatrix, cam.viewmatrix, sizeof(u.viewmatrix));
    u.focal_x = static_cast<float>(width) / (2.0f * cam.tan_fovx);
    u.focal_y = static_cast<float>(height) / (2.0f * cam.tan_fovy);
    u.cx = 0.5f * static_cast<float>(width - 1u);
    u.cy = 0.5f * static_cast<float>(height - 1u);
    u.limx = IGS_FRUSTUM_GUARD * cam.tan_fovx;
    u.limy = IGS_FRUSTUM_GUARD * cam.tan_fovy;
    u.width = width;
    u.height = height;
    u.count = P;
    u.seed = seed;
    u.opacity_threshold = cfg.freq_opacity_threshold;
    u.grad_threshold = cfg.freq_grad_threshold;
    u.eta_high_threshold = cfg.eta_high_threshold;
    u.eta_low_threshold = cfg.eta_low_threshold;
    u.scale_modifier = scale_modifier;
    u.flags = (use_mask ? 1u : 0u) | (rast_.is_2dgs() ? 2u : 0u);

    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "accumulate_freq_stats",
                          {{rast_.visible_mask_buf().mtl_buffer(), 0},
                           {rast_.projected_buf().mtl_buffer(), 0},
                           {rast_.scales_raw_buf().mtl_buffer(), 0},
                           {rast_.rotations_buf().mtl_buffer(), 0},
                           {trainer_.projected_grads_buf().mtl_buffer(), 0},
                           {st_map.mtl_buffer(), 0},
                           {freq_stats_.mtl_buffer(), 0},
                           use_mask ? mask_u8->binding() : dummy_mask_.binding()},
                          {{&u, sizeof(u)}},
                          P, 1, 1, 128, 1, 1);
    MetalContext::commit_and_wait(cb);
}

void DensityManager::apply_opacity_decay(float decay) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "apply_opacity_decay",
                          {{rast_.opacities_buf().mtl_buffer(), 0}},
                          {{&decay, sizeof(decay)}, {&P, sizeof(P)}},
                          P, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb);
}

uint32_t DensityManager::compact_all(
    uint32_t total_count,
    const MetalBuffer& keep_flags,
    const MetalBuffer& reset_moment_mask,
    bool apply_zero_mask) {
    if (total_count == 0u) {
        rast_.set_gaussian_count(0u);
        return 0u;
    }
    const uint32_t survivors = rast_.exclusive_scan(
        const_cast<MetalBuffer&>(keep_flags), offsets_a_, total_count);
    if (survivors == 0u) {
        rast_.set_gaussian_count(0u);
        return 0u;
    }

    // Stage 1: compact geometry, DC, their Adam moments, and stats/freq in 1 CB.
    {
        MetalBuffer n_xyz, n_sc, n_rot, n_op, n_dc;
        MetalBuffer nm_xyz, nv_xyz, nm_sc, nv_sc, nm_rot, nv_rot, nm_op, nv_op, nm_dc, nv_dc;
        MetalBuffer n_stats, n_freq;

        void* cb = ctx_.begin_command_buffer();
        void* enc = ctx_.begin_compute_encoder(cb);
        auto cp = [&](MetalBuffer& src, MetalBuffer& dst, uint32_t stride, bool az) {
            compact_one_pair_enc(ctx_, enc, src, dst, keep_flags, offsets_a_, reset_moment_mask,
                                 total_count, survivors, stride, az);
        };
        cp(rast_.means3D_buf(),    n_xyz, 3u, false);
        cp(rast_.scales_raw_buf(), n_sc,  3u, false);
        cp(rast_.rotations_buf(),  n_rot, 4u, false);
        cp(rast_.opacities_buf(),  n_op,  1u, false);
        cp(rast_.sh_dc_buf(),      n_dc,  3u, false);

        cp(trainer_.m_means3D_buf(),   nm_xyz, 3u, apply_zero_mask);
        cp(trainer_.v_means3D_buf(),   nv_xyz, 3u, apply_zero_mask);
        cp(trainer_.m_scales_buf(),    nm_sc,  3u, apply_zero_mask);
        cp(trainer_.v_scales_buf(),    nv_sc,  3u, apply_zero_mask);
        cp(trainer_.m_rotations_buf(), nm_rot, 4u, apply_zero_mask);
        cp(trainer_.v_rotations_buf(), nv_rot, 4u, apply_zero_mask);
        cp(trainer_.m_opacities_buf(), nm_op,  1u, apply_zero_mask);
        cp(trainer_.v_opacities_buf(), nv_op,  1u, apply_zero_mask);
        cp(trainer_.m_sh_dc_buf(),     nm_dc,  3u, apply_zero_mask);
        cp(trainer_.v_sh_dc_buf(),     nv_dc,  3u, apply_zero_mask);

        n_stats.resize(ctx_.mtl_device(), static_cast<size_t>(survivors) * sizeof(DensificationStats));
        n_freq.resize(ctx_.mtl_device(), static_cast<size_t>(survivors) * sizeof(FreqStats));
        ctx_.encode_compute(enc, "compact_densification_stats",
                            {{densification_stats_.mtl_buffer(), 0},
                             {n_stats.mtl_buffer(), 0},
                             {keep_flags.mtl_buffer(), 0},
                             {offsets_a_.mtl_buffer(), 0}},
                            {{&total_count, sizeof(total_count)}},
                            total_count, 1, 1, 128, 1, 1, false);
        ctx_.encode_compute(enc, "compact_densification_stats",
                            {{freq_stats_.mtl_buffer(), 0},
                             {n_freq.mtl_buffer(), 0},
                             {keep_flags.mtl_buffer(), 0},
                             {offsets_a_.mtl_buffer(), 0}},
                            {{&total_count, sizeof(total_count)}},
                            total_count, 1, 1, 128, 1, 1, false);
        MetalContext::end_compute_encoder(enc);
        MetalContext::commit_and_wait(cb);

        rast_.means3D_buf() = std::move(n_xyz);
        rast_.scales_raw_buf() = std::move(n_sc);
        rast_.rotations_buf() = std::move(n_rot);
        rast_.opacities_buf() = std::move(n_op);
        rast_.sh_dc_buf() = std::move(n_dc);
        trainer_.m_means3D_buf() = std::move(nm_xyz);
        trainer_.v_means3D_buf() = std::move(nv_xyz);
        trainer_.m_scales_buf() = std::move(nm_sc);
        trainer_.v_scales_buf() = std::move(nv_sc);
        trainer_.m_rotations_buf() = std::move(nm_rot);
        trainer_.v_rotations_buf() = std::move(nv_rot);
        trainer_.m_opacities_buf() = std::move(nm_op);
        trainer_.v_opacities_buf() = std::move(nv_op);
        trainer_.m_sh_dc_buf() = std::move(nm_dc);
        trainer_.v_sh_dc_buf() = std::move(nv_dc);
        densification_stats_ = std::move(n_stats);
        freq_stats_ = std::move(n_freq);
    }

    // Stage 2: compact large SH buffers sequentially to minimize peak unified memory.
    const bool sh_u16 = trainer_.fp16_sh_moments();
    auto compact_swap_one = [&](MetalBuffer& target, bool az, bool is_u16) {
        if (!target.valid() || target.size_bytes() == 0u) return;
        MetalBuffer fresh;
        void* cb = ctx_.begin_command_buffer();
        compact_one_pair(ctx_, cb, target, fresh, keep_flags, offsets_a_, reset_moment_mask,
                         total_count, survivors, IGS_SH_REST_VALUES, az, is_u16);
        MetalContext::commit_and_wait(cb);
        target = std::move(fresh);
    };
    compact_swap_one(rast_.sh_rest_f_buf(), false, false);
    compact_swap_one(trainer_.m_sh_rest_buf(), apply_zero_mask, sh_u16);
    compact_swap_one(trainer_.v_sh_rest_buf(), apply_zero_mask, sh_u16);

    rast_.set_gaussian_count(survivors);
    trainer_.resize_grad_buffers(survivors);
    stats_capacity_ = std::min(stats_capacity_, survivors);
    ensure_capacity(survivors);
    ctx_.drain_residency();
    return survivors;
}

DensityEventStats DensityManager::run_long_axis_split(
    const TrainConfig& cfg,
    float scene_extent,
    bool opacity_gate,
    bool prune_after) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P == 0u) return stats;

    ensure_capacity(P);
    LongAxisSelectUniforms su{};
    su.count = P;
    su.opacity_gate = opacity_gate ? 1u : 0u;
    su.grad_threshold = cfg.densify_grad_abs_threshold * cfg.densify_grad_consistency_mult;
    su.child_opacity_scale = cfg.densify_child_opacity_scale;
    su.prune_min_opacity = cfg.densify_prune_min_opacity;
    su.score_base = 0.5f;
    su.score_weight = 0.5f;
    su.ratio_eps = 1.0e-6f;

    flags_a_.resize(ctx_.mtl_device(), static_cast<size_t>(P) * sizeof(uint32_t));
    {
        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "select_long_axis_parents",
                              {{densification_stats_.mtl_buffer(), 0},
                               {rast_.opacities_buf().mtl_buffer(), 0},
                               {flags_a_.mtl_buffer(), 0}},
                              {{&su, sizeof(su)}},
                              P, 1, 1, 256, 1, 1);
        MetalContext::commit_and_wait(cb);
    }

    uint32_t num_splits = rast_.exclusive_scan(flags_a_, offsets_a_, P);
    if (P + num_splits > cfg.max_gaussians) {
        num_splits = (cfg.max_gaussians > P) ? (cfg.max_gaussians - P) : 0u;
    }
    stats.split_children = num_splits;

    const uint32_t total = P + num_splits;
    if (num_splits > 0u) {
        void* dev = ctx_.mtl_device();
        auto grow_buf = [&](MetalBuffer& b, size_t old_bytes, size_t new_bytes) {
            MetalBuffer fresh = ctx_.make_buffer(new_bytes);
            if (old_bytes > 0) std::memcpy(fresh.data(), b.data(), old_bytes);
            if (new_bytes > old_bytes) std::memset(static_cast<uint8_t*>(fresh.data()) + old_bytes, 0, new_bytes - old_bytes);
            b = std::move(fresh);
        };
        grow_buf(rast_.means3D_buf(),    size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(rast_.scales_raw_buf(), size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(rast_.rotations_buf(),  size_t(P) * 4u * sizeof(float), size_t(total) * 4u * sizeof(float));
        grow_buf(rast_.opacities_buf(),  size_t(P) * sizeof(float),      size_t(total) * sizeof(float));
        grow_buf(rast_.sh_dc_buf(),      size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(rast_.sh_rest_f_buf(),  size_t(P) * IGS_SH_REST_VALUES * sizeof(float),
                                         size_t(total) * IGS_SH_REST_VALUES * sizeof(float));
        grow_buf(trainer_.m_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(trainer_.v_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(trainer_.m_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(trainer_.v_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(trainer_.m_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(total) * 4u * sizeof(float));
        grow_buf(trainer_.v_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(total) * 4u * sizeof(float));
        grow_buf(trainer_.m_opacities_buf(), size_t(P) * sizeof(float),      size_t(total) * sizeof(float));
        grow_buf(trainer_.v_opacities_buf(), size_t(P) * sizeof(float),      size_t(total) * sizeof(float));
        grow_buf(trainer_.m_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        grow_buf(trainer_.v_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(total) * 3u * sizeof(float));
        const size_t sh_m_elem = trainer_.fp16_sh_moments() ? sizeof(uint16_t) : sizeof(float);
        grow_buf(trainer_.m_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(total) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(trainer_.v_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(total) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(densification_stats_, size_t(P) * sizeof(DensificationStats), size_t(total) * sizeof(DensificationStats));
        grow_buf(freq_stats_,          size_t(P) * sizeof(FreqStats),          size_t(total) * sizeof(FreqStats));

        // Save flags/offsets across capacity ensure.
        MetalBuffer keep_tmp = ctx_.make_buffer(size_t(total) * sizeof(uint32_t));
        MetalBuffer reset_tmp = ctx_.make_buffer(size_t(total) * sizeof(uint8_t));
        std::memset(reset_tmp.data(), 0, size_t(total) * sizeof(uint8_t));

        LongAxisSplitUniforms lu{};
        lu.old_count = P;
        lu.max_capacity = total;
        lu.log_long_axis_scale = std::log(cfg.densify_child_shrink);
        lu.log_other_axis_scale = 0.0f;
        lu.child_opacity_scale = cfg.densify_child_opacity_scale;
        lu.child_offset = cfg.densify_child_offset;
        lu.is_2dgs = rast_.is_2dgs() ? 1u : 0u;

        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "apply_long_axis_split",
                              {{rast_.means3D_buf().mtl_buffer(), 0},
                               {rast_.scales_raw_buf().mtl_buffer(), 0},
                               {rast_.rotations_buf().mtl_buffer(), 0},
                               {rast_.opacities_buf().mtl_buffer(), 0},
                               {rast_.sh_dc_buf().mtl_buffer(), 0},
                               {rast_.sh_rest_f_buf().mtl_buffer(), 0},
                               {flags_a_.mtl_buffer(), 0},
                               {offsets_a_.mtl_buffer(), 0},
                               {reset_tmp.mtl_buffer(), 0}},
                              {{&lu, sizeof(lu)}},
                              P, 1, 1, 128, 1, 1);
        MetalContext::commit_and_wait(cb);
        rast_.set_gaussian_count(total);
        trainer_.resize_grad_buffers(total);

        // Zero Adam moments for modified parents & newly created children.
        float min_op = prune_after ? cfg.densify_prune_min_opacity : 0.0f;
        float max_sc = (prune_after && cfg.prune_max_scale > 0.0f) ? (cfg.prune_max_scale * scene_extent) : 0.0f;
        uint32_t prune_flags = rast_.is_2dgs() ? 2u : 0u;
        void* cb2 = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb2, "build_prune_keep_mask",
                              {{rast_.opacities_buf().mtl_buffer(), 0},
                               {rast_.scales_raw_buf().mtl_buffer(), 0},
                               {flags_a_.mtl_buffer(), 0},
                               {keep_tmp.mtl_buffer(), 0}},
                              {{&min_op, sizeof(min_op)}, {&max_sc, sizeof(max_sc)},
                               {&total, sizeof(total)}, {&prune_flags, sizeof(prune_flags)}},
                              total, 1, 1, 256, 1, 1);
        MetalContext::commit_and_wait(cb2);
        const uint32_t after = compact_all(total, keep_tmp, reset_tmp, true);
        stats.pruned = total - after;
        stats.count_after = after;
        (void)dev;
    }

    reset_stats();
    return stats;
}

DensityEventStats DensityManager::run_structure_densify(const TrainConfig& cfg, float scene_extent) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P == 0u) return stats;

    ensure_capacity(P);
    StructureSelectUniforms su{};
    su.count = P;
    su.split_ratio_grad_threshold = cfg.split_ratio_grad_threshold;
    su.split_ratio_threshold = cfg.split_ratio_threshold;
    su.prune_ratio_threshold = cfg.prune_ratio_threshold;
    su.structure_grad_threshold = cfg.structure_grad_threshold;
    su.structure_grad_abs_threshold = cfg.structure_grad_abs_threshold;
    su.dense_extent_threshold = cfg.percent_dense * scene_extent;
    su.importance_score_threshold = cfg.importance_score_threshold;
    su.prune_min_opacity = cfg.prune_min_opacity;
    su.prune_max_scale = cfg.prune_max_scale * scene_extent;
    su.max_scale_gate = (cfg.prune_max_scale > 0.0f) ? 1u : 0u;
    su.is_2dgs = rast_.is_2dgs() ? 1u : 0u;

    flags_a_.resize(ctx_.mtl_device(), size_t(P) * sizeof(uint32_t));  // clone
    flags_b_.resize(ctx_.mtl_device(), size_t(P) * sizeof(uint32_t));  // split counts
    flags_c_.resize(ctx_.mtl_device(), size_t(P) * sizeof(uint32_t));  // prune
    {
        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "select_structure_densify",
                              {{densification_stats_.mtl_buffer(), 0},
                               {freq_stats_.mtl_buffer(), 0},
                               {rast_.scales_raw_buf().mtl_buffer(), 0},
                               {rast_.opacities_buf().mtl_buffer(), 0},
                               {flags_a_.mtl_buffer(), 0},
                               {flags_b_.mtl_buffer(), 0},
                               {flags_c_.mtl_buffer(), 0}},
                              {{&su, sizeof(su)}},
                              P, 1, 1, 256, 1, 1);
        MetalContext::commit_and_wait(cb);
    }

    // Cap clones and splits against max_gaussians BEFORE marking split parents for removal,
    // and ensure capped_total is always >= P even when initial P > cfg.max_gaussians.
    const uint32_t room = (cfg.max_gaussians > P) ? (cfg.max_gaussians - P) : 0u;
    uint32_t* cf = flags_a_.data_as<uint32_t>();
    uint32_t* sc = flags_b_.data_as<uint32_t>();
    uint32_t* pf = flags_c_.data_as<uint32_t>();
    uint32_t used = 0u;
    for (uint32_t i = 0; i < P; ++i) {
        if (cf[i] != 0u) {
            if (used < room) {
                ++used;
            } else {
                cf[i] = 0u;
            }
        }
    }
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t need = sc[i];
        if (need > 0u) {
            if (need <= room - used) {
                used += need;
                pf[i] = 1u;  // parent replaced by analytic grid children
            } else {
                sc[i] = 0u;  // cannot fit children; keep parent unless intrinsically pruned
            }
        }
    }

    const uint32_t num_clones = rast_.exclusive_scan(flags_a_, offsets_a_, P);
    const uint32_t num_split_children = rast_.exclusive_scan(flags_b_, offsets_b_, P);
    const uint32_t fresh = num_clones + num_split_children;
    const uint32_t capped_total = P + fresh;

    stats.cloned = num_clones;
    stats.split_children = num_split_children;

    auto grow_buf = [&](MetalBuffer& b, size_t old_bytes, size_t new_bytes) {
        MetalBuffer fresh_b = ctx_.make_buffer(new_bytes);
        if (old_bytes > 0) std::memcpy(fresh_b.data(), b.data(), old_bytes);
        if (new_bytes > old_bytes) std::memset(static_cast<uint8_t*>(fresh_b.data()) + old_bytes, 0, new_bytes - old_bytes);
        b = std::move(fresh_b);
    };

    if (capped_total > P) {
        grow_buf(rast_.means3D_buf(),    size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(rast_.scales_raw_buf(), size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(rast_.rotations_buf(),  size_t(P) * 4u * sizeof(float), size_t(capped_total) * 4u * sizeof(float));
        grow_buf(rast_.opacities_buf(),  size_t(P) * sizeof(float),      size_t(capped_total) * sizeof(float));
        grow_buf(rast_.sh_dc_buf(),      size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(rast_.sh_rest_f_buf(),  size_t(P) * IGS_SH_REST_VALUES * sizeof(float),
                                         size_t(capped_total) * IGS_SH_REST_VALUES * sizeof(float));
        grow_buf(trainer_.m_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(trainer_.v_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(trainer_.m_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(trainer_.v_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(trainer_.m_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(capped_total) * 4u * sizeof(float));
        grow_buf(trainer_.v_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(capped_total) * 4u * sizeof(float));
        grow_buf(trainer_.m_opacities_buf(), size_t(P) * sizeof(float),      size_t(capped_total) * sizeof(float));
        grow_buf(trainer_.v_opacities_buf(), size_t(P) * sizeof(float),      size_t(capped_total) * sizeof(float));
        grow_buf(trainer_.m_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        grow_buf(trainer_.v_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(capped_total) * 3u * sizeof(float));
        const size_t sh_m_elem = trainer_.fp16_sh_moments() ? sizeof(uint16_t) : sizeof(float);
        grow_buf(trainer_.m_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(capped_total) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(trainer_.v_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(capped_total) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(densification_stats_, size_t(P) * sizeof(DensificationStats), size_t(capped_total) * sizeof(DensificationStats));
        grow_buf(freq_stats_,          size_t(P) * sizeof(FreqStats),          size_t(capped_total) * sizeof(FreqStats));
    }

    MetalBuffer reset_tmp = ctx_.make_buffer(size_t(capped_total) * sizeof(uint8_t));
    std::memset(reset_tmp.data(), 0, size_t(capped_total) * sizeof(uint8_t));

    if (capped_total > P) {
        StructureApplyUniforms au{};
        au.old_count = P;
        au.clone_count = num_clones;
        au.max_capacity = capped_total;
        au.child_opacity_scale = cfg.structure_child_opacity_scale;
        au.child_scale_power = cfg.structure_child_scale_power;
        au.is_2dgs = rast_.is_2dgs() ? 1u : 0u;

        void* cb = ctx_.begin_command_buffer();
        ctx_.dispatch_compute(cb, "apply_structure_clone_and_split",
                              {{rast_.means3D_buf().mtl_buffer(), 0},
                               {rast_.scales_raw_buf().mtl_buffer(), 0},
                               {rast_.rotations_buf().mtl_buffer(), 0},
                               {rast_.opacities_buf().mtl_buffer(), 0},
                               {rast_.sh_dc_buf().mtl_buffer(), 0},
                               {rast_.sh_rest_f_buf().mtl_buffer(), 0},
                               {freq_stats_.mtl_buffer(), 0},
                               {flags_a_.mtl_buffer(), 0},
                               {offsets_a_.mtl_buffer(), 0},
                               {flags_b_.mtl_buffer(), 0},
                               {offsets_b_.mtl_buffer(), 0},
                               {reset_tmp.mtl_buffer(), 0}},
                              {{&au, sizeof(au)}},
                              P, 1, 1, 128, 1, 1);
        MetalContext::commit_and_wait(cb);
    }

    // Build keep flags for [0..capped_total): apply prune mask only to old indices [0..P).
    MetalBuffer keep_tmp = ctx_.make_buffer(size_t(capped_total) * sizeof(uint32_t));
    uint32_t* kp = keep_tmp.data_as<uint32_t>();
    const uint32_t* pp = flags_c_.data_as<uint32_t>();
    for (uint32_t i = 0; i < P; ++i) kp[i] = (pp[i] != 0u) ? 0u : 1u;
    for (uint32_t i = P; i < capped_total; ++i) kp[i] = 1u;

    rast_.set_gaussian_count(capped_total);
    trainer_.resize_grad_buffers(capped_total);
    const uint32_t after = compact_all(capped_total, keep_tmp, reset_tmp, true);
    stats.pruned = capped_total - after;
    stats.count_after = after;

    reset_stats();
    reset_freq_stats();
    return stats;
}

DensityEventStats DensityManager::run_prune(float min_opacity, float max_scale_world) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P == 0u) return stats;

    ensure_capacity(P);
    MetalBuffer keep_tmp = ctx_.make_buffer(size_t(P) * sizeof(uint32_t));
    MetalBuffer dummy_reset = ctx_.make_buffer(size_t(P) * sizeof(uint8_t));
    std::memset(dummy_reset.data(), 0, size_t(P) * sizeof(uint8_t));
    uint32_t prune_flags = rast_.is_2dgs() ? 2u : 0u;
    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "build_prune_keep_mask",
                          {{rast_.opacities_buf().mtl_buffer(), 0},
                           {rast_.scales_raw_buf().mtl_buffer(), 0},
                           {flags_a_.mtl_buffer(), 0},
                           {keep_tmp.mtl_buffer(), 0}},
                          {{&min_opacity, sizeof(min_opacity)},
                           {&max_scale_world, sizeof(max_scale_world)},
                           {&P, sizeof(P)},
                           {&prune_flags, sizeof(prune_flags)}},
                          P, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb);
    const uint32_t after = compact_all(P, keep_tmp, dummy_reset, false);
    stats.pruned = P - after;
    stats.count_after = after;
    return stats;
}

void DensityManager::reorder_morton() {
    const uint32_t P = rast_.gaussian_count();
    if (P <= 1u) return;
    ensure_capacity(P);

    const float* xyz = rast_.means3D_buf().data_as<float>();
    float min_p[3] = {std::numeric_limits<float>::max(),
                      std::numeric_limits<float>::max(),
                      std::numeric_limits<float>::max()};
    float max_p[3] = {-std::numeric_limits<float>::max(),
                      -std::numeric_limits<float>::max(),
                      -std::numeric_limits<float>::max()};
    for (uint32_t i = 0; i < P; ++i) {
        for (int k = 0; k < 3; ++k) {
            min_p[k] = std::min(min_p[k], xyz[3u * i + k]);
            max_p[k] = std::max(max_p[k], xyz[3u * i + k]);
        }
    }

    MortonUniforms mu{min_p[0], min_p[1], min_p[2], P, max_p[0], max_p[1], max_p[2], 0u};
    morton_codes_.resize(ctx_.mtl_device(), size_t(P) * sizeof(uint64_t));
    morton_indices_.resize(ctx_.mtl_device(), size_t(P) * sizeof(uint32_t));

    void* cb1 = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb1, "compute_morton_codes_63",
                          {{rast_.means3D_buf().mtl_buffer(), 0},
                           {morton_codes_.mtl_buffer(), 0},
                           {morton_indices_.mtl_buffer(), 0}},
                          {{&mu, sizeof(mu)}},
                          P, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb1);

    MetalBuffer* sorted_keys = nullptr;
    MetalBuffer* sorted_vals = nullptr;
    rast_.radix_sort_pairs(morton_codes_, morton_indices_, P, 63u, &sorted_keys, &sorted_vals);

    // Stage 1: reorder geometry, DC, their Adam moments, and stats/freq in 1 CB.
    {
        MetalBuffer n_xyz, n_sc, n_rot, n_op, n_dc;
        MetalBuffer nm_xyz, nv_xyz, nm_sc, nv_sc, nm_rot, nv_rot, nm_op, nv_op, nm_dc, nv_dc;
        MetalBuffer n_stats, n_freq;
        void* cb2 = ctx_.begin_command_buffer();
        void* enc2 = ctx_.begin_compute_encoder(cb2);
        auto g = [&](MetalBuffer& src, MetalBuffer& dst, uint32_t stride) {
            gather_one_enc(ctx_, enc2, src, dst, *sorted_vals, P, stride);
        };
        g(rast_.means3D_buf(),    n_xyz, 3u);
        g(rast_.scales_raw_buf(), n_sc,  3u);
        g(rast_.rotations_buf(),  n_rot, 4u);
        g(rast_.opacities_buf(),  n_op,  1u);
        g(rast_.sh_dc_buf(),      n_dc,  3u);

        g(trainer_.m_means3D_buf(),   nm_xyz, 3u);
        g(trainer_.v_means3D_buf(),   nv_xyz, 3u);
        g(trainer_.m_scales_buf(),    nm_sc,  3u);
        g(trainer_.v_scales_buf(),    nv_sc,  3u);
        g(trainer_.m_rotations_buf(), nm_rot, 4u);
        g(trainer_.v_rotations_buf(), nv_rot, 4u);
        g(trainer_.m_opacities_buf(), nm_op,  1u);
        g(trainer_.v_opacities_buf(), nv_op,  1u);
        g(trainer_.m_sh_dc_buf(),     nm_dc,  3u);
        g(trainer_.v_sh_dc_buf(),     nv_dc,  3u);

        if (densification_stats_.size_bytes() >= size_t(P) * sizeof(DensificationStats)) {
            gather_one_enc(ctx_, enc2, densification_stats_, n_stats, *sorted_vals, P, sizeof(DensificationStats) / sizeof(float));
        }
        if (freq_stats_.size_bytes() >= size_t(P) * sizeof(FreqStats)) {
            gather_one_enc(ctx_, enc2, freq_stats_, n_freq, *sorted_vals, P, sizeof(FreqStats) / sizeof(float));
        }
        MetalContext::end_compute_encoder(enc2);
        MetalContext::commit_and_wait(cb2);

        rast_.means3D_buf() = std::move(n_xyz);
        rast_.scales_raw_buf() = std::move(n_sc);
        rast_.rotations_buf() = std::move(n_rot);
        rast_.opacities_buf() = std::move(n_op);
        rast_.sh_dc_buf() = std::move(n_dc);
        trainer_.m_means3D_buf() = std::move(nm_xyz);
        trainer_.v_means3D_buf() = std::move(nv_xyz);
        trainer_.m_scales_buf() = std::move(nm_sc);
        trainer_.v_scales_buf() = std::move(nv_sc);
        trainer_.m_rotations_buf() = std::move(nm_rot);
        trainer_.v_rotations_buf() = std::move(nv_rot);
        trainer_.m_opacities_buf() = std::move(nm_op);
        trainer_.v_opacities_buf() = std::move(nv_op);
        trainer_.m_sh_dc_buf() = std::move(nm_dc);
        trainer_.v_sh_dc_buf() = std::move(nv_dc);
        if (n_stats.size_bytes() > 0) densification_stats_ = std::move(n_stats);
        if (n_freq.size_bytes() > 0) freq_stats_ = std::move(n_freq);
    }

    // Stage 2: reorder large SH buffers sequentially to minimize peak unified memory.
    const bool sh_u16 = trainer_.fp16_sh_moments();
    auto gather_swap_one = [&](MetalBuffer& target, bool is_u16) {
        if (!target.valid() || target.size_bytes() == 0u) return;
        MetalBuffer fresh;
        void* cb = ctx_.begin_command_buffer();
        gather_one(ctx_, cb, target, fresh, *sorted_vals, P, IGS_SH_REST_VALUES, is_u16);
        MetalContext::commit_and_wait(cb);
        target = std::move(fresh);
    };
    gather_swap_one(rast_.sh_rest_f_buf(), false);
    gather_swap_one(trainer_.m_sh_rest_buf(), sh_u16);
    gather_swap_one(trainer_.v_sh_rest_buf(), sh_u16);
    ctx_.drain_residency();
}

}  // namespace igs_metal
