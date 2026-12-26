#include "metal/training/metal_densification.h"

#include <dispatch/dispatch.h>
#include <random>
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
             {densification_stats_.mtl_buffer(), 0},
             {rast_.projected_buf().mtl_buffer(), 0}},
            {{&u, sizeof(u)}},
            indirect_state->binding(offsetof(IndirectPipelineState, args_bwd_prep)),
            128, 1, 1, true);
    } else {
        ctx_.encode_compute(encoder, "accumulate_densification_stats",
                            {{rast_.visible_mask_buf().mtl_buffer(), 0},
                             {trainer_.projected_grads_buf().mtl_buffer(), 0},
                             {densification_stats_.mtl_buffer(), 0},
                             {rast_.projected_buf().mtl_buffer(), 0}},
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
                           {densification_stats_.mtl_buffer(), 0},
                           {rast_.projected_buf().mtl_buffer(), 0}},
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
    u.cx = camera_cx_px(cam, width);
    u.cy = camera_cy_px(cam, height);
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
    trainer_.reset_ema();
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
    su.screen_extent_threshold = cfg.split_screen_extent_threshold;
    su.mass_conserving = cfg.mass_conserving_split ? 1u : 0u;
    su.pad0 = 0u;
    su.pad1 = 0u;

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
    uint32_t room = (cfg.max_gaussians > P) ? (cfg.max_gaussians - P) : 0u;
    if (cfg.max_growth_ratio_per_step > 0.0f) {
        const uint32_t step_cap = std::max<uint32_t>(
            20000u, static_cast<uint32_t>(float(P) * (0.5f * cfg.max_growth_ratio_per_step)));
        room = std::min(room, step_cap);
    }
    if (num_splits > room) {
        uint32_t* fa = flags_a_.data_as<uint32_t>();
        const DensificationStats* ds = densification_stats_.valid()
            ? densification_stats_.data_as<DensificationStats>()
            : nullptr;
        std::vector<std::pair<float, uint32_t>> cands;
        cands.reserve(num_splits);
        for (uint32_t i = 0; i < P; ++i) {
            if (fa[i] != 0u) {
                float sc = 0.0f;
                if (ds) {
                    const float gm = (ds[i].denom > 0u) ? (ds[i].grad_abs_accum / float(ds[i].denom)) : 0.0f;
                    sc = gm + ds[i].max_screen_extent;
                }
                cands.push_back({sc, i});
                fa[i] = 0u;
            }
        }
        if (room > 0u && !cands.empty()) {
            const size_t keep_n = std::min<size_t>(room, cands.size());
            std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep_n), cands.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t k = 0; k < keep_n; ++k) fa[cands[k].second] = 1u;
        }
        num_splits = rast_.exclusive_scan(flags_a_, offsets_a_, P);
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
        lu.flags = cfg.mass_conserving_split ? 1u : 0u;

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

    // Cap clones and splits against max_gaussians (and optional per-step growth ratio)
    // using gradient-ranked priority to avoid Morton-order spatial bias.
    const uint32_t room = (cfg.max_gaussians > P) ? (cfg.max_gaussians - P) : 0u;
    uint32_t step_room = room;
    if (cfg.max_growth_ratio_per_step > 0.0f) {
        const uint32_t step_cap = std::max<uint32_t>(
            40000u, static_cast<uint32_t>(float(P) * cfg.max_growth_ratio_per_step));
        step_room = std::min(room, step_cap);
    }
    uint32_t* cf = flags_a_.data_as<uint32_t>();
    uint32_t* sc = flags_b_.data_as<uint32_t>();
    uint32_t* pf = flags_c_.data_as<uint32_t>();
    uint64_t total_req = 0u;
    for (uint32_t i = 0; i < P; ++i) {
        if (cf[i] != 0u) ++total_req;
        total_req += sc[i];
    }
    if (total_req <= uint64_t(step_room)) {
        for (uint32_t i = 0; i < P; ++i) {
            if (sc[i] > 0u) pf[i] = 1u;  // parent replaced by analytic grid children
        }
    } else {
        const DensificationStats* ds = densification_stats_.valid()
            ? densification_stats_.data_as<DensificationStats>()
            : nullptr;
        std::vector<std::pair<float, uint32_t>> cands;
        cands.reserve(P / 4u + 1u);
        for (uint32_t i = 0; i < P; ++i) {
            if (cf[i] != 0u || sc[i] > 0u) {
                const float score = (ds && ds[i].denom > 0u)
                    ? (ds[i].grad_abs_accum / float(ds[i].denom))
                    : 0.0f;
                cands.push_back({score, i});
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        uint32_t used = 0u;
        for (const auto& [score, i] : cands) {
            (void)score;
            if (cf[i] != 0u) {
                if (used < step_room) {
                    ++used;
                } else {
                    cf[i] = 0u;
                }
            }
            const uint32_t need = sc[i];
            if (need > 0u) {
                if (need <= step_room - used) {
                    used += need;
                    pf[i] = 1u;  // parent replaced by analytic grid children
                } else {
                    sc[i] = 0u;  // cannot fit children; keep parent unless intrinsically pruned
                }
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

DensityEventStats DensityManager::run_visual_hull_prune(
    const std::vector<ColmapView>& views,
    ViewImageCache* cache,
    uint32_t max_views,
    float outside_ratio,
    float margin_px) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P <= 100u || views.empty()) return stats;

    // Gather indices of masked views, evenly sampled up to max_views.
    std::vector<size_t> masked_idx;
    for (size_t i = 0; i < views.size(); ++i) {
        if (views[i].has_mask) masked_idx.push_back(i);
    }
    if (masked_idx.size() < 2u) return stats;

    const size_t step = std::max<size_t>(1u, masked_idx.size() / std::max<uint32_t>(1u, max_views));
    struct MaskViewRef {
        CameraParams cam;
        uint32_t w = 0;
        uint32_t h = 0;
        const uint8_t* mask = nullptr;
        ViewImageCache::Handle handle;
    };
    std::vector<MaskViewRef> sampled;
    sampled.reserve(std::min<size_t>(masked_idx.size(), std::max<uint32_t>(1u, max_views)));
    for (size_t k = 0; k < masked_idx.size() && sampled.size() < max_views; k += step) {
        const auto& v = views[masked_idx[k]];
        MaskViewRef r{};
        r.cam = v.camera;
        if (v.mask_chw.valid()) {
            r.w = v.width; r.h = v.height; r.mask = v.mask_chw.data_as<uint8_t>();
        } else if (v.mask_chw_half.valid()) {
            r.w = std::max(1u, v.width / 2u); r.h = std::max(1u, v.height / 2u); r.mask = v.mask_chw_half.data_as<uint8_t>();
        } else if (v.mask_chw_quarter.valid()) {
            r.w = std::max(1u, v.width / 4u); r.h = std::max(1u, v.height / 4u); r.mask = v.mask_chw_quarter.data_as<uint8_t>();
        } else if (cache != nullptr) {
            r.handle = cache->acquire_full_res(ctx_, v);
            if (r.handle.mask && r.handle.mask->valid()) {
                r.w = v.width; r.h = v.height; r.mask = r.handle.mask->data_as<uint8_t>();
            }
        }
        if (r.mask && r.w > 8u && r.h > 8u && r.cam.tan_fovx > 1e-6f && r.cam.tan_fovy > 1e-6f) {
            sampled.push_back(std::move(r));
        }
    }
    if (sampled.size() < 2u) return stats;

    // Caller ensures any async GPU work touching means3D has completed before pruning on unified memory.
    ensure_capacity(P);
    const float* means = rast_.means3D_buf().data_as<float>();
    MetalBuffer keep_tmp = ctx_.make_buffer(size_t(P) * sizeof(uint32_t));
    uint32_t* keep = keep_tmp.data_as<uint32_t>();
    const float ratio_thr = std::clamp(outside_ratio, 0.05f, 1.0f);
    const int margin = std::max(0, static_cast<int>(std::lround(margin_px)));
    const MaskViewRef* sptr = sampled.data();
    const size_t n_views = sampled.size();

    dispatch_apply(P, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const float x = means[3u * i + 0u];
        const float y = means[3u * i + 1u];
        const float z = means[3u * i + 2u];
        uint32_t visible = 0u;
        uint32_t outside = 0u;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const auto& r = sptr[vi];
            const float* vm = r.cam.viewmatrix;
            const float pz = vm[2] * x + vm[6] * y + vm[10] * z + vm[14];
            if (pz <= 0.05f) continue;
            const float px = vm[0] * x + vm[4] * y + vm[8] * z + vm[12];
            const float py = vm[1] * x + vm[5] * y + vm[9] * z + vm[13];
            const float fx = 0.5f * float(r.w) / r.cam.tan_fovx;
            const float fy = 0.5f * float(r.h) / r.cam.tan_fovy;
            const int u = static_cast<int>(std::lround((px / pz) * fx + camera_cx_px(r.cam, r.w)));
            const int v = static_cast<int>(std::lround((py / pz) * fy + camera_cy_px(r.cam, r.h)));
            if (u < margin || v < margin || u >= static_cast<int>(r.w) - margin || v >= static_cast<int>(r.h) - margin) {
                continue;
            }
            ++visible;
            // Conservative 5-point silhouette check: only count outside when center AND ±margin offsets are background.
            const uint8_t* m = r.mask;
            const size_t W = r.w;
            const bool any_fg =
                (m[size_t(v) * W + size_t(u)] >= 128u) ||
                (m[size_t(v) * W + size_t(u - margin)] >= 128u) ||
                (m[size_t(v) * W + size_t(u + margin)] >= 128u) ||
                (m[size_t(v - margin) * W + size_t(u)] >= 128u) ||
                (m[size_t(v + margin) * W + size_t(u)] >= 128u);
            if (!any_fg) ++outside;
        }
        keep[i] = (visible >= 2u && (float(outside) / float(visible)) >= ratio_thr) ? 0u : 1u;
    });

    uint32_t alive = 0u;
    for (uint32_t i = 0; i < P; ++i) alive += keep[i];
    if (alive == P || alive < std::min<uint32_t>(P, 100u)) {
        return stats;
    }

    MetalBuffer dummy_reset = ctx_.make_buffer(size_t(P) * sizeof(uint8_t));
    std::memset(dummy_reset.data(), 0, size_t(P) * sizeof(uint8_t));
    const uint32_t after = compact_all(P, keep_tmp, dummy_reset, false);
    stats.pruned = P - after;
    stats.count_after = after;
    return stats;
}

void DensityManager::reorder_morton() {
    const uint32_t P = rast_.gaussian_count();
    if (P <= 1u) return;
    trainer_.reset_ema();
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

namespace {

inline float mcmc_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float mcmc_logit(float p) {
    const float c = std::clamp(p, 1.0e-5f, 1.0f - 1.0e-5f);
    return std::log(c / (1.0f - c));
}

// 3DGS-MCMC Eq. 9 opacity-preserving scale factor for splitting 1 Gaussian into N copies.
float mcmc_scale_multiplier(float alpha_old, float alpha_new, uint32_t N) {
    if (N <= 1u) return 1.0f;
    static constexpr uint32_t kMaxN = 51u;
    const uint32_t n = std::min(N, kMaxN);
    double binom = 1.0;
    double denom = 0.0;
    double a_pow = double(alpha_new);
    double sign = 1.0;
    for (uint32_t k = 0; k < n; ++k) {
        binom = binom * double(n - k) / double(k + 1u);
        denom += sign * binom * a_pow / std::sqrt(double(k + 1u));
        sign = -sign;
        a_pow *= double(alpha_new);
    }
    if (denom <= 1.0e-6 || !std::isfinite(denom)) return 1.0f / std::sqrt(float(n));
    return std::clamp(static_cast<float>(double(alpha_old) / denom), 0.1f, 2.0f);
}

void zero_adam_slot(MetalTrainer& tr, uint32_t idx) {
    const size_t i3 = size_t(idx) * 3u;
    const size_t i4 = size_t(idx) * 4u;
    const size_t i45 = size_t(idx) * IGS_SH_REST_VALUES;
    auto zf = [](MetalBuffer& b, size_t off, size_t n) {
        if (b.valid() && (off + n) * sizeof(float) <= b.size_bytes()) {
            std::memset(b.data_as<float>() + off, 0, n * sizeof(float));
        }
    };
    zf(tr.m_means3D_buf(), i3, 3);   zf(tr.v_means3D_buf(), i3, 3);
    zf(tr.m_scales_buf(), i3, 3);    zf(tr.v_scales_buf(), i3, 3);
    zf(tr.m_rotations_buf(), i4, 4); zf(tr.v_rotations_buf(), i4, 4);
    zf(tr.m_opacities_buf(), idx, 1); zf(tr.v_opacities_buf(), idx, 1);
    zf(tr.m_sh_dc_buf(), i3, 3);     zf(tr.v_sh_dc_buf(), i3, 3);
    if (tr.fp16_sh_moments()) {
        if (tr.m_sh_rest_buf().valid() && (i45 + IGS_SH_REST_VALUES) * sizeof(uint16_t) <= tr.m_sh_rest_buf().size_bytes()) {
            std::memset(tr.m_sh_rest_buf().data_as<uint16_t>() + i45, 0, IGS_SH_REST_VALUES * sizeof(uint16_t));
            std::memset(tr.v_sh_rest_buf().data_as<uint16_t>() + i45, 0, IGS_SH_REST_VALUES * sizeof(uint16_t));
        }
    } else {
        zf(tr.m_sh_rest_buf(), i45, IGS_SH_REST_VALUES);
        zf(tr.v_sh_rest_buf(), i45, IGS_SH_REST_VALUES);
    }
}

}  // namespace

DensityEventStats DensityManager::run_mcmc_step(const TrainConfig& cfg, uint32_t seed) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P == 0u) return stats;

    trainer_.flush_async();
    const bool is_2dgs = rast_.is_2dgs();
    const float* op_in = rast_.opacities_buf().data_as<float>();
    const DensificationStats* dstats = densification_stats_.valid()
        ? densification_stats_.data_as<DensificationStats>()
        : nullptr;

    std::vector<uint32_t> dead_idx, live_idx;
    std::vector<float> live_a, live_g;
    dead_idx.reserve(P / 8u + 1u);
    live_idx.reserve(P);
    live_a.reserve(P);
    live_g.reserve(P);
    double sum_g = 0.0;
    size_t count_g = 0u;
    for (uint32_t i = 0; i < P; ++i) {
        const float a = mcmc_sigmoid(op_in[i]);
        if (a <= cfg.mcmc_min_opacity) {
            dead_idx.push_back(i);
        } else {
            live_idx.push_back(i);
            live_a.push_back(a);
            float sg = 0.0f;
            if (dstats && dstats[i].denom > 0u) {
                const float g = dstats[i].grad_abs_accum / float(dstats[i].denom);
                if (std::isfinite(g) && g >= 0.0f) {
                    sg = g;
                    sum_g += double(g);
                    ++count_g;
                }
            }
            live_g.push_back(sg);
        }
    }
    const double mean_g = (count_g > 0u) ? (sum_g / double(count_g)) : 0.0;
    const bool use_gw = (cfg.mcmc_grad_weight > 0.0f && mean_g > 1.0e-12);

    std::vector<double> cdf;
    cdf.reserve(live_idx.size());
    double sum_w = 0.0;
    for (size_t k = 0; k < live_idx.size(); ++k) {
        double w = double(live_a[k]);
        if (use_gw) {
            const double norm_g = std::min(20.0, double(live_g[k]) / mean_g);
            w *= std::pow(norm_g + 0.05, double(cfg.mcmc_grad_weight));
        }
        sum_w += w;
        cdf.push_back(sum_w);
    }
    if (live_idx.empty() || sum_w <= 0.0) return stats;

    // Budget-controlled grow: up to ~16.7% per step, hard-capped at cfg.mcmc_cap.
    const uint32_t max_add_n = (P < cfg.mcmc_cap)
        ? std::min<uint32_t>(std::max<uint32_t>(1u, P / 6u), cfg.mcmc_cap - P)
        : 0u;

    std::mt19937 rng(seed ^ 0x4D434D43u);
    std::uniform_real_distribution<double> u01(0.0, sum_w);
    auto sample_live = [&]() -> uint32_t {
        const double r = u01(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
        const size_t pos = std::min<size_t>(static_cast<size_t>(it - cdf.begin()), live_idx.size() - 1u);
        return live_idx[pos];
    };

    // Map each dead slot + each accepted growth slot to a sampled live parent.
    // Only allocate and expose growth slots that actually found an eligible parent (< 51 copies).
    std::vector<uint32_t> mult(P, 1u);
    std::vector<std::pair<uint32_t, uint32_t>> spawns;  // (dst_slot, src_parent)
    spawns.reserve(dead_idx.size() + max_add_n);
    for (uint32_t d : dead_idx) {
        const uint32_t src = sample_live();
        if (mult[src] < 51u) {
            ++mult[src];
            spawns.push_back({d, src});
        }
    }
    uint32_t actual_add = 0u;
    for (uint32_t k = 0; k < max_add_n; ++k) {
        const uint32_t src = sample_live();
        if (mult[src] < 51u) {
            ++mult[src];
            spawns.push_back({P + actual_add, src});
            ++actual_add;
        }
    }
    const uint32_t new_P = P + actual_add;

    if (spawns.empty()) return stats;

    // Grow buffers if adding new slots.
    if (new_P > P) {
        auto grow_buf = [&](MetalBuffer& b, size_t old_bytes, size_t new_bytes) {
            MetalBuffer fresh = ctx_.make_buffer(new_bytes);
            if (old_bytes > 0) std::memcpy(fresh.data(), b.data(), old_bytes);
            if (new_bytes > old_bytes) std::memset(static_cast<uint8_t*>(fresh.data()) + old_bytes, 0, new_bytes - old_bytes);
            b = std::move(fresh);
        };
        grow_buf(rast_.means3D_buf(),    size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(rast_.scales_raw_buf(), size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(rast_.rotations_buf(),  size_t(P) * 4u * sizeof(float), size_t(new_P) * 4u * sizeof(float));
        grow_buf(rast_.opacities_buf(),  size_t(P) * sizeof(float),      size_t(new_P) * sizeof(float));
        grow_buf(rast_.sh_dc_buf(),      size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(rast_.sh_rest_f_buf(),  size_t(P) * IGS_SH_REST_VALUES * sizeof(float),
                                         size_t(new_P) * IGS_SH_REST_VALUES * sizeof(float));
        grow_buf(trainer_.m_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(trainer_.v_means3D_buf(),   size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(trainer_.m_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(trainer_.v_scales_buf(),    size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(trainer_.m_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(new_P) * 4u * sizeof(float));
        grow_buf(trainer_.v_rotations_buf(), size_t(P) * 4u * sizeof(float), size_t(new_P) * 4u * sizeof(float));
        grow_buf(trainer_.m_opacities_buf(), size_t(P) * sizeof(float),      size_t(new_P) * sizeof(float));
        grow_buf(trainer_.v_opacities_buf(), size_t(P) * sizeof(float),      size_t(new_P) * sizeof(float));
        grow_buf(trainer_.m_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        grow_buf(trainer_.v_sh_dc_buf(),     size_t(P) * 3u * sizeof(float), size_t(new_P) * 3u * sizeof(float));
        const size_t sh_m_elem = trainer_.fp16_sh_moments() ? sizeof(uint16_t) : sizeof(float);
        grow_buf(trainer_.m_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(new_P) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(trainer_.v_sh_rest_buf(),   size_t(P) * IGS_SH_REST_VALUES * sh_m_elem,
                                             size_t(new_P) * IGS_SH_REST_VALUES * sh_m_elem);
        grow_buf(densification_stats_, size_t(P) * sizeof(DensificationStats), size_t(new_P) * sizeof(DensificationStats));
        grow_buf(freq_stats_,          size_t(P) * sizeof(FreqStats),          size_t(new_P) * sizeof(FreqStats));
        rast_.set_gaussian_count(new_P);
        trainer_.resize_grad_buffers(new_P);
    }

    float* xyz = rast_.means3D_buf().data_as<float>();
    float* sc  = rast_.scales_raw_buf().data_as<float>();
    float* rot = rast_.rotations_buf().data_as<float>();
    float* op  = rast_.opacities_buf().data_as<float>();
    float* dc  = rast_.sh_dc_buf().data_as<float>();
    float* rst = rast_.sh_rest_f_buf().data_as<float>();

    // First update every parent that spawned >= 1 child (Eq. 9 opacity & scale conservation).
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t N = mult[i];
        if (N <= 1u) continue;
        const float a_old = std::clamp(mcmc_sigmoid(op[i]), 1.0e-4f, 1.0f - 1.0e-4f);
        const float a_new = 1.0f - std::pow(1.0f - a_old, 1.0f / float(N));
        const float log_sm = std::log(mcmc_scale_multiplier(a_old, a_new, N));
        op[i] = mcmc_logit(a_new);
        sc[3u * i + 0u] += log_sm;
        sc[3u * i + 1u] += log_sm;
        if (!is_2dgs) sc[3u * i + 2u] += log_sm;
        zero_adam_slot(trainer_, i);
    }

    // Copy conserved state from parent into relocated/grown slots.
    for (const auto& [dst, src] : spawns) {
        std::memcpy(xyz + 3u * dst, xyz + 3u * src, 3u * sizeof(float));
        std::memcpy(sc  + 3u * dst, sc  + 3u * src, 3u * sizeof(float));
        std::memcpy(rot + 4u * dst, rot + 4u * src, 4u * sizeof(float));
        op[dst] = op[src];
        std::memcpy(dc  + 3u * dst, dc  + 3u * src, 3u * sizeof(float));
        if (rst) {
            std::memcpy(rst + size_t(dst) * IGS_SH_REST_VALUES,
                        rst + size_t(src) * IGS_SH_REST_VALUES,
                        IGS_SH_REST_VALUES * sizeof(float));
        }
        zero_adam_slot(trainer_, dst);
    }

    stats.cloned = static_cast<uint32_t>(spawns.size());
    stats.pruned = static_cast<uint32_t>(dead_idx.size());
    stats.count_after = new_P;
    reset_stats();
    return stats;
}

void DensityManager::inject_mcmc_noise(float lr_xyz, float noise_lr, uint32_t seed,
                                       float opacity_thresh, float sharpness) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u || lr_xyz <= 0.0f || noise_lr <= 0.0f) return;
    McmcNoiseUniforms u{};
    u.count = P;
    u.seed = seed;
    u.is_2dgs = rast_.is_2dgs() ? 1u : 0u;
    u.noise_lr = noise_lr;
    u.lr_xyz = lr_xyz;
    u.opacity_thresh = opacity_thresh;
    u.sharpness = sharpness;

    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "mcmc_inject_noise",
                          {{rast_.means3D_buf().mtl_buffer(), 0},
                           {rast_.scales_raw_buf().mtl_buffer(), 0},
                           {rast_.rotations_buf().mtl_buffer(), 0},
                           {rast_.opacities_buf().mtl_buffer(), 0}},
                          {{&u, sizeof(u)}},
                          P, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb);
}

DensityEventStats DensityManager::replace_dead_splats_step(const TrainConfig& cfg, uint32_t seed) {
    DensityEventStats stats{};
    const uint32_t P = rast_.gaussian_count();
    stats.count_before = P;
    stats.count_after = P;
    if (P == 0u) return stats;

    trainer_.flush_async();
    const bool is_2dgs = rast_.is_2dgs();
    const float* op_in = rast_.opacities_buf().data_as<float>();
    DensificationStats* dstats = densification_stats_.valid()
        ? densification_stats_.data_as<DensificationStats>()
        : nullptr;

    std::vector<uint32_t> dead_idx, live_idx;
    std::vector<double> cdf;
    dead_idx.reserve(P / 16u + 1u);
    live_idx.reserve(P);
    cdf.reserve(P);

    double sum_w = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        const float a = mcmc_sigmoid(op_in[i]);
        if (a < cfg.densify_prune_min_opacity) {
            dead_idx.push_back(i);
        } else if (dstats && dstats[i].denom > 0u) {
            const float g_abs = std::max(0.0f, dstats[i].grad_abs_accum / float(dstats[i].denom));
            const double w = double(a) * (double(g_abs) + 1.0e-4);
            if (std::isfinite(w) && w > 0.0) {
                sum_w += w;
                live_idx.push_back(i);
                cdf.push_back(sum_w);
            }
        }
    }
    if (dead_idx.empty() || live_idx.empty() || sum_w <= 0.0) return stats;

    const size_t max_replace = std::min(dead_idx.size(), live_idx.size() / 20u + 1u);
    std::mt19937 rng(seed ^ 0xBADC0DEu);
    std::uniform_real_distribution<double> u01(0.0, sum_w);

    std::vector<uint32_t> mult(P, 1u);
    std::vector<std::vector<uint32_t>> parent_children;
    std::vector<uint32_t> active_parents;
    std::vector<uint32_t> child_slot_of_parent_idx(P, 0xFFFFFFFFu);

    size_t replaced = 0u;
    for (size_t k = 0; k < max_replace; ++k) {
        const uint32_t d = dead_idx[k];
        const double r = u01(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
        const size_t pos = std::min<size_t>(static_cast<size_t>(it - cdf.begin()), live_idx.size() - 1u);
        const uint32_t src = live_idx[pos];
        if (mult[src] >= 5u) continue;  // cap at 4 children per parent per step
        ++mult[src];
        if (child_slot_of_parent_idx[src] == 0xFFFFFFFFu) {
            child_slot_of_parent_idx[src] = static_cast<uint32_t>(active_parents.size());
            active_parents.push_back(src);
            parent_children.emplace_back();
        }
        parent_children[child_slot_of_parent_idx[src]].push_back(d);
        ++replaced;
    }
    if (replaced == 0u) return stats;

    float* xyz = rast_.means3D_buf().data_as<float>();
    float* sc  = rast_.scales_raw_buf().data_as<float>();
    float* rot = rast_.rotations_buf().data_as<float>();
    float* op  = rast_.opacities_buf().data_as<float>();
    float* dc  = rast_.sh_dc_buf().data_as<float>();
    float* rst = rast_.sh_rest_f_buf().data_as<float>();

    for (size_t pi = 0; pi < active_parents.size(); ++pi) {
        const uint32_t src = active_parents[pi];
        const auto& kids = parent_children[pi];
        const uint32_t N = 1u + static_cast<uint32_t>(kids.size());
        const float inv_sqrt_n = 1.0f / std::sqrt(float(N));

        const float a_old = std::clamp(mcmc_sigmoid(op[src]), 1.0e-5f, 1.0f - 1.0e-5f);
        const float a_new = 1.0f - std::pow(1.0f - a_old, inv_sqrt_n);
        const float new_op_logit = mcmc_logit(a_new);

        float s0 = sc[3u * src + 0u], s1 = sc[3u * src + 1u], s2 = sc[3u * src + 2u];
        int axis = 0;
        float max_raw = s0;
        if (s1 > max_raw) { max_raw = s1; axis = 1; }
        if (!is_2dgs && s2 > max_raw) { max_raw = s2; axis = 2; }
        const float max_s = std::exp(max_raw);
        const float log_shrink = std::log(inv_sqrt_n);
        if (axis == 0) s0 += log_shrink;
        else if (axis == 1) s1 += log_shrink;
        else s2 += log_shrink;

        const float qr = rot[4u * src + 0u], qx = rot[4u * src + 1u];
        const float qy = rot[4u * src + 2u], qz = rot[4u * src + 3u];
        const float q_inv_n = 1.0f / std::sqrt(std::max(qr * qr + qx * qx + qy * qy + qz * qz, 1.0e-24f));
        const float r = qr * q_inv_n, x = qx * q_inv_n, y = qy * q_inv_n, z = qz * q_inv_n;
        float ax_x = 1.0f - 2.0f * (y * y + z * z), ax_y = 2.0f * (x * y + r * z), ax_z = 2.0f * (x * z - r * y);
        if (axis == 1) {
            ax_x = 2.0f * (x * y - r * z); ax_y = 1.0f - 2.0f * (x * x + z * z); ax_z = 2.0f * (y * z + r * x);
        } else if (axis == 2) {
            ax_x = 2.0f * (x * z + r * y); ax_y = 2.0f * (y * z - r * x); ax_z = 1.0f - 2.0f * (x * x + y * y);
        }

        const float px = xyz[3u * src + 0u], py = xyz[3u * src + 1u], pz = xyz[3u * src + 2u];
        const float step = max_s * 0.5f;

        // Place parent at +step and children evenly across [-step, +step] along major axis.
        for (size_t ci = 0; ci < kids.size(); ++ci) {
            const uint32_t dst = kids[ci];
            const float u_off = (kids.size() == 1u)
                ? -1.0f
                : (-1.0f + 2.0f * float(ci) / float(N - 1u));
            xyz[3u * dst + 0u] = px + ax_x * (step * u_off);
            xyz[3u * dst + 1u] = py + ax_y * (step * u_off);
            xyz[3u * dst + 2u] = pz + ax_z * (step * u_off);
            sc[3u * dst + 0u] = s0; sc[3u * dst + 1u] = s1; sc[3u * dst + 2u] = s2;
            std::memcpy(rot + 4u * dst, rot + 4u * src, 4u * sizeof(float));
            op[dst] = new_op_logit;
            std::memcpy(dc + 3u * dst, dc + 3u * src, 3u * sizeof(float));
            if (rst) {
                std::memcpy(rst + size_t(dst) * IGS_SH_REST_VALUES,
                            rst + size_t(src) * IGS_SH_REST_VALUES,
                            IGS_SH_REST_VALUES * sizeof(float));
            }
            zero_adam_slot(trainer_, dst);
            if (dstats) dstats[dst] = DensificationStats{};
        }

        xyz[3u * src + 0u] = px + ax_x * step;
        xyz[3u * src + 1u] = py + ax_y * step;
        xyz[3u * src + 2u] = pz + ax_z * step;
        sc[3u * src + 0u] = s0; sc[3u * src + 1u] = s1; sc[3u * src + 2u] = s2;
        op[src] = new_op_logit;
        zero_adam_slot(trainer_, src);
        if (dstats) dstats[src] = DensificationStats{};
    }

    stats.split_children = static_cast<uint32_t>(replaced);
    stats.pruned = static_cast<uint32_t>(replaced);
    stats.count_after = P;
    return stats;
}

}  // namespace igs_metal
