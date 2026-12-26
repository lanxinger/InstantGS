#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "metal/runtime/metal_context.h"

struct BinningUniforms;
struct PreprocessUniforms;

namespace igs_metal {

struct CameraParams {
    float viewmatrix[16];  // W2C^T stored row-major (matches InstantGS camera_from_pose)
    float campos[3];
    float tan_fovx;
    float tan_fovy;
    float cx_offset_frac = 0.0f;  // (cx - 0.5*(W-1)) / W; 0 keeps centered pinhole
    float cy_offset_frac = 0.0f;  // (cy - 0.5*(H-1)) / H; 0 keeps centered pinhole
};

inline float camera_cx_px(const CameraParams& cam, uint32_t width) {
    return 0.5f * static_cast<float>(width - 1u) + cam.cx_offset_frac * static_cast<float>(width);
}

inline float camera_cy_px(const CameraParams& cam, uint32_t height) {
    return 0.5f * static_cast<float>(height - 1u) + cam.cy_offset_frac * static_cast<float>(height);
}

struct GaussianScene {
    uint32_t count = 0;
    uint32_t sh_degree = 3;
    float compact_box_mult = 0.25f;
    // Flat row-major host arrays:
    const float* means3D = nullptr;     // [count * 3]
    const float* scales_raw = nullptr;  // [count * 3] (log scale)
    const float* rotations = nullptr;   // [count * 4] (w, x, y, z)
    const float* opacities = nullptr;   // [count]     (logit opacity)
    const float* sh_dc = nullptr;       // [count * 3]
    // Provide EITHER quantized sh_rest_q (InstantGS int8 blocks) OR float sh_rest_f ([count, 3, 15]).
    const int8_t* sh_rest_q = nullptr;
    size_t sh_rest_q_bytes = 0;
    const float* sh_rest_f = nullptr;   // [count * 45]
    const float* opacity_linear = nullptr;  // optional SOG v3 linear opacity (supports A > 1)
    bool compact_fp16 = false;          // Wave 10: inference-only 24B half-precision geom+DC layout
};

struct RenderTimings {
    double preprocess_ms = 0.0;
    double scan_ms = 0.0;
    double duplicate_ms = 0.0;
    double sort_ms = 0.0;
    double ranges_ms = 0.0;
    double forward_ms = 0.0;
    double total_ms = 0.0;
    uint32_t total_pairs = 0;
    uint32_t sort_passes = 0;
};

struct ExternalBufferRef {
    uintptr_t mtl_buffer_ptr = 0;
    size_t byte_offset = 0;
    size_t size_bytes = 0;
};

class MetalRasterizer {
public:
    explicit MetalRasterizer(MetalContext& ctx);
    ~MetalRasterizer();

    void upload_gaussians(const GaussianScene& scene);
    // Zero-copy binding of external id<MTLBuffer> slices (e.g. PyTorch MPS tensors).
    void bind_external_gaussians(
        uint32_t count,
        uint32_t sh_degree,
        float compact_box_mult,
        const ExternalBufferRef& means3D,
        const ExternalBufferRef& scales_raw,
        const ExternalBufferRef& rotations,
        const ExternalBufferRef& opacities,
        const ExternalBufferRef& sh_dc,
        const ExternalBufferRef& sh_rest_f);
    void clear();
    uint32_t gaussian_count() const { return count_; }
    uint64_t forward_generation() const { return forward_generation_; }

    // Renders CHW float32 image into out_chw (size 3 * width * height).
    // Optionally fills detailed per-stage GPU timings (slightly slower due to per-stage waits).
    RenderTimings render_to_buffer(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        float scale_modifier,
        std::vector<float>& out_chw,
        bool profile_stages = false);

    // Renders RGBA/BGRA float-writable MTLTexture using a single Metal 4 indirect command buffer.
    // If out_signal_value is non-null, commits asynchronously on MTL4CommandQueue and writes the
    // MTLSharedEvent signal value for GPU-to-GPU sync; otherwise waits synchronously.
    RenderTimings render_to_texture(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        float scale_modifier,
        void* mtl_texture,
        uint64_t* out_signal_value = nullptr);

    // Renders Turbo inverse-depth map into RGBA/BGRA float-writable MTLTexture.
    RenderTimings render_depth_to_texture(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float near_depth, float far_depth,
        float scale_modifier,
        void* mtl_texture,
        uint64_t* out_signal_value = nullptr);

    // Wave 8: Single-pass temporal G-buffer render for MetalFX Temporal Upscaling.
    // Writes RGBA8 color, R32F NDC depth (0=near, 1=far), and RG16F motion vectors (prev - cur input pixels).
    RenderTimings render_temporal_to_textures(
        const CameraParams& cam,
        const float cur_c2w[16],
        const float prev_w2c[16],
        const CameraParams& prev_cam,
        uint32_t width, uint32_t height,
        float near_z, float far_z,
        float jitter_x, float jitter_y,
        const std::array<float, 3>& bg,
        float scale_modifier,
        void* out_color_tex,
        void* out_depth_tex,
        void* out_motion_tex,
        uint64_t* out_signal_value = nullptr);

    // Training-mode forward/backward API (reuses all binning/sort buffers on GPU).
    RenderTimings forward_training(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        float scale_modifier,
        MetalBuffer& out_chw_buf,
        bool profile_stages = false);

    // Split forward training API for single-encoder fused train steps.
    uint32_t forward_training_prepare(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        MetalBuffer& out_chw_buf,
        RenderTimings* timings = nullptr,
        bool profile_stages = false);

    // Async-safe split prepare API for overlapping GPU cb2(t-1) with cb1(t) submission.
    void* forward_training_prepare_submit_async(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier);

    uint32_t forward_training_prepare_finish_async(
        void* cb1,
        uint32_t width, uint32_t height,
        MetalBuffer& out_chw_buf,
        RenderTimings* timings = nullptr);

    // Wave 7: Single-CB GPU-driven indirect training API (eliminates cb1 -> CPU -> cb2 sync).
    void ensure_indirect_pair_capacity(uint32_t min_pairs);
    void force_indirect_pair_capacity(uint32_t cap);  // For overflow-recovery tests only.
    uint32_t indirect_pair_capacity() const { return indirect_pair_capacity_; }
    const MetalBuffer& indirect_state_buf() const { return indirect_state_; }
    bool read_indirect_overflow(uint32_t& out_total_pairs) const;
    void record_indirect_pairs(uint32_t total_pairs);
    void flush_pending_texture() const;
    bool consume_texture_overflow() const {
        const bool ov = last_texture_overflow_;
        last_texture_overflow_ = false;
        return ov;
    }

    void encode_training_prepare_and_bin_indirect(
        void* encoder,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        MetalBuffer& out_chw_buf);

    void encode_forward_training_render_indirect(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        MetalBuffer& out_chw_buf,
        MetalBuffer* out_depth_buf = nullptr,
        MetalBuffer* out_normal_buf = nullptr);

    void encode_compute_projected_normals(
        void* encoder,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier);

    void encode_backward_render_depth_normal(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& dL_dpixels_buf,
        const MetalBuffer& dL_ddepth_buf,
        const MetalBuffer& rendered_depth_buf,
        const MetalBuffer& dL_dnormal_buf,
        MetalBuffer& projected_grads_buf,
        MetalBuffer& grad_depth_proj_buf,
        MetalBuffer& grad_normal_proj_buf,
        bool force_encode = false,
        float distort_weight = 0.0f,
        const MetalBuffer* mask_u8 = nullptr);

    void encode_backward_add_normal_grad(
        void* encoder,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        const MetalBuffer& grad_normal_proj_buf,
        MetalBuffer& grad_rotations,
        bool indirect = false,
        MetalBuffer* grad_cam_pose = nullptr);

    void encode_backward_preprocess_indirect(
        void* encoder,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        const MetalBuffer& projected_grads_buf,
        MetalBuffer& grad_means3D,
        MetalBuffer& grad_scales_raw,
        MetalBuffer& grad_rotations,
        MetalBuffer& grad_opacities,
        MetalBuffer& grad_sh_dc,
        MetalBuffer& grad_sh_rest,
        const MetalBuffer* grad_depth_proj = nullptr,
        MetalBuffer* grad_cam_pose = nullptr);

    void encode_forward_training_render(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        MetalBuffer& out_chw_buf,
        RenderTimings* timings = nullptr);

    void encode_forward_training_render_depth(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        MetalBuffer& out_chw_buf,
        MetalBuffer& out_depth_buf,
        RenderTimings* timings = nullptr);

    void encode_forward_training_render_depth_normal(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        MetalBuffer& out_chw_buf,
        MetalBuffer& out_depth_buf,
        MetalBuffer& out_normal_buf,
        RenderTimings* timings = nullptr);

    void encode_backward_render(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& dL_dpixels_buf,
        MetalBuffer& projected_grads_buf,
        bool force_encode = false);

    void encode_backward_render_depth(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& dL_dpixels_buf,
        const MetalBuffer& dL_ddepth_buf,
        const MetalBuffer& rendered_depth_buf,
        MetalBuffer& projected_grads_buf,
        MetalBuffer& grad_depth_proj_buf,
        bool force_encode = false);

    void encode_backward_preprocess(
        void* encoder,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        const MetalBuffer& projected_grads_buf,
        MetalBuffer& grad_means3D,
        MetalBuffer& grad_scales_raw,
        MetalBuffer& grad_rotations,
        MetalBuffer& grad_opacities,
        MetalBuffer& grad_sh_dc,
        MetalBuffer& grad_sh_rest,
        const MetalBuffer* grad_depth_proj = nullptr,
        MetalBuffer* grad_cam_pose = nullptr);

    // Wave 6: Mip-Splatting 2D screen-space low-pass filter & 3D smoothing filter.
    void set_filter_2d_var(float v) { filter_2d_var_ = v; }
    float filter_2d_var() const { return filter_2d_var_; }
    // Wave 8: 2DGS planar disk mode.
    void set_2dgs(bool enabled) { is_2dgs_ = enabled; }
    bool is_2dgs() const { return is_2dgs_; }

    // Wave 16: Gossamer-inspired parallel tile-list slicing for straggler tiles (> 512 splats).
    void set_tile_slicing(bool enabled) { tile_slicing_ = enabled; }
    bool tile_slicing() const { return tile_slicing_; }
    void set_slice_cap_for_test(uint32_t cap) {
        slice_cap_ = 0u;
        slice_cap_override_ = cap;
    }
    const MetalBuffer& projected_normals_buf() const { return projected_normals_; }
    const MetalBuffer& normal_meta_buf() const { return normal_meta_; }
    const MetalBuffer& dist_meta_buf() const { return dist_meta_; }
    bool has_filter_3d() const { return has_filter_3d_; }
    void set_filter_3d_enabled(bool enabled) { has_filter_3d_ = enabled && filter_3d_var_.valid(); }
    const MetalBuffer& filter_3d_var_buf() const { return filter_3d_var_; }
    void set_filter_3d_values(const float* sigma3d_sq, uint32_t count);
    void compute_3d_filter(
        const std::vector<CameraParams>& cams,
        const std::vector<uint32_t>& widths,
        const std::vector<uint32_t>& heights,
        float filter_size = 0.2f);

    // Wave 10: FP16 compact inference layout (FP32 means3D + 24 B CompactGaussianHalf).
    bool is_compact_fp16() const { return compact_fp16_; }
    void enable_compact_fp16();
    void disable_compact_fp16();
    bool has_opacity_linear() const { return has_opacity_linear_; }

    // Packs FP32 sh_rest_f_ on GPU into InstantGS quantized int8 blocks.
    void quantize_sh_rest_gpu(MetalBuffer& out_q);
    void switch_to_quantized_sh_rest();
    void switch_to_float_sh_rest();
    bool sh_rest_has_float() const { return sh_rest_f_.valid() && sh_rest_f_.size_bytes() > 0; }
    size_t sh_rest_q_bytes() const { return sh_rest_q_.size_bytes(); }
    size_t gaussian_vram_bytes() const;

    // Inference-only inspection filters (0 = disabled).
    void set_min_opacity_cutoff(float v) { min_opacity_cutoff_ = v; }
    float min_opacity_cutoff() const { return min_opacity_cutoff_; }
    void set_max_scale_cutoff(float v) { max_scale_cutoff_ = v; }
    float max_scale_cutoff() const { return max_scale_cutoff_; }

    double backward_render(
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& dL_dpixels_buf,
        MetalBuffer& projected_grads_buf,
        void* external_cmd_buf = nullptr);

    double backward_preprocess(
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        const MetalBuffer& projected_grads_buf,
        MetalBuffer& grad_means3D,
        MetalBuffer& grad_scales_raw,
        MetalBuffer& grad_rotations,
        MetalBuffer& grad_opacities,
        MetalBuffer& grad_sh_dc,
        MetalBuffer& grad_sh_rest,
        void* external_cmd_buf = nullptr,
        const MetalBuffer* grad_depth_proj = nullptr,
        MetalBuffer* grad_cam_pose = nullptr);

    // Direct GPU parameter buffer accessors (for in-place Adam, densification, and PLY export).
    uint32_t sh_degree() const { return sh_degree_; }
    void set_sh_degree(uint32_t deg) { sh_degree_ = deg; }
    float compact_box_mult() const { return compact_box_mult_; }
    void set_compact_box_mult(float m) { compact_box_mult_ = m; }
    bool sh_rest_is_float() const { return sh_rest_is_float_; }
    void set_gaussian_count(uint32_t count);
    MetalBuffer& means3D_buf() { return means3D_; }
    MetalBuffer& scales_raw_buf() { return scales_raw_; }
    MetalBuffer& rotations_buf() { return rotations_; }
    MetalBuffer& opacities_buf() { return opacities_; }
    MetalBuffer& sh_dc_buf() { return sh_dc_; }
    MetalBuffer& sh_rest_f_buf() { return sh_rest_f_; }
    MetalBuffer& projected_buf() { return projected_; }
    MetalBuffer& visible_mask_buf() { return visible_mask_; }
    const MetalBuffer& compact_geom_buf() const { return compact_geom_; }
    const MetalBuffer& final_T_buf() const { return final_T_; }
    const MetalBuffer& tile_ranges_buf() const { return tile_ranges_; }
    const MetalBuffer& tile_max_contrib_buf() const { return tile_max_contrib_; }

    // Low-level GPU primitives exposed for unit testing.
    uint32_t exclusive_scan(MetalBuffer& input, MetalBuffer& output, uint32_t count, void* cmd_buf = nullptr);
    void radix_sort_pairs(
        MetalBuffer& keys_in, MetalBuffer& vals_in,
        uint32_t count, uint32_t active_bits,
        MetalBuffer** out_keys, MetalBuffer** out_vals,
        void* cmd_buf = nullptr);
    void radix_sort_pairs_u32(
        MetalBuffer& keys_in, MetalBuffer& vals_in,
        uint32_t count,
        MetalBuffer** out_keys, MetalBuffer** out_vals,
        void* cmd_buf = nullptr);
    void decode_sh_rest(const int8_t* sh_rest_q, size_t bytes, uint32_t count, std::vector<float>& out_rgb);

    // Last rendered pair count (for diagnostics).
    uint32_t last_pair_count() const { return last_pairs_; }

private:
    void encode_preprocess_inference(void* encoder, const PreprocessUniforms& pu, bool barrier_before = true);
    void dispatch_preprocess_inference(void* cmd_buf, const PreprocessUniforms& pu);

    void encode_exclusive_scan_on_encoder(
        void* encoder,
        const MetalBuffer& input,
        MetalBuffer& output,
        uint32_t count,
        uint32_t level,
        bool write_total);

    uint32_t encode_radix_sort_on_encoder(
        void* encoder,
        uint32_t count,
        uint32_t active_bits,
        MetalBuffer*& sorted_keys,
        MetalBuffer*& sorted_vals);

    uint32_t encode_radix_sort_u32_on_encoder(
        void* encoder,
        uint32_t count,
        MetalBuffer*& sorted_keys,
        MetalBuffer*& sorted_vals);

    void encode_binning_and_sort_on_encoder(
        void* encoder,
        const BinningUniforms& bu,
        MetalBuffer*& sorted_keys,
        MetalBuffer*& sorted_vals,
        uint32_t& sort_passes);

    void encode_exclusive_scan(
        void* cmd_buf,
        const MetalBuffer& input,
        MetalBuffer& output,
        uint32_t count,
        uint32_t level,
        bool write_total);

    uint32_t encode_radix_sort(
        void* cmd_buf,
        uint32_t count,
        uint32_t active_bits,
        MetalBuffer*& sorted_keys,
        MetalBuffer*& sorted_vals);

    void prepare_and_count(
        void* cmd_buf,
        const CameraParams& cam,
        uint32_t width, uint32_t height,
        float scale_modifier,
        uint32_t& grid_x, uint32_t& grid_y, uint32_t& num_tiles,
        float jitter_x = 0.0f, float jitter_y = 0.0f);

    void ensure_pair_capacity(uint32_t pairs);
    void encode_binning_and_sort_indirect_on_encoder(
        void* encoder,
        uint32_t width, uint32_t height,
        bool is_training);

    MetalContext& ctx_;

    // Uploaded Gaussian scene buffers.
    uint32_t count_ = 0;
    uint64_t forward_generation_ = 0;
    uint32_t sh_degree_ = 3;
    float compact_box_mult_ = 0.25f;
    float min_opacity_cutoff_ = 0.0f;
    float max_scale_cutoff_ = 0.0f;
    float filter_2d_var_ = 0.1f;
    bool has_filter_3d_ = false;
    bool is_2dgs_ = false;
    bool has_opacity_linear_ = false;
    bool compact_fp16_ = false;
    MetalBuffer opacity_linear_;
    MetalBuffer compact_geom_;
    bool sh_rest_is_float_ = false;
    MetalBuffer projected_normals_;
    MetalBuffer normal_meta_;
    MetalBuffer dist_meta_;
    MetalBuffer filter_3d_var_;
    MetalBuffer mip_cameras_buf_;
    MetalBuffer means3D_;
    MetalBuffer scales_raw_;
    MetalBuffer rotations_;
    MetalBuffer opacities_;
    MetalBuffer sh_dc_;
    MetalBuffer sh_rest_q_;
    MetalBuffer sh_rest_f_;

    // Per-Gaussian intermediate buffers.
    MetalBuffer projected_;
    MetalBuffer rgb_opacity_;
    MetalBuffer tiles_touched_;
    MetalBuffer point_offsets_;
    MetalBuffer total_pairs_buf_;

    // Scan hierarchy scratch buffers (up to 4 levels = >64B elements).
    MetalBuffer scan_sums_[4];
    MetalBuffer scan_sums_scanned_[4];

    // Radix sort & binning buffers.
    MetalBuffer keys_a_;
    MetalBuffer keys_b_;
    MetalBuffer vals_a_;
    MetalBuffer vals_b_;
    MetalBuffer histograms_;
    MetalBuffer histograms_scanned_;
    MetalBuffer tile_ranges_;

    // Output CHW buffer for render_to_buffer.
    MetalBuffer out_chw_buf_;

    // Training-mode auxiliary buffers.
    MetalBuffer clamped_mask_;
    MetalBuffer visible_mask_;
    MetalBuffer n_contrib_;
    MetalBuffer final_T_;
    MetalBuffer tile_max_contrib_;
    MetalBuffer* last_sorted_vals_ = nullptr;

    // Wave 7: GPU-driven indirect pipeline state.
    MetalBuffer indirect_state_;
    MetalBuffer dummy_pose_grad_;
    uint32_t indirect_pair_capacity_ = 0;
    uint32_t last_pairs_ = 0;
    uint32_t last_indirect_total_ = 0;
    bool indirect_cap_forced_ = false;
    mutable void* pending_tex_cb_ = nullptr;
    mutable bool last_texture_overflow_ = false;

    // Wave 16: Parallel tile-list slicing buffers.
    bool tile_slicing_ = true;
    bool last_fwd_used_slices_ = false;
    const MetalBuffer* last_fwd_out_chw_ = nullptr;
    uint32_t slice_cap_ = 0;
    uint32_t slice_cap_override_ = 0;
    MetalBuffer tile_slice_ranges_;
    MetalBuffer tile_slices_;
    MetalBuffer slice_states_;
    MetalBuffer slice_active_;
    MetalBuffer slice_meta_;

    void ensure_slice_buffers(uint32_t num_tiles);
    void encode_forward_training_sliced(
        void* encoder,
        uint32_t width, uint32_t height,
        const std::array<float, 3>& bg,
        const MetalBuffer& sorted_vals,
        MetalBuffer& out_chw_buf);
};

}  // namespace igs_metal
