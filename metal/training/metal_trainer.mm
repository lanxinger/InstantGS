#include "metal/training/metal_trainer.h"
#include "metal/shaders/shader_types.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace igs_metal {
namespace {

void zero_buffer(void* dev, MetalBuffer& buf, size_t bytes) {
    buf.resize(dev, bytes);
    if (bytes > 0) std::memset(buf.data(), 0, bytes);
}

float compute_psnr(const float* pred, const float* target, size_t n) {
    if (n == 0) return 0.0f;
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(pred[i]) - static_cast<double>(target[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(n);
    return mse > 0.0 ? static_cast<float>(-10.0 * std::log10(mse)) : 99.0f;
}

}  // namespace

MetalTrainer::MetalTrainer(MetalContext& ctx, MetalRasterizer& rasterizer)
    : ctx_(ctx), rast_(rasterizer) {
    loss_accum_ = ctx_.make_buffer(sizeof(float));
    reset_optimizer();
}

void MetalTrainer::reset_optimizer() {
    step_ = 0;
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return;
    void* dev = ctx_.mtl_device();
    const size_t p3 = static_cast<size_t>(P) * 3u * sizeof(float);
    const size_t p4 = static_cast<size_t>(P) * 4u * sizeof(float);
    const size_t p1 = static_cast<size_t>(P) * sizeof(float);
    const size_t p45 = static_cast<size_t>(P) * IGS_SH_REST_VALUES * sizeof(float);

    zero_buffer(dev, m_means3D_, p3);   zero_buffer(dev, v_means3D_, p3);
    zero_buffer(dev, m_scales_, p3);    zero_buffer(dev, v_scales_, p3);
    zero_buffer(dev, m_rotations_, p4); zero_buffer(dev, v_rotations_, p4);
    zero_buffer(dev, m_opacities_, p1); zero_buffer(dev, v_opacities_, p1);
    zero_buffer(dev, m_sh_dc_, p3);     zero_buffer(dev, v_sh_dc_, p3);
    zero_buffer(dev, m_sh_rest_, p45);  zero_buffer(dev, v_sh_rest_, p45);

    projected_grads_.resize(dev, static_cast<size_t>(P) * IGS_PROJ_GRAD_FIELDS * sizeof(float));
    grad_means3D_.resize(dev, p3);
    grad_scales_.resize(dev, p3);
    grad_rotations_.resize(dev, p4);
    grad_opacities_.resize(dev, p1);
    grad_sh_dc_.resize(dev, p3);
    grad_sh_rest_.resize(dev, p45);
}

float MetalTrainer::compute_loss(
    const MetalBuffer& pred_chw,
    const MetalBuffer& target_chw,
    uint32_t width, uint32_t height,
    const LossConfig& cfg,
    MetalBuffer& dL_dpixels_out,
    double* out_ms) {
    void* dev = ctx_.mtl_device();
    const uint32_t C = 3u;
    const size_t total_elems = static_cast<size_t>(width) * static_cast<size_t>(height) * C;
    const size_t bytes = total_elems * sizeof(float);

    dm_mu1_.resize(dev, bytes);
    dm_s11_.resize(dev, bytes);
    dm_s12_.resize(dev, bytes);
    dL_dpixels_out.resize(dev, bytes);
    loss_accum_.data_as<float>()[0] = 0.0f;

    LossUniforms u{};
    u.width = width;
    u.height = height;
    u.channels = C;
    u.lambda_l1 = cfg.lambda_l1;
    u.lambda_dssim = cfg.lambda_dssim;
    u.lambda_l2 = cfg.lambda_l2;
    u.C1 = cfg.C1;
    u.C2 = cfg.C2;
    u.inv_count = 1.0f / static_cast<float>(total_elems);

    void* cb = ctx_.begin_command_buffer();
    ctx_.dispatch_compute(cb, "loss_ssim_moments",
                          {{pred_chw.mtl_buffer(), 0},
                           {target_chw.mtl_buffer(), 0},
                           {dm_mu1_.mtl_buffer(), 0},
                           {dm_s11_.mtl_buffer(), 0},
                           {dm_s12_.mtl_buffer(), 0},
                           {loss_accum_.mtl_buffer(), 0}},
                          {{&u, sizeof(u)}},
                          width, height, C,
                          16, 8, 1);
    ctx_.dispatch_compute(cb, "loss_combine_grad",
                          {{pred_chw.mtl_buffer(), 0},
                           {target_chw.mtl_buffer(), 0},
                           {dm_mu1_.mtl_buffer(), 0},
                           {dm_s11_.mtl_buffer(), 0},
                           {dm_s12_.mtl_buffer(), 0},
                           {dL_dpixels_out.mtl_buffer(), 0}},
                          {{&u, sizeof(u)}},
                          width, height, C,
                          16, 8, 1);
    const double ms = MetalContext::commit_and_wait(cb);
    if (out_ms) *out_ms = ms;
    return loss_accum_.data_as<float>()[0];
}

double MetalTrainer::apply_adam_all(const AdamConfig& cfg, void* external_cmd_buf) {
    const uint32_t P = rast_.gaussian_count();
    if (P == 0u) return 0.0;
    ++step_;

    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(step_));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(step_));
    const float inv_bc1 = static_cast<float>(1.0 / bc1);
    const float inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));

    void* cb = external_cmd_buf ? external_cmd_buf : ctx_.begin_command_buffer();
    auto step_group = [&](MetalBuffer& param, MetalBuffer& grad, MetalBuffer& m, MetalBuffer& v,
                          uint32_t count, float lr, float scale_reg) {
        if (count == 0u || lr == 0.0f) return;
        AdamUniforms u{};
        u.count = count;
        u.step = step_;
        u.lr = lr;
        u.beta1 = cfg.beta1;
        u.beta2 = cfg.beta2;
        u.eps = cfg.eps;
        u.inv_bc1 = inv_bc1;
        u.inv_bc2_sqrt = inv_bc2_sqrt;
        u.scale_reg = scale_reg;
        ctx_.dispatch_compute(cb, "adam_step_fp32",
                              {{param.mtl_buffer(), 0},
                               {grad.mtl_buffer(), 0},
                               {m.mtl_buffer(), 0},
                               {v.mtl_buffer(), 0}},
                              {{&u, sizeof(u)}},
                              count, 1, 1, 256, 1, 1);
    };

    step_group(rast_.means3D_buf(), grad_means3D_, m_means3D_, v_means3D_, P * 3u, cfg.lr_xyz, 0.0f);
    step_group(rast_.scales_raw_buf(), grad_scales_, m_scales_, v_scales_, P * 3u, cfg.lr_scales, cfg.scale_reg);
    step_group(rast_.rotations_buf(), grad_rotations_, m_rotations_, v_rotations_, P * 4u, cfg.lr_rotations, 0.0f);
    step_group(rast_.opacities_buf(), grad_opacities_, m_opacities_, v_opacities_, P, cfg.lr_opacities, 0.0f);
    step_group(rast_.sh_dc_buf(), grad_sh_dc_, m_sh_dc_, v_sh_dc_, P * 3u, cfg.lr_sh_dc, 0.0f);
    if (rast_.sh_rest_is_float() && rast_.sh_degree() > 0u) {
        step_group(rast_.sh_rest_f_buf(), grad_sh_rest_, m_sh_rest_, v_sh_rest_,
                   P * IGS_SH_REST_VALUES, cfg.lr_sh_rest, 0.0f);
    }

    if (!external_cmd_buf) {
        return MetalContext::commit_and_wait(cb);
    }
    return 0.0;
}

TrainStepResult MetalTrainer::train_step(
    const CameraParams& cam,
    uint32_t width, uint32_t height,
    const std::array<float, 3>& bg,
    const MetalBuffer& target_chw,
    const LossConfig& loss_cfg,
    const AdamConfig& adam_cfg,
    float scale_modifier,
    bool profile_stages) {
    TrainStepResult res{};
    const auto fwd_t = rast_.forward_training(cam, width, height, bg, scale_modifier, pred_chw_, profile_stages);
    res.forward_ms = fwd_t.total_ms;
    res.pairs = fwd_t.total_pairs;

    const size_t n_elems = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    res.loss = compute_loss(pred_chw_, target_chw, width, height, loss_cfg, dL_dpixels_, &res.loss_ms);
    res.psnr = compute_psnr(pred_chw_.data_as<float>(), target_chw.data_as<float>(), n_elems);

    if (profile_stages) {
        res.backward_render_ms = rast_.backward_render(width, height, bg, dL_dpixels_, projected_grads_, nullptr);
        res.backward_preprocess_ms = rast_.backward_preprocess(
            cam, width, height, scale_modifier, projected_grads_,
            grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_, grad_sh_dc_, grad_sh_rest_, nullptr);
        res.adam_ms = apply_adam_all(adam_cfg, nullptr);
    } else {
        void* cb = ctx_.begin_command_buffer();
        rast_.backward_render(width, height, bg, dL_dpixels_, projected_grads_, cb);
        rast_.backward_preprocess(
            cam, width, height, scale_modifier, projected_grads_,
            grad_means3D_, grad_scales_, grad_rotations_, grad_opacities_, grad_sh_dc_, grad_sh_rest_, cb);
        apply_adam_all(adam_cfg, cb);
        res.backward_render_ms = MetalContext::commit_and_wait(cb);
    }

    res.total_ms = res.forward_ms + res.loss_ms + res.backward_render_ms
                 + res.backward_preprocess_ms + res.adam_ms;
    return res;
}

void MetalTrainer::export_ply(const std::string& path) const {
    const uint32_t P = rast_.gaussian_count();
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY for writing: " + path);

    f << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << P << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < IGS_SH_REST_VALUES; ++i) {
        f << "property float f_rest_" << i << "\n";
    }
    f << "property float opacity\n"
      << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
      << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
      << "end_header\n";

    const float* xyz = rast_.means3D_buf().data_as<float>();
    const float* dc = rast_.sh_dc_buf().data_as<float>();
    const float* rest = rast_.sh_rest_is_float() ? rast_.sh_rest_f_buf().data_as<float>() : nullptr;
    const float* op = rast_.opacities_buf().data_as<float>();
    const float* sc = rast_.scales_raw_buf().data_as<float>();
    const float* rot = rast_.rotations_buf().data_as<float>();
    const float zeros[IGS_SH_REST_VALUES] = {};

    for (uint32_t i = 0; i < P; ++i) {
        f.write(reinterpret_cast<const char*>(xyz + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(dc + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(rest ? (rest + IGS_SH_REST_VALUES * i) : zeros),
                IGS_SH_REST_VALUES * sizeof(float));
        f.write(reinterpret_cast<const char*>(op + i), sizeof(float));
        f.write(reinterpret_cast<const char*>(sc + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(rot + 4u * i), 4u * sizeof(float));
    }
    if (!f) throw std::runtime_error("Failed while writing PLY: " + path);
}

}  // namespace igs_metal
