#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/live_train_session.h"
#include "metal/training/metal_trainer.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

using FArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

std::array<float, 3> to_bg(const py::sequence& seq) {
    if (py::len(seq) != 3) throw std::invalid_argument("bg must have length 3");
    return {seq[0].cast<float>(), seq[1].cast<float>(), seq[2].cast<float>()};
}

igs_metal::CameraParams make_cam_from_seq(
    const py::object& viewmatrix_obj,
    const py::object& campos_obj,
    float tan_fovx,
    float tan_fovy) {
    FArray vm = viewmatrix_obj.cast<FArray>();
    FArray cp = campos_obj.cast<FArray>();
    if (vm.size() != 16) throw std::invalid_argument("viewmatrix must have 16 elements");
    if (cp.size() != 3) throw std::invalid_argument("campos must have 3 elements");
    igs_metal::CameraParams cam{};
    std::memcpy(cam.viewmatrix, vm.data(), 16 * sizeof(float));
    std::memcpy(cam.campos, cp.data(), 3 * sizeof(float));
    cam.tan_fovx = tan_fovx;
    cam.tan_fovy = tan_fovy;
    return cam;
}

py::dict timings_to_dict(const igs_metal::RenderTimings& t) {
    py::dict d;
    d["preprocess_ms"] = t.preprocess_ms;
    d["scan_ms"] = t.scan_ms;
    d["duplicate_ms"] = t.duplicate_ms;
    d["sort_ms"] = t.sort_ms;
    d["ranges_ms"] = t.ranges_ms;
    d["forward_ms"] = t.forward_ms;
    d["total_ms"] = t.total_ms;
    d["total_pairs"] = t.total_pairs;
    d["sort_passes"] = t.sort_passes;
    return d;
}

struct PyRasterizer {
    igs_metal::MetalContext& ctx;
    igs_metal::MetalRasterizer rast;
    igs_metal::MetalBuffer out_chw;
    igs_metal::MetalBuffer ext_out_mps;
    igs_metal::MetalBuffer dL_dpixels;
    igs_metal::MetalBuffer proj_grads;
    igs_metal::MetalBuffer g_xyz, g_sc, g_rot, g_op, g_dc, g_rest;
    igs_metal::MetalBuffer sh_q;

    explicit PyRasterizer(igs_metal::MetalContext& c) : ctx(c), rast(c) {}

    void upload_gaussians(
        FArray means3D,
        FArray scales,
        FArray rotations,
        FArray opacities,
        FArray sh_dc,
        py::object sh_rest_obj,
        uint32_t sh_degree,
        float compact_box_mult) {
        if (means3D.ndim() != 2 || means3D.shape(1) != 3)
            throw std::invalid_argument("means3D must have shape [P, 3]");
        const uint32_t P = static_cast<uint32_t>(means3D.shape(0));
        if (scales.size() != ssize_t(P) * 3)
            throw std::invalid_argument("scales must have P*3 elements");
        if (rotations.size() != ssize_t(P) * 4)
            throw std::invalid_argument("rotations must have P*4 elements");
        if (opacities.size() != ssize_t(P))
            throw std::invalid_argument("opacities must have P elements");
        if (sh_dc.size() != ssize_t(P) * 3)
            throw std::invalid_argument("sh_dc must have P*3 elements");

        std::vector<float> zero_rest;
        std::optional<FArray> sr_holder;
        const float* rest_ptr = nullptr;
        if (!sh_rest_obj.is_none()) {
            sr_holder.emplace(sh_rest_obj.cast<FArray>());
            if (sr_holder->size() != ssize_t(P) * IGS_SH_REST_VALUES)
                throw std::invalid_argument("sh_rest must have P*45 elements ([P, 3, 15] or [P, 45])");
            rest_ptr = sr_holder->data();
        } else {
            zero_rest.assign(static_cast<size_t>(P) * IGS_SH_REST_VALUES, 0.0f);
            rest_ptr = zero_rest.data();
        }

        igs_metal::GaussianScene gs{};
        gs.count = P;
        gs.sh_degree = sh_degree;
        gs.compact_box_mult = compact_box_mult;
        gs.means3D = means3D.data();
        gs.scales_raw = scales.data();
        gs.rotations = rotations.data();
        gs.opacities = opacities.data();
        gs.sh_dc = sh_dc.data();
        gs.sh_rest_f = rest_ptr;
        rast.upload_gaussians(gs);
    }

    py::tuple render(const igs_metal::CameraParams& cam, uint32_t width, uint32_t height,
                     const py::sequence& bg, float scale_modifier) {
        std::vector<float> img;
        const auto t = rast.render_to_buffer(cam, width, height, to_bg(bg), scale_modifier, img, false);
        py::array_t<float> out({ssize_t(3), ssize_t(height), ssize_t(width)});
        std::memcpy(out.mutable_data(), img.data(), img.size() * sizeof(float));
        return py::make_tuple(std::move(out), timings_to_dict(t));
    }

    py::tuple forward_training(const igs_metal::CameraParams& cam, uint32_t width, uint32_t height,
                               const py::sequence& bg, float scale_modifier) {
        const auto t = rast.forward_training(cam, width, height, to_bg(bg), scale_modifier, out_chw, false);
        const size_t n = size_t(3) * width * height;
        py::array_t<float> out({ssize_t(3), ssize_t(height), ssize_t(width)});
        std::memcpy(out.mutable_data(), out_chw.data(), n * sizeof(float));
        return py::make_tuple(std::move(out), timings_to_dict(t));
    }

    py::dict backward(const igs_metal::CameraParams& cam, uint32_t width, uint32_t height,
                      const py::sequence& bg, FArray dL_dpixels_arr, float scale_modifier) {
        const ssize_t expected = ssize_t(3) * width * height;
        if (dL_dpixels_arr.size() != expected)
            throw std::invalid_argument("dL_dpixels size must be 3*height*width");
        dL_dpixels.upload(ctx.mtl_device(), dL_dpixels_arr.data(), static_cast<size_t>(expected) * sizeof(float));

        const uint32_t P = rast.gaussian_count();
        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render(enc, width, height, to_bg(bg), dL_dpixels, proj_grads);
        rast.encode_backward_preprocess(enc, cam, width, height, scale_modifier, proj_grads,
                                        g_xyz, g_sc, g_rot, g_op, g_dc, g_rest);
        igs_metal::MetalContext::end_compute_encoder(enc);
        igs_metal::MetalContext::commit_and_wait(cb);

        auto copy_arr = [&](const igs_metal::MetalBuffer& buf, std::vector<ssize_t> shape) {
            py::array_t<float> arr(shape);
            const size_t bytes = static_cast<size_t>(arr.size()) * sizeof(float);
            if (bytes > 0) std::memcpy(arr.mutable_data(), buf.data(), bytes);
            return arr;
        };

        py::dict grads;
        grads["means3D"] = copy_arr(g_xyz, {ssize_t(P), 3});
        grads["scales"] = copy_arr(g_sc, {ssize_t(P), 3});
        grads["rotations"] = copy_arr(g_rot, {ssize_t(P), 4});
        grads["opacities"] = copy_arr(g_op, {ssize_t(P), 1});
        grads["sh_dc"] = copy_arr(g_dc, {ssize_t(P), 3});
        grads["sh_rest"] = copy_arr(g_rest, {ssize_t(P), 3, IGS_SH_REST_COEFFS});
        return grads;
    }

    py::array_t<int8_t> quantize_sh_rest() {
        rast.quantize_sh_rest_gpu(sh_q);
        const ssize_t n = static_cast<ssize_t>(sh_q.size_bytes());
        py::array_t<int8_t> arr(n);
        if (n > 0) std::memcpy(arr.mutable_data(), sh_q.data(), static_cast<size_t>(n));
        return arr;
    }

    static igs_metal::ExternalBufferRef to_ext_ref(const py::tuple& t) {
        if (t.size() != 3)
            throw std::invalid_argument("MPS buffer tuple must be (storage_ptr, byte_offset, size_bytes)");
        igs_metal::ExternalBufferRef r{};
        r.mtl_buffer_ptr = static_cast<uintptr_t>(t[0].cast<uint64_t>());
        r.byte_offset = t[1].cast<size_t>();
        r.size_bytes = t[2].cast<size_t>();
        return r;
    }

    void bind_mps_gaussians(
        uint32_t P,
        uint32_t sh_degree,
        float compact_box_mult,
        const py::tuple& xyz_t,
        const py::tuple& sc_t,
        const py::tuple& rot_t,
        const py::tuple& op_t,
        const py::tuple& dc_t,
        const py::object& rest_obj) {
        igs_metal::ExternalBufferRef rest_ref{};
        if (!rest_obj.is_none()) {
            rest_ref = to_ext_ref(rest_obj.cast<py::tuple>());
        }
        rast.bind_external_gaussians(
            P, sh_degree, compact_box_mult,
            to_ext_ref(xyz_t), to_ext_ref(sc_t), to_ext_ref(rot_t),
            to_ext_ref(op_t), to_ext_ref(dc_t), rest_ref);
    }

    py::dict forward_training_mps(
        const igs_metal::CameraParams& cam,
        uint32_t width, uint32_t height,
        const py::sequence& bg,
        float scale_modifier,
        const py::tuple& out_t) {
        const auto out_ref = to_ext_ref(out_t);
        ext_out_mps.wrap_external(reinterpret_cast<void*>(out_ref.mtl_buffer_ptr),
                                  out_ref.byte_offset, out_ref.size_bytes, ctx.mtl_device());
        const auto t = rast.forward_training(cam, width, height, to_bg(bg), scale_modifier, ext_out_mps, false);
        return timings_to_dict(t);
    }

    void backward_mps(
        const igs_metal::CameraParams& cam,
        uint32_t width, uint32_t height,
        const py::sequence& bg,
        float scale_modifier,
        const py::tuple& dL_t,
        const py::tuple& g_xyz_t,
        const py::tuple& g_sc_t,
        const py::tuple& g_rot_t,
        const py::tuple& g_op_t,
        const py::tuple& g_dc_t,
        const py::object& g_rest_obj) {
        auto wrap = [&](const py::tuple& tup) {
            const auto r = to_ext_ref(tup);
            igs_metal::MetalBuffer b;
            b.wrap_external(reinterpret_cast<void*>(r.mtl_buffer_ptr),
                            r.byte_offset, r.size_bytes, ctx.mtl_device());
            return b;
        };
        igs_metal::MetalBuffer ext_dL = wrap(dL_t);
        igs_metal::MetalBuffer ext_xyz = wrap(g_xyz_t);
        igs_metal::MetalBuffer ext_sc = wrap(g_sc_t);
        igs_metal::MetalBuffer ext_rot = wrap(g_rot_t);
        igs_metal::MetalBuffer ext_op = wrap(g_op_t);
        igs_metal::MetalBuffer ext_dc = wrap(g_dc_t);
        igs_metal::MetalBuffer ext_rest;
        igs_metal::MetalBuffer* rest_ptr = &g_rest;
        if (!g_rest_obj.is_none()) {
            ext_rest = wrap(g_rest_obj.cast<py::tuple>());
            rest_ptr = &ext_rest;
        }

        void* cb = ctx.begin_command_buffer();
        void* enc = ctx.begin_compute_encoder(cb);
        rast.encode_backward_render(enc, width, height, to_bg(bg), ext_dL, proj_grads);
        rast.encode_backward_preprocess(enc, cam, width, height, scale_modifier, proj_grads,
                                        ext_xyz, ext_sc, ext_rot, ext_op, ext_dc, *rest_ptr);
        igs_metal::MetalContext::end_compute_encoder(enc);
        igs_metal::MetalContext::commit_and_wait(cb);
    }
};

struct PyTrainer {
    igs_metal::MetalContext& ctx;
    igs_metal::MetalTrainer trainer;
    igs_metal::MetalBuffer pred_buf, targ_buf, mask_buf, grad_buf;
    igs_metal::MetalBuffer pdepth_buf, gtdepth_buf, finalT_buf, gdepth_buf;

    PyTrainer(igs_metal::MetalContext& c, PyRasterizer& r, bool fp16_sh_moments)
        : ctx(c), trainer(c, r.rast) {
        trainer.set_fp16_sh_moments(fp16_sh_moments);
    }

    const igs_metal::MetalBuffer* upload_optional_mask(const py::object& mask_obj, uint32_t W, uint32_t H,
                                                       uint32_t& out_valid_pixels) {
        out_valid_pixels = W * H;
        if (mask_obj.is_none()) return nullptr;
        py::array_t<uint8_t, py::array::c_style> u8_arr;
        std::vector<uint8_t> tmp(size_t(W) * H);
        py::array raw = mask_obj.cast<py::array>();
        if (raw.ndim() != 2 || raw.shape(0) != ssize_t(H) || raw.shape(1) != ssize_t(W))
            throw std::invalid_argument("mask must have shape [H, W]");
        if (py::isinstance<py::array_t<uint8_t>>(mask_obj) || py::isinstance<py::array_t<bool>>(mask_obj)) {
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> ma = mask_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
            const uint8_t* src = ma.data();
            uint32_t valid = 0u;
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = (src[i] != 0u) ? 255u : 0u;
                if (tmp[i]) ++valid;
            }
            out_valid_pixels = valid;
        } else {
            FArray mf = mask_obj.cast<FArray>();
            const float* src = mf.data();
            uint32_t valid = 0u;
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = (src[i] > 0.5f) ? 255u : 0u;
                if (tmp[i]) ++valid;
            }
            out_valid_pixels = valid;
        }
        mask_buf.upload(ctx.mtl_device(), tmp.data(), tmp.size());
        return &mask_buf;
    }

    py::tuple compute_loss(FArray pred, FArray target, float lambda_l1, float lambda_dssim, float lambda_l2,
                           const py::object& mask_obj) {
        if (pred.ndim() != 3 || pred.shape(0) != 3)
            throw std::invalid_argument("pred must have shape [3, H, W]");
        const uint32_t H = static_cast<uint32_t>(pred.shape(1));
        const uint32_t W = static_cast<uint32_t>(pred.shape(2));
        const size_t n = size_t(3) * H * W;
        if (target.size() != ssize_t(n))
            throw std::invalid_argument("target must match pred shape");

        pred_buf.upload(ctx.mtl_device(), pred.data(), n * sizeof(float));
        targ_buf.upload(ctx.mtl_device(), target.data(), n * sizeof(float));
        uint32_t vp = 0u;
        const auto* mp = upload_optional_mask(mask_obj, W, H, vp);
        igs_metal::LossConfig lc{lambda_l1, lambda_dssim, lambda_l2, 1e-4f, 9e-4f};
        const float loss = trainer.compute_loss(pred_buf, targ_buf, W, H, lc, grad_buf, nullptr, mp, vp);
        const float mse = trainer.last_mse();

        py::array_t<float> g({ssize_t(3), ssize_t(H), ssize_t(W)});
        std::memcpy(g.mutable_data(), grad_buf.data(), n * sizeof(float));
        return py::make_tuple(loss, mse, std::move(g));
    }

    py::tuple eval_psnr_ssim(FArray pred, FArray target, const py::object& mask_obj) {
        if (pred.ndim() != 3 || pred.shape(0) != 3)
            throw std::invalid_argument("pred must have shape [3, H, W]");
        const uint32_t H = static_cast<uint32_t>(pred.shape(1));
        const uint32_t W = static_cast<uint32_t>(pred.shape(2));
        const size_t n = size_t(3) * H * W;
        if (target.size() != ssize_t(n))
            throw std::invalid_argument("target must match pred shape");

        pred_buf.upload(ctx.mtl_device(), pred.data(), n * sizeof(float));
        targ_buf.upload(ctx.mtl_device(), target.data(), n * sizeof(float));
        uint32_t vp = 0u;
        const auto* mp = upload_optional_mask(mask_obj, W, H, vp);
        float psnr = 0.0f, ssim = 0.0f;
        trainer.eval_psnr_ssim(pred_buf, targ_buf, W, H, psnr, ssim, mp, vp);
        return py::make_tuple(psnr, ssim);
    }

    py::tuple compute_depth_loss(
        FArray pred_depth, FArray gt_depth,
        const py::object& final_T_obj,
        const std::string& mode,
        float lambda_depth,
        float min_depth,
        const py::object& mask_obj) {
        if (pred_depth.ndim() != 2)
            throw std::invalid_argument("pred_depth must have shape [H, W]");
        const uint32_t H = static_cast<uint32_t>(pred_depth.shape(0));
        const uint32_t W = static_cast<uint32_t>(pred_depth.shape(1));
        const size_t n = size_t(H) * W;
        if (gt_depth.size() != ssize_t(n))
            throw std::invalid_argument("gt_depth must match pred_depth shape");

        pdepth_buf.upload(ctx.mtl_device(), pred_depth.data(), n * sizeof(float));
        gtdepth_buf.upload(ctx.mtl_device(), gt_depth.data(), n * sizeof(float));
        if (final_T_obj.is_none()) {
            std::vector<float> zt(n, 0.0f);
            finalT_buf.upload(ctx.mtl_device(), zt.data(), n * sizeof(float));
        } else {
            FArray ft = final_T_obj.cast<FArray>();
            if (ft.size() != ssize_t(n)) throw std::invalid_argument("final_T must match pred_depth shape");
            finalT_buf.upload(ctx.mtl_device(), ft.data(), n * sizeof(float));
        }
        uint32_t vp = 0u;
        const auto* mp = upload_optional_mask(mask_obj, W, H, vp);
        igs_metal::DepthLossConfig dc{};
        dc.lambda_depth = lambda_depth;
        dc.min_depth = min_depth;
        if (mode == "inv") dc.mode = igs_metal::DepthMode::Inv;
        else if (mode == "metric") dc.mode = igs_metal::DepthMode::Metric;
        else if (mode == "pearson") dc.mode = igs_metal::DepthMode::Pearson;
        else if (mode == "pearson_disp") dc.mode = igs_metal::DepthMode::PearsonDisp;
        else throw std::invalid_argument("mode must be inv|metric|pearson|pearson_disp");

        const float loss = trainer.compute_depth_loss(pdepth_buf, gtdepth_buf, finalT_buf, W, H, dc, gdepth_buf, mp);
        py::array_t<float> g({ssize_t(H), ssize_t(W)});
        std::memcpy(g.mutable_data(), gdepth_buf.data(), n * sizeof(float));
        return py::make_tuple(loss, std::move(g));
    }

    py::dict train_step(
        const igs_metal::CameraParams& cam,
        FArray target,
        const py::sequence& bg,
        float lambda_l1, float lambda_dssim, float lambda_l2,
        float lr_xyz, float lr_scales, float lr_rotations,
        float lr_opacities, float lr_sh_dc, float lr_sh_rest,
        float beta1, float beta2, float eps, float scale_reg,
        float opacity_reg, const py::object& mask_obj) {
        if (target.ndim() != 3 || target.shape(0) != 3)
            throw std::invalid_argument("target must have shape [3, H, W]");
        const uint32_t H = static_cast<uint32_t>(target.shape(1));
        const uint32_t W = static_cast<uint32_t>(target.shape(2));
        const size_t n = size_t(3) * H * W;
        targ_buf.upload(ctx.mtl_device(), target.data(), n * sizeof(float));
        uint32_t vp = 0u;
        const auto* mp = upload_optional_mask(mask_obj, W, H, vp);

        igs_metal::LossConfig lc{lambda_l1, lambda_dssim, lambda_l2, 1e-4f, 9e-4f};
        igs_metal::AdamConfig ac{};
        ac.lr_xyz = lr_xyz; ac.lr_scales = lr_scales; ac.lr_rotations = lr_rotations;
        ac.lr_opacities = lr_opacities; ac.lr_sh_dc = lr_sh_dc; ac.lr_sh_rest = lr_sh_rest;
        ac.beta1 = beta1; ac.beta2 = beta2; ac.eps = eps;
        ac.scale_reg = scale_reg; ac.opacity_reg = opacity_reg;

        const auto res = trainer.train_step(cam, W, H, to_bg(bg), targ_buf, lc, ac, 1.0f, false, mp, vp);
        py::dict out;
        out["loss"] = res.loss;
        out["psnr"] = res.psnr;
        out["total_ms"] = res.total_ms;
        out["pairs"] = res.pairs;
        return out;
    }
};

}  // namespace

PYBIND11_MODULE(_instantgs_metal, m) {
    m.doc() = "InstantGS Apple Silicon Metal 3.1 bindings";

    py::class_<igs_metal::MetalContext>(m, "MetalContext")
        .def(py::init<const std::string&>(), py::arg("metallib_path") = "")
        .def("device_name", &igs_metal::MetalContext::device_name)
        .def("max_working_set_bytes", &igs_metal::MetalContext::recommended_max_working_set_bytes)
        .def("max_threadgroup_memory_bytes", &igs_metal::MetalContext::max_threadgroup_memory_bytes);

    py::class_<igs_metal::CameraParams>(m, "CameraParams")
        .def(py::init<>())
        .def(py::init(&make_cam_from_seq),
             py::arg("viewmatrix"), py::arg("campos"), py::arg("tan_fovx"), py::arg("tan_fovy"))
        .def_readwrite("tan_fovx", &igs_metal::CameraParams::tan_fovx)
        .def_readwrite("tan_fovy", &igs_metal::CameraParams::tan_fovy)
        .def_property(
            "viewmatrix",
            [](const igs_metal::CameraParams& c) {
                return std::vector<float>(c.viewmatrix, c.viewmatrix + 16);
            },
            [](igs_metal::CameraParams& c, FArray a) {
                if (a.size() != 16) throw std::invalid_argument("viewmatrix must have 16 elements");
                std::memcpy(c.viewmatrix, a.data(), 16 * sizeof(float));
            })
        .def_property(
            "campos",
            [](const igs_metal::CameraParams& c) {
                return std::vector<float>(c.campos, c.campos + 3);
            },
            [](igs_metal::CameraParams& c, FArray a) {
                if (a.size() != 3) throw std::invalid_argument("campos must have 3 elements");
                std::memcpy(c.campos, a.data(), 3 * sizeof(float));
            });

    py::class_<PyRasterizer>(m, "MetalRasterizer")
        .def(py::init<igs_metal::MetalContext&>(), py::arg("ctx"), py::keep_alive<1, 2>())
        .def("upload_gaussians", &PyRasterizer::upload_gaussians,
             py::arg("means3D"), py::arg("scales"), py::arg("rotations"),
             py::arg("opacities"), py::arg("sh_dc"),
             py::arg("sh_rest") = py::none(),
             py::arg("sh_degree") = 3u,
             py::arg("compact_box_mult") = 0.25f)
        .def("render", &PyRasterizer::render,
             py::arg("camera"), py::arg("width"), py::arg("height"),
             py::arg("bg") = py::make_tuple(0.0f, 0.0f, 0.0f),
             py::arg("scale_modifier") = 1.0f)
        .def("forward_training", &PyRasterizer::forward_training,
             py::arg("camera"), py::arg("width"), py::arg("height"),
             py::arg("bg") = py::make_tuple(0.0f, 0.0f, 0.0f),
             py::arg("scale_modifier") = 1.0f)
        .def("backward", &PyRasterizer::backward,
             py::arg("camera"), py::arg("width"), py::arg("height"),
             py::arg("bg"), py::arg("dL_dpixels"),
             py::arg("scale_modifier") = 1.0f)
        .def("bind_mps_gaussians", &PyRasterizer::bind_mps_gaussians,
             py::arg("count"), py::arg("sh_degree"), py::arg("compact_box_mult"),
             py::arg("means3D"), py::arg("scales"), py::arg("rotations"),
             py::arg("opacities"), py::arg("sh_dc"), py::arg("sh_rest") = py::none())
        .def("forward_training_mps", &PyRasterizer::forward_training_mps,
             py::arg("camera"), py::arg("width"), py::arg("height"),
             py::arg("bg"), py::arg("scale_modifier"), py::arg("out_buf"))
        .def("backward_mps", &PyRasterizer::backward_mps,
             py::arg("camera"), py::arg("width"), py::arg("height"),
             py::arg("bg"), py::arg("scale_modifier"),
             py::arg("dL_dpixels"),
             py::arg("grad_means3D"), py::arg("grad_scales"), py::arg("grad_rotations"),
             py::arg("grad_opacities"), py::arg("grad_sh_dc"),
             py::arg("grad_sh_rest") = py::none())
        .def("quantize_sh_rest", &PyRasterizer::quantize_sh_rest)
        .def("switch_to_quantized_sh_rest", [](PyRasterizer& r) { r.rast.switch_to_quantized_sh_rest(); })
        .def("switch_to_float_sh_rest", [](PyRasterizer& r) { r.rast.switch_to_float_sh_rest(); })
        .def("sh_rest_is_float", [](const PyRasterizer& r) { return r.rast.sh_rest_is_float(); })
        .def("gaussian_count", [](const PyRasterizer& r) { return r.rast.gaussian_count(); })
        .def("forward_generation", [](const PyRasterizer& r) { return r.rast.forward_generation(); })
        .def("sh_degree", [](const PyRasterizer& r) { return r.rast.sh_degree(); })
        .def("set_sh_degree", [](PyRasterizer& r, uint32_t d) { r.rast.set_sh_degree(d); })
        .def("set_compact_box_mult", [](PyRasterizer& r, float c) { r.rast.set_compact_box_mult(c); })
        .def("set_filter_2d_var", [](PyRasterizer& r, float v) { r.rast.set_filter_2d_var(v); })
        .def("filter_2d_var", [](const PyRasterizer& r) { return r.rast.filter_2d_var(); })
        .def("has_filter_3d", [](const PyRasterizer& r) { return r.rast.has_filter_3d(); })
        .def("compute_3d_filter",
             [](PyRasterizer& r,
                const std::vector<igs_metal::CameraParams>& cams,
                const std::vector<uint32_t>& widths,
                const std::vector<uint32_t>& heights,
                float filter_size) {
                 r.rast.compute_3d_filter(cams, widths, heights, filter_size);
             },
             py::arg("cameras"), py::arg("widths"), py::arg("heights"),
             py::arg("filter_size") = 0.2f);

    py::class_<PyTrainer>(m, "MetalTrainer")
        .def(py::init<igs_metal::MetalContext&, PyRasterizer&, bool>(),
             py::arg("ctx"), py::arg("rasterizer"), py::arg("fp16_sh_moments") = true,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("compute_loss", &PyTrainer::compute_loss,
             py::arg("pred_chw"), py::arg("target_chw"),
             py::arg("lambda_l1") = 0.8f, py::arg("lambda_dssim") = 0.2f, py::arg("lambda_l2") = 0.0f,
             py::arg("mask") = py::none())
        .def("eval_psnr_ssim", &PyTrainer::eval_psnr_ssim,
             py::arg("pred_chw"), py::arg("target_chw"), py::arg("mask") = py::none())
        .def("compute_depth_loss", &PyTrainer::compute_depth_loss,
             py::arg("pred_depth"), py::arg("gt_depth"),
             py::arg("final_T") = py::none(),
             py::arg("mode") = "inv",
             py::arg("lambda_depth") = 1.0f,
             py::arg("min_depth") = 0.05f,
             py::arg("mask") = py::none())
        .def("train_step", &PyTrainer::train_step,
             py::arg("camera"), py::arg("target_chw"),
             py::arg("bg") = py::make_tuple(0.0f, 0.0f, 0.0f),
             py::arg("lambda_l1") = 0.8f, py::arg("lambda_dssim") = 0.2f, py::arg("lambda_l2") = 0.0f,
             py::arg("lr_xyz") = 1.6e-3f, py::arg("lr_scales") = 5.0e-3f, py::arg("lr_rotations") = 1.0e-3f,
             py::arg("lr_opacities") = 5.0e-2f, py::arg("lr_sh_dc") = 2.5e-3f, py::arg("lr_sh_rest") = 1.25e-4f,
             py::arg("beta1") = 0.9f, py::arg("beta2") = 0.999f, py::arg("eps") = 1.0e-8f,
             py::arg("scale_reg") = 0.0f, py::arg("opacity_reg") = 0.0f, py::arg("mask") = py::none())
        .def("export_ply", [](const PyTrainer& t, const std::string& p) { t.trainer.export_ply(p); })
        .def("export_splat", [](const PyTrainer& t, const std::string& p) { t.trainer.export_splat(p); })
        .def("export_spz", [](const PyTrainer& t, const std::string& p, uint8_t fb) { t.trainer.export_spz(p, fb); },
             py::arg("path"), py::arg("fractional_bits") = uint8_t(12))
        .def("export_sog", [](const PyTrainer& t, const std::string& p, uint32_t k) { t.trainer.export_sog(p, k); },
             py::arg("path"), py::arg("sh_palette_size") = uint32_t(0))
        .def("set_fp16_sh_moments", [](PyTrainer& t, bool en) { t.trainer.set_fp16_sh_moments(en); })
        .def("fp16_sh_moments", [](const PyTrainer& t) { return t.trainer.fp16_sh_moments(); });

    py::class_<igs_metal::LiveTrainSession>(m, "LiveTrainSession")
        .def("step", &igs_metal::LiveTrainSession::step, py::arg("num_steps") = 1u)
        .def("save_checkpoint", &igs_metal::LiveTrainSession::save_checkpoint, py::arg("model_dir"))
        .def("export_splat", &igs_metal::LiveTrainSession::export_splat, py::arg("path"))
        .def("export_spz", &igs_metal::LiveTrainSession::export_spz,
             py::arg("path"), py::arg("fractional_bits") = uint8_t(12))
        .def("export_sog", &igs_metal::LiveTrainSession::export_sog,
             py::arg("path"), py::arg("sh_palette_size") = uint32_t(0))
        .def("iteration", &igs_metal::LiveTrainSession::iteration)
        .def("max_iterations", &igs_metal::LiveTrainSession::max_iterations)
        .def("gaussian_count", &igs_metal::LiveTrainSession::gaussian_count)
        .def("sh_degree", &igs_metal::LiveTrainSession::sh_degree)
        .def("last_loss", &igs_metal::LiveTrainSession::last_loss)
        .def("last_psnr", &igs_metal::LiveTrainSession::last_psnr)
        .def("train_elapsed_s", &igs_metal::LiveTrainSession::train_elapsed_s)
        .def("is_finished", &igs_metal::LiveTrainSession::is_finished);

    m.def("create_live_session",
          [](igs_metal::MetalContext& ctx,
             PyRasterizer& rast,
             const std::string& source_path,
             const std::string& images,
             int resolution,
             uint32_t iterations,
             bool eval_split,
             bool progressive,
             bool fp16_sh_moments,
             bool white_background,
             const std::string& masks_dir,
             bool alpha_masks,
             bool invert_masks,
             bool undistort,
             bool appearance,
             float lambda_opacity_reg,
             size_t image_cache_mb,
             bool mip_splatting,
             float mip_3d_filter_size,
             float filter_2d_var,
             const std::string& depths_dir,
             const std::string& depth_mode,
             std::optional<float> lambda_depth,
             float depth_scale,
             bool async_pipeline) {
              const float resolved_ld = lambda_depth.has_value()
                  ? std::max(0.0f, *lambda_depth)
                  : ((!depths_dir.empty() && depths_dir != "none") ? 0.1f : 0.0f);
              igs_metal::SceneLoadOptions opts{};
              opts.images_dir = images;
              opts.masks_dir = masks_dir;
              opts.depths_dir = (resolved_ld <= 0.0f && depths_dir.empty()) ? "none" : depths_dir;
              opts.depth_scale = depth_scale;
              opts.resolution = resolution;
              opts.eval_split = eval_split;
              opts.undistort = undistort;
              opts.alpha_masks = alpha_masks;
              opts.invert_masks = invert_masks;
              opts.image_cache_mb = image_cache_mb;
              auto scene = igs_metal::load_scene(ctx, source_path, opts);
              igs_metal::TrainConfig cfg{};
              cfg.iterations = iterations;
              cfg.white_background = white_background;
              cfg.use_appearance = appearance;
              cfg.lambda_opacity_reg = lambda_opacity_reg;
              cfg.use_mip_splatting = mip_splatting;
              cfg.mip_3d_filter_size = mip_3d_filter_size;
              cfg.filter_2d_var = filter_2d_var;
              cfg.lambda_depth = resolved_ld;
              if (depth_mode == "inv") cfg.depth_mode = 0u;
              else if (depth_mode == "metric") cfg.depth_mode = 1u;
              else if (depth_mode == "pearson") cfg.depth_mode = 2u;
              else if (depth_mode == "pearson_disp") cfg.depth_mode = 3u;
              else throw std::invalid_argument("depth_mode must be inv|metric|pearson|pearson_disp");
              cfg.async_pipeline = async_pipeline;
              return std::make_unique<igs_metal::LiveTrainSession>(
                  ctx, rast.rast, std::move(scene), cfg, progressive, fp16_sh_moments, eval_split,
                  false, image_cache_mb);
          },
          py::arg("ctx"), py::arg("rasterizer"), py::arg("source_path"),
          py::arg("images") = "images", py::arg("resolution") = -1,
          py::arg("iterations") = 1000u, py::arg("eval_split") = false,
          py::arg("progressive") = true, py::arg("fp16_sh_moments") = true,
          py::arg("white_background") = false,
          py::arg("masks_dir") = "", py::arg("alpha_masks") = false,
          py::arg("invert_masks") = false, py::arg("undistort") = true,
          py::arg("appearance") = false, py::arg("lambda_opacity_reg") = 0.0f,
          py::arg("image_cache_mb") = size_t(0),
          py::arg("mip_splatting") = false,
          py::arg("mip_3d_filter_size") = 0.2f,
          py::arg("filter_2d_var") = 0.1f,
          py::arg("depths_dir") = "",
          py::arg("depth_mode") = "inv",
          py::arg("lambda_depth") = py::none(),
          py::arg("depth_scale") = 0.0f,
          py::arg("async_pipeline") = true,
          py::keep_alive<0, 1>(), py::keep_alive<0, 2>());
}
