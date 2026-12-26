#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/rasterizer/metal_rasterizer.h"

namespace igs_metal {

// Computes Rodrigues exponential map exp([w]_x) for axis-angle vector w = (wx, wy, wz).
inline std::array<double, 9> so3_exp(double wx, double wy, double wz) {
    const double theta2 = wx * wx + wy * wy + wz * wz;
    const double theta = std::sqrt(theta2);
    double A = 1.0;
    double B = 0.5;
    if (theta > 1.0e-7) {
        A = std::sin(theta) / theta;
        B = (1.0 - std::cos(theta)) / theta2;
    } else {
        A = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0;
        B = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0;
    }
    // I + A*[w]_x + B*[w]_x^2
    const double xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const double xy = wx * wy, xz = wx * wz, yz = wy * wz;
    return {
        1.0 - B * (yy + zz), B * xy - A * wz,     B * xz + A * wy,
        B * xy + A * wz,     1.0 - B * (xx + zz), B * yz - A * wx,
        B * xz - A * wy,     B * yz + A * wx,     1.0 - B * (xx + yy),
    };
}

// Re-orthonormalizes a 3x3 rotation matrix (row-major) via modified Gram-Schmidt.
inline std::array<double, 9> orthonormalize_mat3(const std::array<double, 9>& M) {
    auto dot3 = [](const double a[3], const double b[3]) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    auto norm3 = [](double a[3]) {
        const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if (n > 1.0e-15) { a[0] /= n; a[1] /= n; a[2] /= n; }
    };
    double r0[3] = {M[0], M[1], M[2]};
    double r1[3] = {M[3], M[4], M[5]};
    norm3(r0);
    const double d01 = dot3(r0, r1);
    for (int i = 0; i < 3; ++i) r1[i] -= d01 * r0[i];
    norm3(r1);
    // r2 = r0 x r1 guarantees det = +1
    double r2[3] = {
        r0[1] * r1[2] - r0[2] * r1[1],
        r0[2] * r1[0] - r0[0] * r1[2],
        r0[0] * r1[1] - r0[1] * r1[0],
    };
    norm3(r2);
    return {r0[0], r0[1], r0[2], r1[0], r1[1], r1[2], r2[0], r2[1], r2[2]};
}

// Computes exact SO(3) log map (axis-angle vector w) of R (row-major).
inline std::array<double, 3> so3_log(const std::array<double, 9>& R) {
    const double tr = std::clamp((R[0] + R[4] + R[8] - 1.0) * 0.5, -1.0, 1.0);
    const double theta = std::acos(tr);
    const double s0 = R[7] - R[5];
    const double s1 = R[2] - R[6];
    const double s2 = R[3] - R[1];
    if (theta < 1.0e-6) {
        return {0.5 * s0, 0.5 * s1, 0.5 * s2};
    }
    const double k = 0.5 * theta / std::max(std::sin(theta), 1.0e-12);
    return {k * s0, k * s1, k * s2};
}

// Applies a left-multiplicative camera-frame SE(3) tangent update delta = (wx, wy, wz, vx, vy, vz):
//   R_w2c' = exp([w]_x) * R_w2c
//   t_w2c' = exp([w]_x) * t_w2c + v
// Updates CameraParams (viewmatrix = W2C^T row-major, campos = -R_w2c'^T * t_w2c') and optional C2W pose.
inline void apply_se3_tangent_to_camera(
    const CameraParams& in_cam,
    const std::array<double, 6>& delta,
    CameraParams& out_cam,
    std::array<double, 3>* out_c2w_pos = nullptr,
    std::array<double, 9>* out_c2w_rot = nullptr) {
    // Extract R_w2c (row-major) and t_w2c from viewmatrix (W2C^T row-major).
    const std::array<double, 9> R = {
        double(in_cam.viewmatrix[0]), double(in_cam.viewmatrix[4]), double(in_cam.viewmatrix[8]),
        double(in_cam.viewmatrix[1]), double(in_cam.viewmatrix[5]), double(in_cam.viewmatrix[9]),
        double(in_cam.viewmatrix[2]), double(in_cam.viewmatrix[6]), double(in_cam.viewmatrix[10]),
    };
    const std::array<double, 3> t = {
        double(in_cam.viewmatrix[12]),
        double(in_cam.viewmatrix[13]),
        double(in_cam.viewmatrix[14]),
    };

    const auto dR = so3_exp(delta[0], delta[1], delta[2]);
    std::array<double, 9> Rn{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Rn[r * 3 + c] = dR[r * 3 + 0] * R[0 * 3 + c]
                          + dR[r * 3 + 1] * R[1 * 3 + c]
                          + dR[r * 3 + 2] * R[2 * 3 + c];
        }
    }
    Rn = orthonormalize_mat3(Rn);

    const std::array<double, 3> tn = {
        dR[0] * t[0] + dR[1] * t[1] + dR[2] * t[2] + delta[3],
        dR[3] * t[0] + dR[4] * t[1] + dR[5] * t[2] + delta[4],
        dR[6] * t[0] + dR[7] * t[1] + dR[8] * t[2] + delta[5],
    };

    // Camera center in world space: c_w = -R_w2c^T * t_w2c.
    const std::array<double, 3> cw = {
        -(Rn[0] * tn[0] + Rn[3] * tn[1] + Rn[6] * tn[2]),
        -(Rn[1] * tn[0] + Rn[4] * tn[1] + Rn[7] * tn[2]),
        -(Rn[2] * tn[0] + Rn[5] * tn[1] + Rn[8] * tn[2]),
    };

    out_cam = in_cam;
    out_cam.viewmatrix[0] = static_cast<float>(Rn[0]);
    out_cam.viewmatrix[1] = static_cast<float>(Rn[3]);
    out_cam.viewmatrix[2] = static_cast<float>(Rn[6]);
    out_cam.viewmatrix[3] = 0.0f;
    out_cam.viewmatrix[4] = static_cast<float>(Rn[1]);
    out_cam.viewmatrix[5] = static_cast<float>(Rn[4]);
    out_cam.viewmatrix[6] = static_cast<float>(Rn[7]);
    out_cam.viewmatrix[7] = 0.0f;
    out_cam.viewmatrix[8] = static_cast<float>(Rn[2]);
    out_cam.viewmatrix[9] = static_cast<float>(Rn[5]);
    out_cam.viewmatrix[10] = static_cast<float>(Rn[8]);
    out_cam.viewmatrix[11] = 0.0f;
    out_cam.viewmatrix[12] = static_cast<float>(tn[0]);
    out_cam.viewmatrix[13] = static_cast<float>(tn[1]);
    out_cam.viewmatrix[14] = static_cast<float>(tn[2]);
    out_cam.viewmatrix[15] = 1.0f;
    out_cam.campos[0] = static_cast<float>(cw[0]);
    out_cam.campos[1] = static_cast<float>(cw[1]);
    out_cam.campos[2] = static_cast<float>(cw[2]);

    if (out_c2w_pos) *out_c2w_pos = cw;
    if (out_c2w_rot) {
        // C2W rotation is R_w2c^T (row-major).
        *out_c2w_rot = {
            Rn[0], Rn[3], Rn[6],
            Rn[1], Rn[4], Rn[7],
            Rn[2], Rn[5], Rn[8],
        };
    }
}

// Per-view SE(3) Adam optimizer in left-multiplicative camera tangent space.
class CameraPoseOptimizer {
public:
    struct ViewState {
        std::array<double, 6> m{};
        std::array<double, 6> v{};
        std::array<double, 2> m_pp{};
        std::array<double, 2> v_pp{};
        std::array<double, 9> init_R_w2c{1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::array<double, 3> init_t_w2c{};
        double init_cx_frac = 0.0;
        double init_cy_frac = 0.0;
        uint32_t step = 0;
    };

    void init(const std::vector<ColmapView>& views) {
        states_.clear();
        states_.resize(views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& V = views[i].camera.viewmatrix;
            states_[i].init_R_w2c = {
                double(V[0]), double(V[4]), double(V[8]),
                double(V[1]), double(V[5]), double(V[9]),
                double(V[2]), double(V[6]), double(V[10]),
            };
            states_[i].init_t_w2c = {double(V[12]), double(V[13]), double(V[14])};
            states_[i].init_cx_frac = static_cast<double>(views[i].camera.cx_offset_frac);
            states_[i].init_cy_frac = static_cast<double>(views[i].camera.cy_offset_frac);
        }
    }

    bool initialized() const { return !states_.empty(); }

    void step_view(
        uint32_t view_idx,
        const std::array<float, 6>& grad_in,
        float lr_rot,
        float lr_trans,
        float reg,
        ColmapView& view,
        CameraParams& cam_copy,
        const std::array<float, 2>* pp_grad_in = nullptr,
        float lr_pp_px = 0.0f,
        float gravity_reg = 0.0f,
        const std::array<double, 3>* world_gravity = nullptr) {
        if (view_idx >= states_.size()) return;
        const bool do_pose = (lr_rot > 0.0f || lr_trans > 0.0f);
        const bool do_pp = (pp_grad_in != nullptr && lr_pp_px > 0.0f && view.width > 0u && view.height > 0u);
        if (!do_pose && !do_pp) return;
        if (do_pose) {
            for (int k = 0; k < 6; ++k) {
                if (!std::isfinite(grad_in[k])) return;
            }
        }
        const bool pp_finite = do_pp && std::isfinite((*pp_grad_in)[0]) && std::isfinite((*pp_grad_in)[1]);
        if (!do_pose && !pp_finite) return;
        ViewState& st = states_[view_idx];
        ++st.step;

        constexpr double beta1 = 0.9;
        constexpr double beta2 = 0.999;
        constexpr double eps = 1.0e-8;
        const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(st.step));
        const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(st.step));

        if (do_pose) {
            std::array<double, 6> g{};
            for (int k = 0; k < 6; ++k) g[k] = static_cast<double>(grad_in[k]);

            // Optional mild L2 prior toward initial pose to prevent unbounded gauge drift.
            if (reg > 0.0f) {
                const auto& V = view.camera.viewmatrix;
                const std::array<double, 9> R = {
                    double(V[0]), double(V[4]), double(V[8]),
                    double(V[1]), double(V[5]), double(V[9]),
                    double(V[2]), double(V[6]), double(V[10]),
                };
                // R_rel = R * init_R^T
                std::array<double, 9> R_rel{};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        R_rel[r * 3 + c] = R[r * 3 + 0] * st.init_R_w2c[c * 3 + 0]
                                         + R[r * 3 + 1] * st.init_R_w2c[c * 3 + 1]
                                         + R[r * 3 + 2] * st.init_R_w2c[c * 3 + 2];
                    }
                }
                const auto w_err = so3_log(R_rel);
                const double dt0 = double(V[12]) - st.init_t_w2c[0];
                const double dt1 = double(V[13]) - st.init_t_w2c[1];
                const double dt2 = double(V[14]) - st.init_t_w2c[2];
                const double r_d = static_cast<double>(reg);
                g[0] += r_d * w_err[0];
                g[1] += r_d * w_err[1];
                g[2] += r_d * w_err[2];
                g[3] += r_d * dt0;
                g[4] += r_d * dt1;
                g[5] += r_d * dt2;
            }

            // Wave 19: Analytical SO(3) gravity prior for L_g = 0.5 * lambda_g * ||R_w2c * g_w - g_c||^2.
            // Under left-multiplicative R' = exp([w]_x) * R, dL_g/dw = lambda_g * (g_c x g_hat).
            if (gravity_reg > 0.0f && view.has_gravity && world_gravity != nullptr) {
                const auto& V = view.camera.viewmatrix;
                const double gw0 = (*world_gravity)[0];
                const double gw1 = (*world_gravity)[1];
                const double gw2 = (*world_gravity)[2];
                const double gh0 = double(V[0]) * gw0 + double(V[4]) * gw1 + double(V[8])  * gw2;
                const double gh1 = double(V[1]) * gw0 + double(V[5]) * gw1 + double(V[9])  * gw2;
                const double gh2 = double(V[2]) * gw0 + double(V[6]) * gw1 + double(V[10]) * gw2;
                const double gc0 = view.gravity_cam[0];
                const double gc1 = view.gravity_cam[1];
                const double gc2 = view.gravity_cam[2];
                const double lg = static_cast<double>(gravity_reg);
                g[0] += lg * (gc1 * gh2 - gc2 * gh1);
                g[1] += lg * (gc2 * gh0 - gc0 * gh2);
                g[2] += lg * (gc0 * gh1 - gc1 * gh0);
            }

            std::array<double, 6> delta{};
            for (int k = 0; k < 6; ++k) {
                st.m[k] = beta1 * st.m[k] + (1.0 - beta1) * g[k];
                st.v[k] = beta2 * st.v[k] + (1.0 - beta2) * (g[k] * g[k]);
                const double m_hat = st.m[k] / bc1;
                const double v_hat = st.v[k] / bc2;
                const double lr = (k < 3) ? static_cast<double>(lr_rot) : static_cast<double>(lr_trans);
                const double step_val = -lr * m_hat / (std::sqrt(v_hat) + eps);
                // Clamp single-step tangent magnitude for stability on noisy outliers.
                const double max_step = (k < 3) ? 0.02 : 0.05;
                delta[k] = std::clamp(step_val, -max_step, max_step);
            }

            CameraParams updated{};
            std::array<double, 3> new_pos{};
            std::array<double, 9> new_rot{};
            apply_se3_tangent_to_camera(view.camera, delta, updated, &new_pos, &new_rot);
            view.camera = updated;
            view.position = new_pos;
            view.rotation = new_rot;
        }

        // Optional per-camera principal point (cx, cy) refinement (clamped to +/-1% of max(W,H)
        // matching Gossamer's empirical optimum).
        if (pp_finite) {
            const double dims[2] = {double(view.width), double(view.height)};
            const double max_dim = std::max(dims[0], dims[1]);
            const double max_shift_px = 0.01 * max_dim;
            const double cur_f[2] = {double(view.camera.cx_offset_frac), double(view.camera.cy_offset_frac)};
            const double init_f[2] = {st.init_cx_frac, st.init_cy_frac};
            double next_f[2] = {cur_f[0], cur_f[1]};
            for (int k = 0; k < 2; ++k) {
                const double g_pp = double((*pp_grad_in)[k]) + double(reg) * ((cur_f[k] - init_f[k]) * dims[k]);
                st.m_pp[k] = beta1 * st.m_pp[k] + (1.0 - beta1) * g_pp;
                st.v_pp[k] = beta2 * st.v_pp[k] + (1.0 - beta2) * (g_pp * g_pp);
                const double m_hat = st.m_pp[k] / bc1;
                const double v_hat = st.v_pp[k] / bc2;
                const double step_px = std::clamp(-double(lr_pp_px) * m_hat / (std::sqrt(v_hat) + eps), -0.5, 0.5);
                const double delta_px = std::clamp((cur_f[k] - init_f[k]) * dims[k] + step_px, -max_shift_px, max_shift_px);
                next_f[k] = init_f[k] + delta_px / dims[k];
            }
            view.camera.cx_offset_frac = static_cast<float>(next_f[0]);
            view.camera.cy_offset_frac = static_cast<float>(next_f[1]);
        }
        cam_copy = view.camera;
    }

private:
    std::vector<ViewState> states_;
};

}  // namespace igs_metal
