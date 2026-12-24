#include "shader_types.h"

kernel void adam_step_fp32(
    device float* param         [[buffer(0)]],
    device const float* grad    [[buffer(1)]],
    device float* m             [[buffer(2)]],
    device float* v             [[buffer(3)]],
    constant AdamUniforms& u    [[buffer(4)]],
    uint i                      [[thread_position_in_grid]])
{
    if (i >= u.count) return;
    const float g = grad[i];
    const float p = param[i];

    const float m_new = u.beta1 * m[i] + (1.0f - u.beta1) * g;
    const float v_new = u.beta2 * v[i] + (1.0f - u.beta2) * (g * g);
    m[i] = m_new;
    v[i] = v_new;

    const float m_hat = m_new * u.inv_bc1;
    const float denom = sqrt(v_new) * u.inv_bc2_sqrt + u.eps;
    float p_new = p - u.lr * (m_hat / denom);

    if (u.scale_reg != 0.0f) {
        const float pen = clamp((u.scale_reg * exp(p)) / denom, -10.0f, 10.0f);
        p_new -= u.lr * pen;
    }
    param[i] = p_new;
}
