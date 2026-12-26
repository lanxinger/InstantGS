#include "shader_types.h"

inline float3 transform_point_view(constant ViewerOverlayUniforms& u, float3 p)
{
    return float3(
        u.view[0] * p.x + u.view[4] * p.y + u.view[8] * p.z + u.view[12],
        u.view[1] * p.x + u.view[5] * p.y + u.view[9] * p.z + u.view[13],
        u.view[2] * p.x + u.view[6] * p.y + u.view[10] * p.z + u.view[14]);
}

inline float3 transform_vec_view(constant ViewerOverlayUniforms& u, float3 v)
{
    return float3(
        u.view[0] * v.x + u.view[4] * v.y + u.view[8] * v.z,
        u.view[1] * v.x + u.view[5] * v.y + u.view[9] * v.z,
        u.view[2] * v.x + u.view[6] * v.y + u.view[10] * v.z);
}

struct ColorVarying {
    float4 position [[position]];
    float3 color;
};

vertex ColorVarying camera_vert(
    device const OverlayVertex* vertices   [[buffer(0)]],
    constant ViewerOverlayUniforms& u      [[buffer(1)]],
    uint vid                               [[vertex_id]])
{
    const OverlayVertex v = vertices[vid];
    const float3 origin = float3(v.x, v.y, v.z);
    const float3 offset = float3(v.r, v.g, v.b);
    const float3 p = transform_point_view(u, origin + u.camera_scale * offset);

    ColorVarying out;
    // Flip Y from InstantGS (+Y down) to Metal NDC (+Y up). Depth stays in [0, 1].
    out.position = float4(u.proj_x * p.x + u.cx_shift * p.z, -(u.proj_y * p.y + u.cy_shift * p.z), u.proj_z * p.z + u.proj_w, p.z);
    out.color = float3(1.0f, 0.58f, 0.08f);
    return out;
}

vertex ColorVarying camera_selected_vert(
    device const OverlayVertex* vertices   [[buffer(0)]],
    constant ViewerOverlayUniforms& u      [[buffer(1)]],
    uint vid                               [[vertex_id]])
{
    const OverlayVertex v = vertices[vid];
    const float3 origin = float3(v.x, v.y, v.z);
    const float3 offset = float3(v.r, v.g, v.b);
    const float3 p = transform_point_view(u, origin + u.camera_scale * offset);

    ColorVarying out;
    out.position = float4(u.proj_x * p.x + u.cx_shift * p.z, -(u.proj_y * p.y + u.cy_shift * p.z), u.proj_z * p.z + u.proj_w, p.z);
    out.color = float3(0.20f, 0.78f, 1.0f);
    return out;
}

vertex ColorVarying point_vert(
    device const OverlayVertex* points     [[buffer(0)]],
    constant ViewerOverlayUniforms& u      [[buffer(1)]],
    uint vid                               [[vertex_id]],
    uint iid                               [[instance_id]])
{
    const OverlayVertex pt = points[iid];
    const float3 p = transform_point_view(u, float3(pt.x, pt.y, pt.z));
    const float2 corner = float2(float(vid & 1u), float(vid >> 1)) - 0.5f;
    const float2 xy = float2(u.proj_x * p.x + u.cx_shift * p.z, u.proj_y * p.y + u.cy_shift * p.z)
                    + corner * u.point_size * float2(u.pixel_x, u.pixel_y) * p.z;

    ColorVarying out;
    out.position = float4(xy.x, -xy.y, u.proj_z * p.z + u.proj_w, p.z);
    out.color = float3(pt.r, pt.g, pt.b);
    return out;
}

fragment float4 color_frag(ColorVarying in [[stage_in]])
{
    return float4(in.color, 1.0f);
}

struct EllipsoidVarying {
    float4 position [[position]];
    float3 center [[flat]];
    float3 inv_col0 [[flat]];
    float3 inv_col1 [[flat]];
    float3 inv_col2 [[flat]];
    float3 color [[flat]];
};

struct EllipsoidFragOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

vertex EllipsoidVarying ellipsoid_vert(
    device const EllipsoidInstance* instances [[buffer(0)]],
    constant ViewerOverlayUniforms& u         [[buffer(1)]],
    uint vid                                  [[vertex_id]],
    uint iid                                  [[instance_id]])
{
    const EllipsoidInstance inst = instances[iid];
    const float3 pos = float3(inst.x, inst.y, inst.z);
    const float3 center = transform_point_view(u, pos);

    const float w = inst.qw, x = inst.qx, y = inst.qy, z = inst.qz;
    const float3 local_a0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
    const float3 local_a1 = float3(2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
    const float3 local_a2 = float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y));

    const float3 a0 = transform_vec_view(u, local_a0);
    const float3 a1 = transform_vec_view(u, local_a1);
    const float3 a2 = transform_vec_view(u, local_a2);

    const float3 r = max(float3(inst.rx, inst.ry, inst.rz) * u.ellipsoid_scale, float3(1e-10f));
    // inverseAxes = transpose(mat3(a0/r.x, a1/r.y, a2/r.z))
    const float3 s0 = a0 / r.x;
    const float3 s1 = a1 / r.y;
    const float3 s2 = a2 / r.z;

    EllipsoidVarying out;
    out.center = center;
    out.inv_col0 = float3(s0.x, s1.x, s2.x);
    out.inv_col1 = float3(s0.y, s1.y, s2.y);
    out.inv_col2 = float3(s0.z, s1.z, s2.z);
    out.color = float3(inst.r, inst.g, inst.b);

    // Camera-space AABB extent along X, Y, Z.
    const float3 ext = float3(
        length(float3(a0.x * r.x, a1.x * r.y, a2.x * r.z)),
        length(float3(a0.y * r.x, a1.y * r.y, a2.y * r.z)),
        length(float3(a0.z * r.x, a1.z * r.y, a2.z * r.z)));

    const float near_z = -u.proj_w / u.proj_z;
    const float front = max(center.z - ext.z, near_z);
    const float back = center.z + ext.z;
    if (back < front || (u.proj_z - 1.0f) * front > -u.proj_w) {
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
        return out;
    }
    const float2 proj = float2(u.proj_x, u.proj_y);
    const float2 lo = (center.xy - ext.xy) * proj;
    const float2 hi = (center.xy + ext.xy) * proj;
    const float2 corner = float2(float(vid & 1u), float(vid >> 1));
    const float2 xy = clamp(mix(min(lo / front, lo / back), max(hi / front, hi / back), corner), -1.0f, 1.0f);
    out.position = float4(xy.x, -xy.y, 0.0f, 1.0f);
    return out;
}

fragment EllipsoidFragOut ellipsoid_frag(
    EllipsoidVarying in                [[stage_in]],
    constant ViewerOverlayUniforms& u  [[buffer(1)]])
{
    const float3x3 inv_axes = float3x3(in.inv_col0, in.inv_col1, in.inv_col2);
    const float2 proj = float2(u.proj_x, u.proj_y);
    const float2 pixel = float2(u.pixel_x, u.pixel_y);
    // fragCoord in Metal has origin at top-left, matching +Y down ray space.
    const float3 ray = float3((in.position.xy * pixel - 1.0f) / proj, 1.0f);
    const float3 d = inv_axes * ray;
    const float inv_len2 = 1.0f / dot(d, d);
    const float t = dot(d, inv_axes * in.center) * inv_len2;
    const float3 closest = inv_axes * fma(ray, float3(t), -in.center);
    const float h = 1.0f - dot(closest, closest);
    if (h < 0.0f) discard_fragment();

    const float dt = sqrt(h * inv_len2);
    const float near_z = -u.proj_w / u.proj_z;
    float z = t - dt;
    if (z < near_z) z = t + dt;
    const float depth = u.proj_z + u.proj_w / z;
    if (!(z >= near_z && depth >= 0.0f && depth <= 1.0f)) discard_fragment();

    const float3 normal = normalize(transpose(inv_axes) * (closest + d * (z - t)));
    const float light = 0.35f + 0.65f * fabs(dot(normal, normalize(ray)));

    EllipsoidFragOut out;
    out.color = float4(in.color * light, 1.0f);
    out.depth = depth;
    return out;
}

// Full-screen textured quad blit used to composite the splat MTLTexture onto the drawable.
struct BlitVarying {
    float4 position [[position]];
    float2 uv;
};

vertex BlitVarying blit_vert(uint vid [[vertex_id]])
{
    const float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? -3.0f : 1.0f);
    BlitVarying out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.uv = float2((pos.x + 1.0f) * 0.5f, (1.0f - pos.y) * 0.5f);
    return out;
}

fragment float4 blit_frag(BlitVarying in [[stage_in]], texture2d<float> tex [[texture(0)]])
{
    constexpr sampler s(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    return tex.sample(s, in.uv);
}

fragment float4 blit_split_frag(
    BlitVarying in                 [[stage_in]],
    texture2d<float> rendered      [[texture(0)]],
    texture2d<float> gt            [[texture(1)]],
    constant SplitBlitUniforms& u  [[buffer(0)]])
{
    constexpr sampler s_ren(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    constexpr sampler s_gt(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    if (u.enabled != 0u) {
        if (fabs(in.uv.x - u.split_x) < u.divider_width_uv) {
            return float4(1.0f, 1.0f, 1.0f, 0.95f);
        }
        if (in.uv.x >= u.split_x) {
            return gt.sample(s_gt, in.uv);
        }
    }
    const float4 col = rendered.sample(s_ren, in.uv);
    const float3 graded = pow(max(col.rgb * u.exposure_mult, 0.0f), float3(u.gamma_inv));
    return float4(clamp(graded, 0.0f, 1.0f), col.a);
}
