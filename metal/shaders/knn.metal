#include "shader_types.h"

constant constexpr uint32_t kKnnHilbertBits = 10u;
constant constexpr uint32_t kKnnBoxSize = 32u;
constant constexpr uint32_t kKnnFanOut = 32u;

inline uint32_t knn_spread_axis(uint32_t v) {
    v = (v * 0x00010001u) & 0x030000ffu;
    v = (v * 0x00000101u) & 0x0300f00fu;
    v = (v * 0x00000011u) & 0x030c30c3u;
    return (v * 0x00000005u) & 0x09249249u;
}

inline uint32_t knn_coord_to_hilbert(float3 coord, float3 mn, float3 mx) {
    const float cells = float((1u << kKnnHilbertBits) - 1u);
    const float3 span = max(mx - mn, float3(1.0e-12f));
    uint32_t X[3] = {
        uint32_t(clamp((coord.x - mn.x) / span.x * cells, 0.0f, cells)),
        uint32_t(clamp((coord.y - mn.y) / span.y * cells, 0.0f, cells)),
        uint32_t(clamp((coord.z - mn.z) / span.z * cells, 0.0f, cells))
    };
    for (uint32_t Q = 1u << (kKnnHilbertBits - 1u); Q > 1u; Q >>= 1u) {
        for (int i = 0; i < 3; ++i) {
            if (X[i] & Q) {
                X[0] ^= (Q - 1u);
            } else {
                const uint32_t t = (X[0] ^ X[i]) & (Q - 1u);
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    X[1] ^= X[0];
    X[2] ^= X[1];
    uint32_t t = X[2] >> 1u;
    t ^= t >> 1u;
    t ^= t >> 2u;
    t ^= t >> 4u;
    t ^= t >> 8u;
    return (knn_spread_axis(X[0] ^ t) << 2u)
         | (knn_spread_axis(X[1] ^ t) << 1u)
         | knn_spread_axis(X[2] ^ t);
}

struct KnnBox {
    float4 mn;
    float4 mx;
};

struct KnnBoundsUniforms {
    float min_x, min_y, min_z;
    uint32_t count;
    float max_x, max_y, max_z;
    uint32_t num_leaves;
    uint32_t num_parents;
    uint32_t pad0, pad1, pad2;
};

kernel void knn_hilbert_codes(
    device const float* points     [[buffer(0)]],
    device uint64_t* codes         [[buffer(1)]],
    device uint32_t* indices       [[buffer(2)]],
    constant KnnBoundsUniforms& u  [[buffer(3)]],
    uint idx                       [[thread_position_in_grid]])
{
    if (idx >= u.count) return;
    const float3 p = float3(points[idx * 3u], points[idx * 3u + 1u], points[idx * 3u + 2u]);
    const float3 mn = float3(u.min_x, u.min_y, u.min_z);
    const float3 mx = float3(u.max_x, u.max_y, u.max_z);
    codes[idx] = uint64_t(knn_coord_to_hilbert(p, mn, mx));
    indices[idx] = idx;
}

kernel void knn_build_leaf_boxes(
    device const float* points      [[buffer(0)]],
    device const uint32_t* indices  [[buffer(1)]],
    device float4* sorted_pts       [[buffer(2)]],
    device KnnBox* leaf_boxes       [[buffer(3)]],
    constant KnnBoundsUniforms& u   [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    float3 lo = float3(INFINITY);
    float3 hi = float3(-INFINITY);
    if (gid < u.count) {
        const uint32_t orig = indices[gid];
        const float3 p = float3(points[orig * 3u], points[orig * 3u + 1u], points[orig * 3u + 2u]);
        sorted_pts[gid] = float4(p, as_type<float>(orig));
        lo = p;
        hi = p;
    }
    const float3 blo = simd_min(lo);
    const float3 bhi = simd_max(hi);
    if (lane == 0u && tg_id < u.num_leaves) {
        leaf_boxes[tg_id] = KnnBox{float4(blo, 0.0f), float4(bhi, 0.0f)};
    }
}

kernel void knn_build_parent_boxes(
    device const KnnBox* leaf_boxes [[buffer(0)]],
    device KnnBox* parent_boxes     [[buffer(1)]],
    constant KnnBoundsUniforms& u   [[buffer(2)]],
    uint gid                        [[thread_position_in_grid]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    float3 lo = float3(INFINITY);
    float3 hi = float3(-INFINITY);
    if (gid < u.num_leaves) {
        lo = leaf_boxes[gid].mn.xyz;
        hi = leaf_boxes[gid].mx.xyz;
    }
    const float3 blo = simd_min(lo);
    const float3 bhi = simd_max(hi);
    if (lane == 0u && tg_id < u.num_parents) {
        parent_boxes[tg_id] = KnnBox{float4(blo, 0.0f), float4(bhi, 0.0f)};
    }
}

inline float knn_box_dist2(float3 p, KnnBox b) {
    const float3 d = max(max(b.mn.xyz - p, p - b.mx.xyz), float3(0.0f));
    return dot(d, d);
}

inline void knn_insert(float d2, thread float& d0, thread float& d1, thread float& d2_best) {
    if (d2 < d2_best) {
        if (d2 < d1) {
            d2_best = d1;
            if (d2 < d0) {
                d1 = d0;
                d0 = d2;
            } else {
                d1 = d2;
            }
        } else {
            d2_best = d2;
        }
    }
}

kernel void knn_search_3nn(
    device const float4* sorted_pts   [[buffer(0)]],
    device const KnnBox* leaf_boxes   [[buffer(1)]],
    device const KnnBox* parent_boxes [[buffer(2)]],
    device float* mean_dist2          [[buffer(3)]],
    constant KnnBoundsUniforms& u     [[buffer(4)]],
    uint i                            [[thread_position_in_grid]])
{
    if (i >= u.count) return;
    const float4 self = sorted_pts[i];
    const float3 p = self.xyz;
    const uint32_t orig_idx = as_type<uint32_t>(self.w);

    float d0 = INFINITY, d1 = INFINITY, d2 = INFINITY;

    // Warm start from own leaf and neighbors in Hilbert order for immediate tight pruning.
    const uint32_t my_leaf = i / kKnnBoxSize;
    const uint32_t my_parent = my_leaf / kKnnFanOut;
    const uint32_t win_lo = (i > kKnnBoxSize) ? (i - kKnnBoxSize) : 0u;
    const uint32_t win_hi = min(u.count, i + kKnnBoxSize + 1u);
    for (uint32_t j = win_lo; j < win_hi; ++j) {
        if (j == i) continue;
        const float3 diff = sorted_pts[j].xyz - p;
        knn_insert(dot(diff, diff), d0, d1, d2);
    }

    // Clean outward two-pointer scan over all parent boxes (100% exact, zero missed boxes).
    const int num_p = int(u.num_parents);
    const int center_p = int(my_parent);
    int lo_p = center_p;
    int hi_p = center_p + 1;
    while (lo_p >= 0 || hi_p < num_p) {
        if (lo_p >= 0) {
            const int cur_p = lo_p--;
            if (knn_box_dist2(p, parent_boxes[cur_p]) < d2) {
                const uint32_t leaf_begin = uint32_t(cur_p) * kKnnFanOut;
                const uint32_t leaf_end = min(u.num_leaves, leaf_begin + kKnnFanOut);
                for (uint32_t l = leaf_begin; l < leaf_end; ++l) {
                    if (knn_box_dist2(p, leaf_boxes[l]) >= d2) continue;
                    const uint32_t p_begin = l * kKnnBoxSize;
                    const uint32_t p_end = min(u.count, p_begin + kKnnBoxSize);
                    for (uint32_t j = p_begin; j < p_end; ++j) {
                        if (j == i || (j >= win_lo && j < win_hi)) continue;
                        const float3 diff = sorted_pts[j].xyz - p;
                        knn_insert(dot(diff, diff), d0, d1, d2);
                    }
                }
            }
        }
        if (hi_p < num_p) {
            const int cur_p = hi_p++;
            if (knn_box_dist2(p, parent_boxes[cur_p]) < d2) {
                const uint32_t lb2 = uint32_t(cur_p) * kKnnFanOut;
                const uint32_t le2 = min(u.num_leaves, lb2 + kKnnFanOut);
                for (uint32_t l = lb2; l < le2; ++l) {
                    if (knn_box_dist2(p, leaf_boxes[l]) >= d2) continue;
                    const uint32_t p_begin = l * kKnnBoxSize;
                    const uint32_t p_end = min(u.count, p_begin + kKnnBoxSize);
                    for (uint32_t j = p_begin; j < p_end; ++j) {
                        if (j == i || (j >= win_lo && j < win_hi)) continue;
                        const float3 diff = sorted_pts[j].xyz - p;
                        knn_insert(dot(diff, diff), d0, d1, d2);
                    }
                }
            }
        }
    }

    float sum = 0.0f;
    uint32_t n = 0u;
    if (isfinite(d0)) { sum += d0; ++n; }
    if (isfinite(d1)) { sum += d1; ++n; }
    if (isfinite(d2)) { sum += d2; ++n; }
    mean_dist2[orig_idx] = (n > 0u) ? max(sum / float(n), 1.0e-7f) : 1.0e-3f;
}
