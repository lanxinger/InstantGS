#include "metal/training/metal_knn.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace igs_metal {
namespace {

struct KnnBoundsUniforms {
    float min_x, min_y, min_z;
    uint32_t count;
    float max_x, max_y, max_z;
    uint32_t num_leaves;
    uint32_t num_parents;
    uint32_t pad0, pad1, pad2;
};

struct KnnBox {
    float mn[4];
    float mx[4];
};

inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

}  // namespace

void compute_knn3_mean_dist2(
    MetalContext& ctx,
    MetalRasterizer& rast,
    const float* xyz,
    uint32_t count,
    std::vector<float>& out_dist2) {
    out_dist2.assign(count, 1.0e-3f);
    if (count <= 1u) return;

    float min_p[3] = {std::numeric_limits<float>::max(),
                      std::numeric_limits<float>::max(),
                      std::numeric_limits<float>::max()};
    float max_p[3] = {-std::numeric_limits<float>::max(),
                      -std::numeric_limits<float>::max(),
                      -std::numeric_limits<float>::max()};
    for (uint32_t i = 0; i < count; ++i) {
        for (int k = 0; k < 3; ++k) {
            min_p[k] = std::min(min_p[k], xyz[3u * i + k]);
            max_p[k] = std::max(max_p[k], xyz[3u * i + k]);
        }
    }

    const uint32_t num_leaves = div_up(count, 32u);
    const uint32_t num_parents = div_up(num_leaves, 32u);
    KnnBoundsUniforms u{};
    u.min_x = min_p[0]; u.min_y = min_p[1]; u.min_z = min_p[2];
    u.max_x = max_p[0]; u.max_y = max_p[1]; u.max_z = max_p[2];
    u.count = count;
    u.num_leaves = num_leaves;
    u.num_parents = num_parents;

    void* dev = ctx.mtl_device();
    MetalBuffer pts_buf = ctx.make_buffer(static_cast<size_t>(count) * 3u * sizeof(float));
    std::memcpy(pts_buf.data(), xyz, static_cast<size_t>(count) * 3u * sizeof(float));

    MetalBuffer codes_buf = ctx.make_buffer(static_cast<size_t>(count) * sizeof(uint64_t));
    MetalBuffer indices_buf = ctx.make_buffer(static_cast<size_t>(count) * sizeof(uint32_t));
    MetalBuffer sorted_pts = ctx.make_buffer(static_cast<size_t>(count) * 4u * sizeof(float));
    MetalBuffer leaf_boxes = ctx.make_buffer(static_cast<size_t>(num_leaves) * sizeof(KnnBox));
    MetalBuffer parent_boxes = ctx.make_buffer(static_cast<size_t>(num_parents) * sizeof(KnnBox));
    MetalBuffer dist_buf = ctx.make_buffer(static_cast<size_t>(count) * sizeof(float));

    void* cb1 = ctx.begin_command_buffer();
    ctx.dispatch_compute(cb1, "knn_hilbert_codes",
                         {{pts_buf.mtl_buffer(), 0},
                          {codes_buf.mtl_buffer(), 0},
                          {indices_buf.mtl_buffer(), 0}},
                         {{&u, sizeof(u)}},
                         count, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb1);

    MetalBuffer* sorted_keys = nullptr;
    MetalBuffer* sorted_vals = nullptr;
    rast.radix_sort_pairs(codes_buf, indices_buf, count, 32u, &sorted_keys, &sorted_vals);

    void* cb2 = ctx.begin_command_buffer();
    ctx.dispatch_compute(cb2, "knn_build_leaf_boxes",
                         {{pts_buf.mtl_buffer(), 0},
                          {sorted_vals->mtl_buffer(), 0},
                          {sorted_pts.mtl_buffer(), 0},
                          {leaf_boxes.mtl_buffer(), 0}},
                         {{&u, sizeof(u)}},
                         num_leaves * 32u, 1, 1, 32, 1, 1);
    ctx.dispatch_compute(cb2, "knn_build_parent_boxes",
                         {{leaf_boxes.mtl_buffer(), 0},
                          {parent_boxes.mtl_buffer(), 0}},
                         {{&u, sizeof(u)}},
                         num_parents * 32u, 1, 1, 32, 1, 1);
    ctx.dispatch_compute(cb2, "knn_search_3nn",
                         {{sorted_pts.mtl_buffer(), 0},
                          {leaf_boxes.mtl_buffer(), 0},
                          {parent_boxes.mtl_buffer(), 0},
                          {dist_buf.mtl_buffer(), 0}},
                         {{&u, sizeof(u)}},
                         count, 1, 1, 64, 1, 1);
    MetalContext::commit_and_wait(cb2);

    std::memcpy(out_dist2.data(), dist_buf.data(), static_cast<size_t>(count) * sizeof(float));
    (void)dev;
}

}  // namespace igs_metal
