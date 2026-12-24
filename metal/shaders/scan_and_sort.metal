#include "shader_types.h"

// Apple Silicon-safe hierarchical exclusive prefix scan (no decoupled lookback).
// Processes IGS_SCAN_BLOCK_ITEMS = 512 uint32 elements per threadgroup (256 threads x 2 items).
kernel void scan_block_exclusive(
    device const uint32_t* input      [[buffer(0)]],
    device uint32_t* output           [[buffer(1)]],
    device uint32_t* block_sums       [[buffer(2)]],
    constant ScanUniforms& u          [[buffer(3)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup uint32_t sg_totals[8];  // 256 / 32 = 8 SIMD groups

    const uint32_t base = tg_id * IGS_SCAN_BLOCK_ITEMS + tid * 2u;
    const uint32_t v0 = (base < u.count) ? input[base] : 0u;
    const uint32_t v1 = (base + 1u < u.count) ? input[base + 1u] : 0u;
    const uint32_t pair_sum = v0 + v1;

    const uint32_t sg_prefix = simd_prefix_exclusive_sum(pair_sum);
    const uint32_t sg_sum = simd_sum(pair_sum);

    if (lane == 0u) {
        sg_totals[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const uint32_t t = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint32_t t_prefix = simd_prefix_exclusive_sum(t);
        const uint32_t t_total = simd_sum(t);
        if (lane < 8u) {
            sg_totals[lane] = t_prefix;
        }
        if (lane == 0u) {
            block_sums[tg_id] = t_total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t thread_base = sg_totals[sg_id] + sg_prefix;
    if (base < u.count) {
        output[base] = thread_base;
    }
    if (base + 1u < u.count) {
        output[base + 1u] = thread_base + v0;
    }
}

kernel void scan_add_block_offsets(
    device uint32_t* data             [[buffer(0)]],
    device const uint32_t* offsets    [[buffer(1)]],
    constant ScanUniforms& u          [[buffer(2)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]])
{
    const uint32_t block_off = offsets[tg_id];
    const uint32_t base = tg_id * IGS_SCAN_BLOCK_ITEMS + tid * 2u;
    if (base < u.count) {
        data[base] += block_off;
    }
    if (base + 1u < u.count) {
        data[base + 1u] += block_off;
    }
}

// Writes total sum = last_scanned_offset + last_input_value into total_out[0].
kernel void scan_write_total(
    device const uint32_t* input      [[buffer(0)]],
    device const uint32_t* scanned    [[buffer(1)]],
    device uint32_t* total_out        [[buffer(2)]],
    constant uint32_t& count          [[buffer(3)]],
    uint gid                          [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    total_out[0] = (count == 0u) ? 0u : (scanned[count - 1u] + input[count - 1u]);
}

// --- Multi-pass 64-bit Key / 32-bit Value Stable Radix Sort (8 bits/pass) ---

kernel void radix_histogram(
    device const uint64_t* keys_in    [[buffer(0)]],
    device uint32_t* histograms       [[buffer(1)]],
    constant RadixUniforms& u         [[buffer(2)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint local_hist[IGS_RADIX_BINS];
    atomic_store_explicit(&local_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t block_start = tg_id * IGS_RADIX_BLOCK_ITEMS;
    const uint32_t lane_lower_mask = (1u << lane) - 1u;
    for (uint32_t i = 0; i < IGS_RADIX_ITEMS_PER_THREAD; ++i) {
        const uint32_t idx = block_start + i * IGS_RADIX_THREADS + tid;
        const bool valid = idx < u.count;
        const uint32_t bin = valid ? uint32_t((keys_in[idx] >> u.bit_shift) & 0xFFull) : 0u;
        // Collapse up to 32 contended threadgroup atomics per SIMD group into 1.
        uint32_t match = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
        for (uint32_t b = 0; b < IGS_RADIX_BITS; ++b) {
            const bool bit = ((bin >> b) & 1u) != 0u;
            const uint32_t bm = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bit)));
            match &= bit ? bm : ~bm;
        }
        const uint32_t lane_rank = popcount(match & lane_lower_mask);
        if (valid && lane_rank == 0u) {
            atomic_fetch_add_explicit(&local_hist[bin], popcount(match), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Column-major layout: [bin * num_blocks + tg_id] so one exclusive scan
    // yields global bin base offsets plus per-block offsets simultaneously.
    histograms[tid * u.num_blocks + tg_id] = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
}

// Atomic-free, 100% stable double-buffered WLMS scatter (2 barriers/chunk, 6 KB TG memory).
kernel void radix_scatter(
    device const uint64_t* keys_in    [[buffer(0)]],
    device const uint32_t* vals_in    [[buffer(1)]],
    device uint64_t* keys_out         [[buffer(2)]],
    device uint32_t* vals_out         [[buffer(3)]],
    device const uint32_t* offsets    [[buffer(4)]],
    constant RadixUniforms& u         [[buffer(5)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    // Double-buffered: 2 * 256 * 4B = 2 KB offsets + 2 * 256 * 8 * 1B = 4 KB uchar counts = 6 KB total.
    threadgroup uint32_t bin_offsets[2][IGS_RADIX_BINS];
    threadgroup uchar sg_counts[2][IGS_RADIX_BINS][8];

    uint32_t my_bin_off = offsets[tid * u.num_blocks + tg_id];
    for (uint32_t s = 0; s < 8u; ++s) {
        sg_counts[0][tid][s] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t block_start = tg_id * IGS_RADIX_BLOCK_ITEMS;
    const uint32_t lane_lower_mask = (1u << lane) - 1u;

    for (uint32_t chunk = 0; chunk < IGS_RADIX_ITEMS_PER_THREAD; ++chunk) {
        const uint32_t p = chunk & 1u;
        const uint32_t np = p ^ 1u;

        const uint32_t idx = block_start + chunk * IGS_RADIX_THREADS + tid;
        const bool valid = idx < u.count;
        const uint64_t key = valid ? keys_in[idx] : 0ull;
        const uint32_t val = valid ? vals_in[idx] : 0u;
        const uint32_t bin = valid ? uint32_t((key >> u.bit_shift) & 0xFFull) : 0u;

        // Exact matching-lane mask among valid lanes in this 32-lane SIMD group.
        uint32_t match = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
        for (uint32_t b = 0; b < IGS_RADIX_BITS; ++b) {
            const bool bit = ((bin >> b) & 1u) != 0u;
            const uint32_t bm = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bit)));
            match &= bit ? bm : ~bm;
        }

        const uint32_t lane_rank = popcount(match & lane_lower_mask);
        const uint32_t lane_count = popcount(match);
        if (valid && lane_rank == 0u) {
            sg_counts[p][bin][sg_id] = uchar(lane_count);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Thread `tid` computes exclusive prefix across 8 SIMD groups (max prefix = 224 <= 255)
        // and clears the alternate parity slot for the next chunk.
        uint32_t sum = 0u;
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t c = uint32_t(sg_counts[p][tid][s]);
            sg_counts[p][tid][s] = uchar(sum);
            sum += c;
        }
        bin_offsets[p][tid] = my_bin_off;
        my_bin_off += sum;
        for (uint32_t s = 0; s < 8u; ++s) {
            sg_counts[np][tid][s] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const uint32_t dst = bin_offsets[p][bin] + uint32_t(sg_counts[p][bin][sg_id]) + lane_rank;
            keys_out[dst] = key;
            vals_out[dst] = val;
        }
    }
}

// --- 4-pass 32-bit Key / 32-bit Value Stable Radix Sort (8 bits/pass) ---

kernel void radix_histogram_u32(
    device const uint32_t* keys_in    [[buffer(0)]],
    device uint32_t* histograms       [[buffer(1)]],
    constant RadixUniforms& u         [[buffer(2)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint local_hist[IGS_RADIX_BINS];
    atomic_store_explicit(&local_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t block_start = tg_id * IGS_RADIX_BLOCK_ITEMS;
    const uint32_t lane_lower_mask = (1u << lane) - 1u;
    for (uint32_t i = 0; i < IGS_RADIX_ITEMS_PER_THREAD; ++i) {
        const uint32_t idx = block_start + i * IGS_RADIX_THREADS + tid;
        const bool valid = idx < u.count;
        const uint32_t bin = valid ? ((keys_in[idx] >> u.bit_shift) & 0xFFu) : 0u;
        uint32_t match = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
        for (uint32_t b = 0; b < IGS_RADIX_BITS; ++b) {
            const bool bit = ((bin >> b) & 1u) != 0u;
            const uint32_t bm = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bit)));
            match &= bit ? bm : ~bm;
        }
        const uint32_t lane_rank = popcount(match & lane_lower_mask);
        if (valid && lane_rank == 0u) {
            atomic_fetch_add_explicit(&local_hist[bin], popcount(match), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    histograms[tid * u.num_blocks + tg_id] = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
}

kernel void radix_scatter_u32(
    device const uint32_t* keys_in    [[buffer(0)]],
    device const uint32_t* vals_in    [[buffer(1)]],
    device uint32_t* keys_out         [[buffer(2)]],
    device uint32_t* vals_out         [[buffer(3)]],
    device const uint32_t* offsets    [[buffer(4)]],
    constant RadixUniforms& u         [[buffer(5)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup uint32_t bin_offsets[2][IGS_RADIX_BINS];
    threadgroup uchar sg_counts[2][IGS_RADIX_BINS][8];

    uint32_t my_bin_off = offsets[tid * u.num_blocks + tg_id];
    for (uint32_t s = 0; s < 8u; ++s) {
        sg_counts[0][tid][s] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t block_start = tg_id * IGS_RADIX_BLOCK_ITEMS;
    const uint32_t lane_lower_mask = (1u << lane) - 1u;

    for (uint32_t chunk = 0; chunk < IGS_RADIX_ITEMS_PER_THREAD; ++chunk) {
        const uint32_t p = chunk & 1u;
        const uint32_t np = p ^ 1u;

        const uint32_t idx = block_start + chunk * IGS_RADIX_THREADS + tid;
        const bool valid = idx < u.count;
        const uint32_t key = valid ? keys_in[idx] : 0u;
        const uint32_t val = valid ? vals_in[idx] : 0u;
        const uint32_t bin = valid ? ((key >> u.bit_shift) & 0xFFu) : 0u;

        uint32_t match = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
        for (uint32_t b = 0; b < IGS_RADIX_BITS; ++b) {
            const bool bit = ((bin >> b) & 1u) != 0u;
            const uint32_t bm = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bit)));
            match &= bit ? bm : ~bm;
        }

        const uint32_t lane_rank = popcount(match & lane_lower_mask);
        const uint32_t lane_count = popcount(match);
        if (valid && lane_rank == 0u) {
            sg_counts[p][bin][sg_id] = uchar(lane_count);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t sum = 0u;
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t c = uint32_t(sg_counts[p][tid][s]);
            sg_counts[p][tid][s] = uchar(sum);
            sum += c;
        }
        bin_offsets[p][tid] = my_bin_off;
        my_bin_off += sum;
        for (uint32_t s = 0; s < 8u; ++s) {
            sg_counts[np][tid][s] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const uint32_t dst = bin_offsets[p][bin] + uint32_t(sg_counts[p][bin][sg_id]) + lane_rank;
            keys_out[dst] = key;
            vals_out[dst] = val;
        }
    }
}
