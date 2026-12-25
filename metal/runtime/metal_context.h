#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace igs_metal {

struct BufferBinding {
    void* mtl_buffer = nullptr;  // id<MTLBuffer>
    size_t offset = 0;
};

// Grow-only unified-memory (MTLResourceStorageModeShared) buffer wrapper.
// Can also wrap an external id<MTLBuffer> (e.g. PyTorch MPS storage) with a byte offset for zero-copy interop.
class MetalBuffer {
public:
    MetalBuffer() = default;
    MetalBuffer(void* mtl_device, size_t bytes);
    ~MetalBuffer();

    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    void reserve(void* mtl_device, size_t bytes);
    void resize(void* mtl_device, size_t bytes);
    void upload(void* mtl_device, const void* src, size_t bytes);

    // Retains and wraps an external id<MTLBuffer> slice without copying.
    void wrap_external(void* mtl_buffer, size_t byte_offset, size_t size_bytes, void* expected_device = nullptr);

    void* data() const;
    template <typename T>
    T* data_as() const { return static_cast<T*>(data()); }

    uint64_t gpu_address() const;
    size_t capacity_bytes() const { return capacity_; }
    size_t size_bytes() const { return size_; }
    size_t byte_offset() const { return offset_; }
    bool is_external() const { return external_; }
    void* mtl_buffer() const { return buffer_; }
    BufferBinding binding(size_t extra_offset = 0) const { return {buffer_, offset_ + extra_offset}; }
    bool valid() const { return buffer_ != nullptr; }

private:
    void release();

    void* buffer_ = nullptr;  // CFBridgingRetain(id<MTLBuffer>)
    size_t capacity_ = 0;
    size_t size_ = 0;
    size_t offset_ = 0;
    bool external_ = false;
};

// Stage mask constants matching MTLStageDispatch / MTLStageBlit (no ObjC headers required).
constexpr uint64_t kStageDispatch = 1ull << 0;  // verified against MTLStageDispatch in metal_context.mm
constexpr uint64_t kStageBlit = 1ull << 1;      // verified against MTLStageBlit in metal_context.mm

// Native Metal 4.1 runtime: MTL4CommandQueue, pooled MTL4CommandBuffer / MTL4CommandAllocator,
// MTL4ArgumentTable, per-slot MTLResidencySet diffing, unified compute+blit encoder with
// concurrent dispatches & explicit barriers, and MTLSharedEvent timeline synchronization.
class MetalContext {
public:
    explicit MetalContext(const std::string& metallib_path = "");
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    void* mtl_device() const { return device_; }
    void* mtl_queue() const { return queue_; }         // Legacy MTLCommandQueue (viewer ImGui/MetalFX presentation)
    void* mtl_queue4() const { return queue4_; }       // Native MTL4CommandQueue
    void* mtl_shared_event() const { return shared_event_; }
    void* mtl_library() const { return library_; }
    void* compute_pipeline(const std::string& kernel_name);

    std::string device_name() const;
    uint64_t recommended_max_working_set_bytes() const;
    size_t max_threadgroup_memory_bytes() const;
    uint64_t last_signal_value() const { return last_signal_value_; }

    // Convenience buffer allocator bound to this device.
    MetalBuffer make_buffer(size_t bytes = 0) const;

    // Borrows a pooled Metal 4 command buffer slot backed by a reusable MTL4CommandAllocator.
    void* begin_command_buffer() const;
    // Commits a command buffer asynchronously on MTL4CommandQueue (caller waits via wait_completed).
    static void commit_async(void* cmd_buf);
    // Commits asynchronously and returns the MTLSharedEvent signal value for GPU-to-GPU sync.
    static uint64_t commit_async_signal(void* cmd_buf);
    // Waits on MTLSharedEvent for completion, checks commit feedback errors, resets allocator, returns GPU ms.
    static double wait_completed(void* cmd_buf);
    // Commits, waits on MTLSharedEvent, checks errors, resets allocator, returns GPU ms.
    static double commit_and_wait(void* cmd_buf);

    // Clears cached residency allocations on all idle slots so freed buffers release immediately.
    void drain_residency() const;

    // Opens/closes a unified MTL4ComputeCommandEncoder (compute + inline blit + indirect dispatch).
    void* begin_compute_encoder(void* cmd_buf) const;
    static void end_compute_encoder(void* encoder);

    // Explicit intra-encoder barrier across stage masks (use kStageDispatch / kStageBlit).
    static void encode_barrier(void* encoder, uint64_t after_stages, uint64_t before_stages);

    // Convenience single-dispatch helper.
    void dispatch_compute(
        void* cmd_buf,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);

    // Encodes a compute dispatch on an open MTL4ComputeCommandEncoder (threadsPerGrid).
    // When barrier_before is true and prior work ran since the last barrier, emits a device-visibility barrier.
    void encode_compute(
        void* encoder,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        bool barrier_before = true);

    // Encodes a compute dispatch with threadgroupsPerGrid (aligned).
    void encode_compute_grid(
        void* encoder,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t tg_grid_x, uint32_t tg_grid_y, uint32_t tg_grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        bool barrier_before = true);

    // Encodes a GPU-driven indirect compute dispatch (MTLDispatchThreadgroupsIndirectArguments at indirect_args).
    void encode_compute_indirect(
        void* encoder,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        BufferBinding indirect_args,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        bool barrier_before = true);

    // Encodes a compute dispatch binding both buffers and textures into MTL4ArgumentTable.
    void encode_compute_texture(
        void* encoder,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<void*>& textures,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        bool barrier_before = true);

    // Inline unified-encoder blit fill/copy (no separate blit encoder switch).
    void encode_fill_buffer(
        void* encoder,
        BufferBinding dst,
        size_t bytes,
        uint8_t value,
        bool barrier_before = true);

    void encode_copy_buffer(
        void* encoder,
        BufferBinding src,
        BufferBinding dst,
        size_t bytes,
        bool barrier_before = true);

private:
    struct Impl;
    Impl* impl_ = nullptr;

    void* device_ = nullptr;        // CFBridgingRetain(id<MTLDevice>)
    void* queue_ = nullptr;         // CFBridgingRetain(id<MTLCommandQueue>) — viewer presentation
    void* queue4_ = nullptr;        // CFBridgingRetain(id<MTL4CommandQueue>) — compute runtime
    void* shared_event_ = nullptr;  // CFBridgingRetain(id<MTLSharedEvent>)
    void* library_ = nullptr;       // CFBridgingRetain(id<MTLLibrary>)
    mutable uint64_t last_signal_value_ = 0;
    std::unordered_map<std::string, void*> pipelines_;  // CFBridgingRetain(id<MTLComputePipelineState>)
};

}  // namespace igs_metal
