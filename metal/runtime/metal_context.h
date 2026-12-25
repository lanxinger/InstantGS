#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace igs_metal {

struct BufferBinding {
    void* mtl_buffer;  // id<MTLBuffer>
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

// Manages the Metal device, command queue, compiled metallib, and pipeline cache.
class MetalContext {
public:
    explicit MetalContext(const std::string& metallib_path = "");
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    void* mtl_device() const { return device_; }
    void* mtl_queue() const { return queue_; }
    void* mtl_library() const { return library_; }
    void* compute_pipeline(const std::string& kernel_name);

    std::string device_name() const;
    uint64_t recommended_max_working_set_bytes() const;
    size_t max_threadgroup_memory_bytes() const;

    // Convenience buffer allocator bound to this device.
    MetalBuffer make_buffer(size_t bytes = 0) const;

    // Creates a new command buffer (autoreleased / bridged).
    void* begin_command_buffer() const;
    // Commits a command buffer without waiting (caller retains ownership until wait_completed).
    static void commit_async(void* cmd_buf);
    // Waits for an async-committed command buffer to finish, releases it, and returns GPU ms.
    static double wait_completed(void* cmd_buf);
    // Commits a command buffer, waits until completed, and returns GPU duration in ms.
    static double commit_and_wait(void* cmd_buf);

    // Opens/closes a single MTLComputeCommandEncoder for fusing multiple dispatches.
    void* begin_compute_encoder(void* cmd_buf) const;
    static void end_compute_encoder(void* encoder);

    // Helper to encode a 1D or 3D compute dispatch onto an existing command buffer.
    void dispatch_compute(
        void* cmd_buf,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);

    // Encodes a compute dispatch using an already-open MTLComputeCommandEncoder.
    void encode_compute(
        void* encoder,
        const std::string& kernel_name,
        const std::vector<BufferBinding>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);

private:
    void* device_ = nullptr;   // CFBridgingRetain(id<MTLDevice>)
    void* queue_ = nullptr;    // CFBridgingRetain(id<MTLCommandQueue>)
    void* library_ = nullptr;  // CFBridgingRetain(id<MTLLibrary>)
    std::unordered_map<std::string, void*> pipelines_;  // CFBridgingRetain(id<MTLComputePipelineState>)
};

}  // namespace igs_metal
