#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "metal/runtime/metal_context.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace igs_metal {
namespace {

std::filesystem::path executable_dir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0)
        return std::filesystem::current_path();
    return std::filesystem::weakly_canonical(path.c_str()).parent_path();
}

std::string find_metallib(const std::string& explicit_path) {
    if (!explicit_path.empty() && std::filesystem::is_regular_file(explicit_path))
        return explicit_path;
    if (const char* env = std::getenv("INSTANTGS_METALLIB")) {
        if (*env && std::filesystem::is_regular_file(env))
            return env;
    }
    const auto exe_candidate = executable_dir() / "instantgs_metal.metallib";
    if (std::filesystem::is_regular_file(exe_candidate))
        return exe_candidate.string();
    const auto cwd_candidate = std::filesystem::current_path() / "instantgs_metal.metallib";
    if (std::filesystem::is_regular_file(cwd_candidate))
        return cwd_candidate.string();
    const auto build_candidate = std::filesystem::current_path() / "build/instantgs_metal.metallib";
    if (std::filesystem::is_regular_file(build_candidate))
        return build_candidate.string();
    throw std::runtime_error("Could not locate instantgs_metal.metallib (set INSTANTGS_METALLIB)");
}

void check_cmd_error(id<MTLCommandBuffer> cb) {
    if (cb.status == MTLCommandBufferStatusError) {
        std::string msg = cb.error ? [cb.error.localizedDescription UTF8String] : "unknown Metal error";
        throw std::runtime_error("Metal command buffer error: " + msg);
    }
}

}  // namespace

MetalBuffer::MetalBuffer(void* mtl_device, size_t bytes) {
    reserve(mtl_device, bytes);
    size_ = bytes;
}

MetalBuffer::~MetalBuffer() {
    release();
}

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : buffer_(other.buffer_),
      capacity_(other.capacity_),
      size_(other.size_),
      offset_(other.offset_),
      external_(other.external_) {
    other.buffer_ = nullptr;
    other.capacity_ = 0;
    other.size_ = 0;
    other.offset_ = 0;
    other.external_ = false;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        buffer_ = other.buffer_;
        capacity_ = other.capacity_;
        size_ = other.size_;
        offset_ = other.offset_;
        external_ = other.external_;
        other.buffer_ = nullptr;
        other.capacity_ = 0;
        other.size_ = 0;
        other.offset_ = 0;
        other.external_ = false;
    }
    return *this;
}

void MetalBuffer::release() {
    if (buffer_) {
        CFRelease(buffer_);
        buffer_ = nullptr;
    }
    capacity_ = 0;
    size_ = 0;
    offset_ = 0;
    external_ = false;
}

void MetalBuffer::wrap_external(
    void* mtl_buffer, size_t byte_offset, size_t size_bytes, void* expected_device) {
    if (!mtl_buffer) {
        throw std::invalid_argument("wrap_external: null MTLBuffer pointer");
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buffer;
    if (![buf conformsToProtocol:@protocol(MTLBuffer)]) {
        throw std::invalid_argument("wrap_external: pointer is not an id<MTLBuffer>");
    }
    if (expected_device && buf.device != (__bridge id<MTLDevice>)expected_device) {
        throw std::invalid_argument("wrap_external: MTLBuffer belongs to a different Metal device");
    }
    const size_t buf_len = static_cast<size_t>(buf.length);
    if (byte_offset > buf_len || size_bytes > buf_len - byte_offset) {
        throw std::invalid_argument(
            "wrap_external: slice [" + std::to_string(byte_offset) + ", +" +
            std::to_string(size_bytes) + ") exceeds MTLBuffer length " + std::to_string(buf_len));
    }
    release();
    buffer_ = const_cast<void*>(CFRetain(mtl_buffer));
    capacity_ = size_bytes;
    size_ = size_bytes;
    offset_ = byte_offset;
    external_ = true;
}

void MetalBuffer::reserve(void* mtl_device, size_t bytes) {
    if (bytes == 0) return;
    if (external_) {
        if (bytes > capacity_) {
            throw std::runtime_error(
                "External MetalBuffer too small: need " + std::to_string(bytes) +
                " bytes, have " + std::to_string(capacity_));
        }
        return;
    }
    if (bytes <= capacity_) return;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
    // Grow in 256-byte aligned chunks.
    const size_t alloc = (bytes + 255u) & ~size_t(255u);
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error("Failed to allocate MetalBuffer of " + std::to_string(alloc) + " bytes");
    }
    if (buffer_) CFRelease(buffer_);
    buffer_ = (void*)CFBridgingRetain(buf);
    capacity_ = alloc;
    offset_ = 0;
    external_ = false;
}

void MetalBuffer::resize(void* mtl_device, size_t bytes) {
    reserve(mtl_device, bytes);
    size_ = bytes;
}

void MetalBuffer::upload(void* mtl_device, const void* src, size_t bytes) {
    if (external_) release();
    resize(mtl_device, bytes);
    if (bytes > 0 && src != nullptr) {
        std::memcpy(data(), src, bytes);
    }
}

void* MetalBuffer::data() const {
    if (!buffer_) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer_;
    if (buf.storageMode == MTLStorageModePrivate) return nullptr;
    return static_cast<uint8_t*>([buf contents]) + offset_;
}

MetalContext::MetalContext(const std::string& metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("No Metal device available");
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Failed to create Metal command queue");
        }
        const std::string lib_file = find_metallib(metallib_path);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_file.c_str()]];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            std::string msg = err ? [err.localizedDescription UTF8String] : "unknown error";
            throw std::runtime_error("Failed to load metallib '" + lib_file + "': " + msg);
        }
        device_ = (void*)CFBridgingRetain(dev);
        queue_ = (void*)CFBridgingRetain(queue);
        library_ = (void*)CFBridgingRetain(lib);
    }
}

MetalContext::~MetalContext() {
    for (auto& [name, pso] : pipelines_) {
        if (pso) CFRelease(pso);
    }
    pipelines_.clear();
    if (library_) CFRelease(library_);
    if (queue_) CFRelease(queue_);
    if (device_) CFRelease(device_);
}

std::string MetalContext::device_name() const {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return [dev.name UTF8String];
}

uint64_t MetalContext::recommended_max_working_set_bytes() const {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return dev.recommendedMaxWorkingSetSize;
}

size_t MetalContext::max_threadgroup_memory_bytes() const {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return dev.maxThreadgroupMemoryLength;
}

MetalBuffer MetalContext::make_buffer(size_t bytes) const {
    if (bytes == 0) return MetalBuffer();
    return MetalBuffer(device_, bytes);
}

void* MetalContext::compute_pipeline(const std::string& kernel_name) {
    auto it = pipelines_.find(kernel_name);
    if (it != pipelines_.end()) return it->second;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library_;
        NSString* fn_name = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (!fn) {
            throw std::runtime_error("Metal kernel not found in metallib: " + kernel_name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [err.localizedDescription UTF8String] : "unknown error";
            throw std::runtime_error("Failed to create compute pipeline '" + kernel_name + "': " + msg);
        }
        void* retained = (void*)CFBridgingRetain(pso);
        pipelines_.emplace(kernel_name, retained);
        return retained;
    }
}

void* MetalContext::begin_command_buffer() const {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) throw std::runtime_error("Failed to create Metal command buffer");
        return (void*)CFBridgingRetain(cb);
    }
}

void MetalContext::commit_async(void* cmd_buf) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        [cb commit];
    }
}

double MetalContext::wait_completed(void* cmd_buf) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf;
        [cb waitUntilCompleted];
        check_cmd_error(cb);
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
}

double MetalContext::commit_and_wait(void* cmd_buf) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf;
        [cb commit];
        [cb waitUntilCompleted];
        check_cmd_error(cb);
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
}

void* MetalContext::begin_compute_encoder(void* cmd_buf) const {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) throw std::runtime_error("Failed to create Metal compute command encoder");
        return (void*)CFBridgingRetain(enc);
    }
}

void MetalContext::end_compute_encoder(void* encoder) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)encoder;
        [enc endEncoding];
    }
}

void MetalContext::encode_compute(
    void* encoder_ptr,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_ptr;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)compute_pipeline(kernel_name);
    [enc setComputePipelineState:pso];
    NSUInteger idx = 0;
    for (const auto& b : buffers) {
        if (b.mtl_buffer) {
            [enc setBuffer:(__bridge id<MTLBuffer>)b.mtl_buffer offset:b.offset atIndex:idx];
        } else {
            [enc setBuffer:nil offset:0 atIndex:idx];
        }
        ++idx;
    }
    for (const auto& [ptr, sz] : bytes_args) {
        [enc setBytes:ptr length:sz atIndex:idx];
        ++idx;
    }
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    MTLSize groups = MTLSizeMake((grid_x + tg_x - 1u) / tg_x,
                                 (grid_y + tg_y - 1u) / tg_y,
                                 (grid_z + tg_z - 1u) / tg_z);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

void MetalContext::dispatch_compute(
    void* cmd_buf,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_compute((__bridge void*)enc, kernel_name, buffers, bytes_args,
                       grid_x, grid_y, grid_z, tg_x, tg_y, tg_z);
        [enc endEncoding];
    }
}

}  // namespace igs_metal
