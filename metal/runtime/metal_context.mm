#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "metal/runtime/metal_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace igs_metal {
namespace {

static_assert(kStageDispatch != 0 && kStageBlit != 0);

MTLStages to_mtl_stages(uint64_t mask) {
    MTLStages s = 0;
    if (mask & kStageDispatch) s |= MTLStageDispatch;
    if (mask & kStageBlit) s |= MTLStageBlit;
    return s;
}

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

struct CommitFeedbackState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    double gpu_ms = 0.0;
    std::string error_msg;
};

constexpr size_t kMaxCmdSlots = 6;
constexpr size_t kInitialUniformArenaBytes = 256u * 1024u;

struct CmdSlot;

struct CmdHandle {
    CmdSlot* slot = nullptr;
    uint64_t expected_gen = 0;
    uint64_t signal_value = 0;
    double gpu_ms = 0.0;
    std::string error_msg;
    bool committed = false;
    bool completed = false;
};

struct CmdSlot {
    MetalContext* owner = nullptr;
    id<MTL4CommandBuffer> cb = nil;
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4ArgumentTable> arg_table = nil;
    id<MTLBuffer> uniform_arena = nil;
    size_t uniform_pos = 0;
    id<MTLResidencySet> residency = nil;
    std::vector<id<MTLAllocation>> used_allocs;
    std::vector<id<MTLAllocation>> committed_allocs;
    std::vector<id<MTLBuffer>> retired_arenas;
    std::shared_ptr<CommitFeedbackState> feedback;
    uint64_t signal_value = 0;
    uint64_t gen = 0;
    CmdHandle* active_handle = nullptr;
    bool in_use = false;
    bool committed = false;
    bool timed_out = false;

    void track_alloc(void* obj_ptr) {
        if (obj_ptr) used_allocs.push_back((__bridge id<MTLAllocation>)obj_ptr);
    }

    std::pair<id<MTLBuffer>, size_t> alloc_uniform_bytes(id<MTLDevice> dev, const void* src, size_t bytes) {
        const size_t aligned_pos = (uniform_pos + 255u) & ~size_t(255u);
        const size_t need = (bytes + 255u) & ~size_t(255u);
        if (!uniform_arena || aligned_pos + need > uniform_arena.length) {
            size_t new_len = uniform_arena ? uniform_arena.length * 2u : kInitialUniformArenaBytes;
            while (new_len < need) new_len *= 2u;
            if (uniform_arena) retired_arenas.push_back(uniform_arena);
            uniform_arena = [dev newBufferWithLength:new_len options:MTLResourceStorageModeShared];
            if (!uniform_arena) {
                throw std::runtime_error("Failed to allocate Metal 4 uniform arena of " + std::to_string(new_len) + " bytes");
            }
            uniform_pos = 0;
        } else {
            uniform_pos = aligned_pos;
        }
        uint8_t* dst = static_cast<uint8_t*>(uniform_arena.contents) + uniform_pos;
        if (bytes > 0 && src != nullptr) std::memcpy(dst, src, bytes);
        const size_t off = uniform_pos;
        uniform_pos += need;
        track_alloc((__bridge void*)uniform_arena);
        return {uniform_arena, off};
    }

    void sync_residency_and_commit_list() {
        auto ptr_less = [](id<MTLAllocation> a, id<MTLAllocation> b) {
            return (__bridge void*)a < (__bridge void*)b;
        };
        auto ptr_eq = [](id<MTLAllocation> a, id<MTLAllocation> b) {
            return (__bridge void*)a == (__bridge void*)b;
        };
        std::sort(used_allocs.begin(), used_allocs.end(), ptr_less);
        used_allocs.erase(std::unique(used_allocs.begin(), used_allocs.end(), ptr_eq), used_allocs.end());

        bool changed = false;
        size_t i = 0, j = 0;
        while (i < committed_allocs.size() && j < used_allocs.size()) {
            void* cp = (__bridge void*)committed_allocs[i];
            void* up = (__bridge void*)used_allocs[j];
            if (cp == up) {
                ++i; ++j;
            } else if (cp < up) {
                [residency removeAllocation:committed_allocs[i]];
                changed = true;
                ++i;
            } else {
                [residency addAllocation:used_allocs[j]];
                changed = true;
                ++j;
            }
        }
        while (i < committed_allocs.size()) {
            [residency removeAllocation:committed_allocs[i++]];
            changed = true;
        }
        while (j < used_allocs.size()) {
            [residency addAllocation:used_allocs[j++]];
            changed = true;
        }
        if (changed) {
            [residency commit];
            committed_allocs = used_allocs;
        }
    }

    void reset_for_begin() {
        uniform_pos = 0;
        used_allocs.clear();
        feedback.reset();
        signal_value = 0;
        committed = false;
        [cb beginCommandBufferWithAllocator:allocator];
    }
};

struct ComputeEncoderState {
    id<MTL4ComputeCommandEncoder> enc = nil;
    CmdSlot* slot = nullptr;
    MTLStages dirty_stages = 0;
};

}  // namespace

struct MetalContext::Impl {
    std::vector<std::unique_ptr<CmdSlot>> slots;
    uint64_t next_event_val = 0;
    mutable std::mutex slot_mu;

    void complete_slot(CmdSlot* slot, bool mark_handle_completed) {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)slot->owner->shared_event_;
        uint64_t sig = 0;
        std::shared_ptr<CommitFeedbackState> fb_state;
        {
            std::lock_guard<std::mutex> lk(slot_mu);
            if (!slot->in_use || !slot->committed) return;
            sig = slot->signal_value;
            fb_state = slot->feedback;
        }

        const bool timed_out = ![ev waitUntilSignaledValue:sig timeoutMS:60000];
        double gpu_ms = 0.0;
        std::string err_msg;
        if (timed_out) {
            err_msg = "Metal 4 command buffer timed out waiting for event value " + std::to_string(sig);
            std::lock_guard<std::mutex> lk(slot_mu);
            if (mark_handle_completed && slot->active_handle) {
                slot->active_handle->gpu_ms = 0.0;
                slot->active_handle->error_msg = err_msg;
                slot->active_handle->completed = true;
            }
            slot->active_handle = nullptr;
            slot->timed_out = true;
            // Keep slot in_use/committed and retain allocator/arenas/allocs while GPU work may still run.
            return;
        }
        if (fb_state) {
            std::unique_lock<std::mutex> lk(fb_state->mu);
            fb_state->cv.wait_for(lk, std::chrono::milliseconds(500),
                                  [&]() { return fb_state->done; });
            if (fb_state->done) {
                gpu_ms = fb_state->gpu_ms;
                err_msg = fb_state->error_msg;
            }
        }

        [slot->allocator reset];
        slot->retired_arenas.clear();
        slot->used_allocs.clear();
        {
            std::lock_guard<std::mutex> lk(slot_mu);
            if (mark_handle_completed && slot->active_handle) {
                slot->active_handle->gpu_ms = gpu_ms;
                slot->active_handle->error_msg = err_msg;
                slot->active_handle->completed = true;
            }
            slot->active_handle = nullptr;
            slot->feedback.reset();
            slot->committed = false;
            slot->timed_out = false;
            slot->in_use = false;
        }
    }

    CmdHandle* acquire_handle(MetalContext* owner, id<MTLDevice> dev, id<MTLSharedEvent> event) {
        (void)event;
        (void)owner;
        (void)dev;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(slot_mu);
                for (auto& s : slots) {
                    if (!s->in_use) {
                        s->in_use = true;
                        ++s->gen;
                        s->reset_for_begin();
                        auto* h = new CmdHandle();
                        h->slot = s.get();
                        h->expected_gen = s->gen;
                        s->active_handle = h;
                        return h;
                    }
                }
            }
            // All slots busy: wait for the oldest committed (non-timed-out) slot to finish, recording its
            // completion into its still-outstanding CmdHandle so the caller never aliases slots.
            CmdSlot* oldest = nullptr;
            {
                std::lock_guard<std::mutex> lk(slot_mu);
                for (auto& s : slots) {
                    if (s->in_use && s->committed && !s->timed_out) {
                        if (!oldest || s->signal_value < oldest->signal_value) oldest = s.get();
                    }
                }
            }
            if (!oldest) {
                throw std::runtime_error("Metal 4 command buffer slot pool exhausted (more than " +
                                         std::to_string(kMaxCmdSlots) + " open un-committed or timed-out buffers)");
            }
            complete_slot(oldest, true);
        }
    }
};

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

uint64_t MetalBuffer::gpu_address() const {
    if (!buffer_) return 0;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer_;
    return static_cast<uint64_t>(buf.gpuAddress) + offset_;
}

MetalContext::MetalContext(const std::string& metallib_path) : impl_(new Impl()) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("No Metal device available");
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Failed to create legacy Metal command queue");
        }
        id<MTL4CommandQueue> queue4 = [dev newMTL4CommandQueue];
        if (!queue4) {
            throw std::runtime_error("Failed to create Metal 4 command queue (requires macOS 26+)");
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (!ev) {
            throw std::runtime_error("Failed to create MTLSharedEvent");
        }
        ev.signaledValue = 0;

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
        queue4_ = (void*)CFBridgingRetain(queue4);
        shared_event_ = (void*)CFBridgingRetain(ev);
        library_ = (void*)CFBridgingRetain(lib);

        impl_->slots.reserve(kMaxCmdSlots);
        for (size_t i = 0; i < kMaxCmdSlots; ++i) {
            auto s = std::make_unique<CmdSlot>();
            s->owner = this;
            s->cb = [dev newCommandBuffer];
            s->allocator = [dev newCommandAllocator];
            MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
            atd.maxBufferBindCount = 31;
            atd.maxTextureBindCount = 16;
            atd.maxSamplerStateBindCount = 4;
            atd.initializeBindings = YES;
            NSError* at_err = nil;
            s->arg_table = [dev newArgumentTableWithDescriptor:atd error:&at_err];
            if (!s->cb || !s->allocator || !s->arg_table) {
                std::string msg = at_err ? [at_err.localizedDescription UTF8String] : "unknown error";
                throw std::runtime_error("Failed to create Metal 4 command slot: " + msg);
            }
            s->uniform_arena = [dev newBufferWithLength:kInitialUniformArenaBytes
                                                options:MTLResourceStorageModeShared];
            MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 64;
            NSError* rs_err = nil;
            s->residency = [dev newResidencySetWithDescriptor:rsd error:&rs_err];
            if (!s->uniform_arena || !s->residency) {
                std::string msg = rs_err ? [rs_err.localizedDescription UTF8String] : "unknown error";
                throw std::runtime_error("Failed to create Metal 4 residency set: " + msg);
            }
            impl_->slots.push_back(std::move(s));
        }
    }
}

MetalContext::~MetalContext() {
    if (impl_) {
        // Wait for any outstanding committed command buffers before releasing resources.
        for (auto& s : impl_->slots) {
            if (s->in_use && s->committed && !s->timed_out) {
                try { impl_->complete_slot(s.get(), true); } catch (...) {}
            }
        }
        delete impl_;
        impl_ = nullptr;
    }
    for (auto& [name, pso] : pipelines_) {
        if (pso) CFRelease(pso);
    }
    pipelines_.clear();
    if (library_) CFRelease(library_);
    if (shared_event_) CFRelease(shared_event_);
    if (queue4_) CFRelease(queue4_);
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
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event_;
        return impl_->acquire_handle(const_cast<MetalContext*>(this), dev, ev);
    }
}

uint64_t MetalContext::commit_async_signal(void* cmd_buf) {
    @autoreleasepool {
        CmdHandle* h = static_cast<CmdHandle*>(cmd_buf);
        if (!h || h->completed || !h->slot || h->slot->gen != h->expected_gen) {
            throw std::runtime_error("Metal 4 commit_async_signal called on invalid or completed handle");
        }
        CmdSlot* slot = h->slot;
        MetalContext* ctx = slot->owner;
        id<MTL4CommandQueue> q4 = (__bridge id<MTL4CommandQueue>)ctx->queue4_;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)ctx->shared_event_;

        slot->sync_residency_and_commit_list();
        if (!slot->committed_allocs.empty()) {
            [slot->cb useResidencySet:slot->residency];
        }
        [slot->cb endCommandBuffer];

        auto fb_state = std::make_shared<CommitFeedbackState>();
        slot->feedback = fb_state;
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            std::lock_guard<std::mutex> lk(fb_state->mu);
            if (fb.error) {
                fb_state->error_msg = [fb.error.localizedDescription UTF8String];
            }
            fb_state->gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            fb_state->done = true;
            fb_state->cv.notify_all();
        }];

        uint64_t sig = 0;
        {
            std::lock_guard<std::mutex> lk(ctx->impl_->slot_mu);
            sig = ++ctx->impl_->next_event_val;
            slot->signal_value = sig;
            slot->committed = true;
            h->signal_value = sig;
            h->committed = true;
            ctx->last_signal_value_ = sig;
        }
        const id<MTL4CommandBuffer> cbs[1] = { slot->cb };
        [q4 commit:cbs count:1 options:opts];
        [q4 signalEvent:ev value:sig];
        return sig;
    }
}

void MetalContext::commit_async(void* cmd_buf) {
    (void)commit_async_signal(cmd_buf);
}

double MetalContext::wait_completed(void* cmd_buf) {
    @autoreleasepool {
        std::unique_ptr<CmdHandle> h(static_cast<CmdHandle*>(cmd_buf));
        if (!h) return 0.0;
        if (h->completed) {
            if (!h->error_msg.empty()) {
                throw std::runtime_error("Metal 4 command buffer error: " + h->error_msg);
            }
            return h->gpu_ms;
        }
        CmdSlot* slot = h->slot;
        MetalContext* ctx = slot ? slot->owner : nullptr;
        if (!slot || !ctx) return 0.0;

        uint64_t sig = 0;
        std::shared_ptr<CommitFeedbackState> fb_state;
        {
            std::lock_guard<std::mutex> lk(ctx->impl_->slot_mu);
            if (h->completed) {
                if (!h->error_msg.empty()) {
                    throw std::runtime_error("Metal 4 command buffer error: " + h->error_msg);
                }
                return h->gpu_ms;
            }
            sig = h->signal_value;
            fb_state = slot->feedback;
        }

        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)ctx->shared_event_;
        if (![ev waitUntilSignaledValue:sig timeoutMS:60000]) {
            std::lock_guard<std::mutex> lk(ctx->impl_->slot_mu);
            if (slot->active_handle == h.get()) {
                slot->active_handle = nullptr;
            }
            slot->timed_out = true;
            h->completed = true;
            throw std::runtime_error("Metal 4 command buffer timed out waiting for event value " +
                                     std::to_string(sig));
        }

        double gpu_ms = 0.0;
        std::string err_msg;
        if (fb_state) {
            std::unique_lock<std::mutex> lk(fb_state->mu);
            fb_state->cv.wait_for(lk, std::chrono::milliseconds(500),
                                  [&]() { return fb_state->done; });
            if (fb_state->done) {
                gpu_ms = fb_state->gpu_ms;
                err_msg = fb_state->error_msg;
            }
        }

        [slot->allocator reset];
        slot->retired_arenas.clear();
        slot->used_allocs.clear();
        {
            std::lock_guard<std::mutex> lk(ctx->impl_->slot_mu);
            if (slot->active_handle == h.get()) {
                slot->active_handle = nullptr;
                slot->feedback.reset();
                slot->committed = false;
                slot->in_use = false;
            }
            h->completed = true;
        }

        if (!err_msg.empty()) {
            throw std::runtime_error("Metal 4 command buffer error: " + err_msg);
        }
        return gpu_ms;
    }
}

double MetalContext::commit_and_wait(void* cmd_buf) {
    (void)commit_async_signal(cmd_buf);
    return wait_completed(cmd_buf);
}

void MetalContext::drain_residency() const {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(impl_->slot_mu);
        for (auto& s : impl_->slots) {
            if (!s->in_use && !s->committed_allocs.empty()) {
                [s->residency removeAllAllocations];
                [s->residency commit];
                s->committed_allocs.clear();
            }
        }
    }
}

void* MetalContext::begin_compute_encoder(void* cmd_buf) const {
    @autoreleasepool {
        CmdHandle* h = static_cast<CmdHandle*>(cmd_buf);
        if (!h || h->completed || !h->slot || h->slot->gen != h->expected_gen) {
            throw std::runtime_error("Metal 4 begin_compute_encoder called on invalid or completed handle");
        }
        CmdSlot* slot = h->slot;
        id<MTL4ComputeCommandEncoder> enc = [slot->cb computeCommandEncoder];
        if (!enc) throw std::runtime_error("Failed to create Metal 4 compute command encoder");
        [enc setArgumentTable:slot->arg_table];
        auto* state = new ComputeEncoderState();
        state->enc = enc;
        state->slot = slot;
        state->dirty_stages = 0;
        return state;
    }
}

void MetalContext::end_compute_encoder(void* encoder) {
    @autoreleasepool {
        auto* state = static_cast<ComputeEncoderState*>(encoder);
        if (state->dirty_stages != 0) {
            [state->enc barrierAfterStages:state->dirty_stages
                         beforeQueueStages:(MTLStageDispatch | MTLStageBlit)
                         visibilityOptions:MTL4VisibilityOptionDevice];
            state->dirty_stages = 0;
        }
        [state->enc endEncoding];
        state->enc = nil;
        delete state;
    }
}

void MetalContext::encode_barrier(void* encoder, uint64_t after_stages, uint64_t before_stages) {
    auto* state = static_cast<ComputeEncoderState*>(encoder);
    const MTLStages a = to_mtl_stages(after_stages);
    const MTLStages b = to_mtl_stages(before_stages);
    if (a != 0 && b != 0) {
        [state->enc barrierAfterEncoderStages:a
                          beforeEncoderStages:b
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
}

namespace {

void bind_args_to_slot(
    id<MTLDevice> dev,
    ComputeEncoderState* state,
    const std::vector<BufferBinding>& buffers,
    const std::vector<void*>& textures,
    const std::vector<std::pair<const void*, size_t>>& bytes_args) {
    id<MTL4ArgumentTable> at = state->slot->arg_table;
    NSUInteger idx = 0;
    for (const auto& b : buffers) {
        if (b.mtl_buffer) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)b.mtl_buffer;
            [at setAddress:(buf.gpuAddress + b.offset) atIndex:idx];
            state->slot->track_alloc(b.mtl_buffer);
        } else {
            [at setAddress:0 atIndex:idx];
        }
        ++idx;
    }
    for (const auto& ba : bytes_args) {
        if (ba.first && ba.second > 0) {
            auto [arena, off] = state->slot->alloc_uniform_bytes(dev, ba.first, ba.second);
            [at setAddress:(arena.gpuAddress + off) atIndex:idx];
        } else {
            [at setAddress:0 atIndex:idx];
        }
        ++idx;
    }
    NSUInteger tex_idx = 0;
    for (void* tptr : textures) {
        if (tptr) {
            id<MTLTexture> tex = (__bridge id<MTLTexture>)tptr;
            [at setTexture:tex.gpuResourceID atIndex:tex_idx];
            state->slot->track_alloc(tptr);
        }
        ++tex_idx;
    }
}

}  // namespace

void MetalContext::encode_compute(
    void* encoder_ptr,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    bool barrier_before) {
    if (grid_x == 0u || grid_y == 0u || grid_z == 0u) return;
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)compute_pipeline(kernel_name);
    [state->enc setComputePipelineState:pso];
    bind_args_to_slot(dev, state, buffers, {}, bytes_args);
    const MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    const MTLSize groups = MTLSizeMake((grid_x + tg_x - 1u) / tg_x,
                                       (grid_y + tg_y - 1u) / tg_y,
                                       (grid_z + tg_z - 1u) / tg_z);
    [state->enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    state->dirty_stages |= MTLStageDispatch;
}

void MetalContext::encode_compute_grid(
    void* encoder_ptr,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t tg_grid_x, uint32_t tg_grid_y, uint32_t tg_grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    bool barrier_before) {
    if (tg_grid_x == 0u || tg_grid_y == 0u || tg_grid_z == 0u) return;
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)compute_pipeline(kernel_name);
    [state->enc setComputePipelineState:pso];
    bind_args_to_slot(dev, state, buffers, {}, bytes_args);
    [state->enc dispatchThreadgroups:MTLSizeMake(tg_grid_x, tg_grid_y, tg_grid_z)
               threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    state->dirty_stages |= MTLStageDispatch;
}

void MetalContext::encode_compute_indirect(
    void* encoder_ptr,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    BufferBinding indirect_args,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    bool barrier_before) {
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)compute_pipeline(kernel_name);
    [state->enc setComputePipelineState:pso];
    bind_args_to_slot(dev, state, buffers, {}, bytes_args);
    id<MTLBuffer> ind_buf = (__bridge id<MTLBuffer>)indirect_args.mtl_buffer;
    state->slot->track_alloc(indirect_args.mtl_buffer);
    [state->enc dispatchThreadgroupsWithIndirectBuffer:(ind_buf.gpuAddress + indirect_args.offset)
                                 threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    state->dirty_stages |= MTLStageDispatch;
}

void MetalContext::encode_compute_texture(
    void* encoder_ptr,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<void*>& textures,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    bool barrier_before) {
    if (grid_x == 0u || grid_y == 0u || grid_z == 0u) return;
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)compute_pipeline(kernel_name);
    [state->enc setComputePipelineState:pso];
    bind_args_to_slot(dev, state, buffers, textures, bytes_args);
    const MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    const MTLSize groups = MTLSizeMake((grid_x + tg_x - 1u) / tg_x,
                                       (grid_y + tg_y - 1u) / tg_y,
                                       (grid_z + tg_z - 1u) / tg_z);
    [state->enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    state->dirty_stages |= MTLStageDispatch;
}

void MetalContext::encode_fill_buffer(
    void* encoder_ptr,
    BufferBinding dst,
    size_t bytes,
    uint8_t value,
    bool barrier_before) {
    if (!dst.mtl_buffer || bytes == 0) return;
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)dst.mtl_buffer;
    state->slot->track_alloc(dst.mtl_buffer);
    [state->enc fillBuffer:buf range:NSMakeRange(dst.offset, bytes) value:value];
    state->dirty_stages |= MTLStageBlit;
}

void MetalContext::encode_copy_buffer(
    void* encoder_ptr,
    BufferBinding src,
    BufferBinding dst,
    size_t bytes,
    bool barrier_before) {
    if (!src.mtl_buffer || !dst.mtl_buffer || bytes == 0) return;
    auto* state = static_cast<ComputeEncoderState*>(encoder_ptr);
    if (barrier_before && state->dirty_stages != 0) {
        [state->enc barrierAfterEncoderStages:state->dirty_stages
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionDevice];
        state->dirty_stages = 0;
    }
    id<MTLBuffer> sbuf = (__bridge id<MTLBuffer>)src.mtl_buffer;
    id<MTLBuffer> dbuf = (__bridge id<MTLBuffer>)dst.mtl_buffer;
    state->slot->track_alloc(src.mtl_buffer);
    state->slot->track_alloc(dst.mtl_buffer);
    [state->enc copyFromBuffer:sbuf
                  sourceOffset:src.offset
                      toBuffer:dbuf
             destinationOffset:dst.offset
                          size:bytes];
    state->dirty_stages |= MTLStageBlit;
}

void MetalContext::dispatch_compute(
    void* cmd_buf,
    const std::string& kernel_name,
    const std::vector<BufferBinding>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    void* enc = begin_compute_encoder(cmd_buf);
    encode_compute(enc, kernel_name, buffers, bytes_args, grid_x, grid_y, grid_z, tg_x, tg_y, tg_z, false);
    end_compute_encoder(enc);
}

}  // namespace igs_metal
