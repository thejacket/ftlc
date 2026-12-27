// MIT License, see LICENSE
#pragma once

#include <ftlc/win32_ffi.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace ftlc::cuda {
using CUdeviceptr = std::uint64_t;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUevent = struct CUevent_st*;
static_assert(sizeof(int) == 4 && sizeof(std::size_t) == 8);

struct error {
    int code;
    std::string message;
    bool unavailable = false;
};

struct dim3 { unsigned x = 1, y = 1, z = 1; };
template<class T> struct device_ptr { CUdeviceptr value; };

namespace detail {
template<class T> T& live(const std::shared_ptr<T>& owner) {
    if (!owner) throw error{-1, "moved-from CUDA object"};
    return *owner;
}

#define FTLC_CUDA_UNPACK(...) __VA_ARGS__
extern "C" {
#ifdef FTLC_CUDA_DIRECT
#define FTLC_CUDA(name, signature, args) \
    [[gnu::import_module("nvcuda.dll"), gnu::import_name(#name)]] int ftlc_##name signature;
#else
#define FTLC_CUDA(name, signature, args) \
    [[gnu::import_module("*")]] int ftlc_##name(void* address, FTLC_CUDA_UNPACK signature);
#endif
#include "detail/cuda_symbols.inc"
#undef FTLC_CUDA
}

struct api {
#ifdef FTLC_CUDA_DIRECT
#define FTLC_CUDA(name, signature, args) int name signature const { return ftlc_##name args; }
#else
    win32::library dll;
#define FTLC_CUDA(name, signature, args) \
    void* addr_##name = nullptr; \
    int name signature const { return ftlc_##name(addr_##name, FTLC_CUDA_UNPACK args); }
#endif
#include "detail/cuda_symbols.inc"
#undef FTLC_CUDA
#undef FTLC_CUDA_UNPACK

#ifndef FTLC_CUDA_DIRECT
    explicit api(const char16_t* name) : dll(name) {
        if (!dll) {
            unsigned code = win32::last_error();
            throw error{int(code), "LoadLibraryExW failed, Windows error " + std::to_string(code), code == 126};
        }
#define FTLC_CUDA(symbol, signature, args) \
        addr_##symbol = dll.find(#symbol); \
        if (!addr_##symbol) throw error{int(win32::last_error()), "missing CUDA export " #symbol};
#include "detail/cuda_symbols.inc"
#undef FTLC_CUDA
    }
#endif

    void check(int code, const char* operation, const char* log = nullptr) const {
        if (!code) return;
        const char* name = nullptr;
        const char* reason = nullptr;
        cuGetErrorName(code, &name);
        cuGetErrorString(code, &reason);
        std::string text = std::string(operation) + " failed (" + std::to_string(code) + ")";
        if (name) text += std::string(" ") + name;
        if (reason) text += std::string(" - ") + reason;
        if (log && *log) text += std::string("\n") + log;
        throw error{code, text, code == 100}; // CUDA_ERROR_NO_DEVICE
    }

    CUcontext current() const {
        CUcontext c = nullptr;
        check(cuCtxGetCurrent(&c), "cuCtxGetCurrent");
        return c;
    }
};

struct retained {
    std::shared_ptr<api> driver;
    int ordinal;
    CUcontext handle = nullptr;

    retained(std::shared_ptr<api> d, int id) : driver(std::move(d)), ordinal(id) {
        auto& dispatch = live(driver);
        dispatch.check(dispatch.cuDevicePrimaryCtxRetain(&handle, id), "cuDevicePrimaryCtxRetain");
    }
    ~retained() { driver->cuDevicePrimaryCtxRelease_v2(ordinal); }
    api& current() const {
        if (driver->current() != handle) throw error{-1, "CUDA context is not current on this thread"};
        return *driver;
    }
};
}

class device;
class driver {
    std::shared_ptr<detail::api> api_;

public:
#ifdef FTLC_CUDA_DIRECT
    driver() : api_(std::make_shared<detail::api>()) {
#else
    explicit driver(const char16_t* dll = u"nvcuda.dll") : api_(std::make_shared<detail::api>(dll)) {
#endif
        api_->check(api_->cuInit(0), "cuInit");
    }
    driver(const driver&) = delete;
    driver& operator=(const driver&) = delete;
    driver(driver&&) = default;
    driver& operator=(driver&&) = default;
    int version() const {
        int value = 0;
        auto& api = detail::live(api_);
        api.check(api.cuDriverGetVersion(&value), "cuDriverGetVersion");
        return value;
    }
    int count() const {
        int n = 0;
        auto& api = detail::live(api_);
        api.check(api.cuDeviceGetCount(&n), "cuDeviceGetCount");
        return n;
    }
    CUcontext current() const { return detail::live(api_).current(); }
    friend class device;
};

class device {
    std::shared_ptr<detail::api> api_;
    int id_ = 0;

public:
    explicit device(const driver& d, int ordinal = 0) : api_(d.api_) {
        auto& api = detail::live(api_);
        api.check(api.cuDeviceGet(&id_, ordinal), "cuDeviceGet");
    }
    device(const device&) = delete;
    device& operator=(const device&) = delete;
    device(device&&) = default;
    device& operator=(device&&) = default;
    std::string name() const {
        char buf[256] = {};
        auto& api = detail::live(api_);
        api.check(api.cuDeviceGetName(buf, sizeof buf, id_), "cuDeviceGetName");
        return buf;
    }
    std::size_t memory() const {
        std::size_t bytes = 0;
        auto& api = detail::live(api_);
        api.check(api.cuDeviceTotalMem_v2(&bytes, id_), "cuDeviceTotalMem_v2");
        return bytes;
    }
    int attribute(int key) const {
        int value = 0;
        auto& api = detail::live(api_);
        api.check(api.cuDeviceGetAttribute(&value, key, id_), "cuDeviceGetAttribute");
        return value;
    }
    int capability() const { return 10 * attribute(75) + attribute(76); }
    friend class primary_context;
};

// Push/pop pairs are thread-affine and must unwind in LIFO order.
class current_context {
    std::shared_ptr<detail::retained> state_;

public:
    explicit current_context(std::shared_ptr<detail::retained> state) : state_(std::move(state)) {
        auto& api = *detail::live(state_).driver;
        api.check(api.cuCtxPushCurrent_v2(state_->handle), "cuCtxPushCurrent_v2");
    }
    current_context(const current_context&) = delete;
    current_context& operator=(const current_context&) = delete;
    current_context(current_context&&) = default;
    ~current_context() {
        CUcontext popped = nullptr;
        if (state_) state_->driver->cuCtxPopCurrent_v2(&popped);
    }
};

class primary_context {
    std::shared_ptr<detail::retained> state_;

public:
    explicit primary_context(const device& d) : state_(std::make_shared<detail::retained>(d.api_, d.id_)) {}
    primary_context(const primary_context&) = delete;
    primary_context& operator=(const primary_context&) = delete;
    primary_context(primary_context&&) = default;
    primary_context& operator=(primary_context&&) = default;
    [[nodiscard]] current_context push() const { return current_context(state_); }
    CUcontext handle() const { return detail::live(state_).handle; }
    std::shared_ptr<detail::retained> state() const { return state_; }
};

namespace detail {
// Each resource keeps its context and the dispatch table alive, even across moves.
// Cleanup may happen after a user scope popped the context.
template<class H> struct resource {
    std::shared_ptr<retained> state;
    H handle{};

    explicit resource(const primary_context& ctx) : state(ctx.state()) {}
    resource(const resource&) = delete;
    resource& operator=(const resource&) = delete;
    resource(resource&& other) noexcept
        : state(std::move(other.state)), handle(std::exchange(other.handle, H{})) {}
    resource& operator=(resource&& other) noexcept {
        if (this != &other) {
            release();
            state = std::move(other.state);
            handle = std::exchange(other.handle, H{});
        }
        return *this;
    }
    void release() noexcept {
        if (!handle) return;
        auto& api = *state->driver;
        if (api.cuCtxPushCurrent_v2(state->handle)) return;
        if constexpr (std::is_same_v<H, CUstream>) api.cuStreamDestroy_v2(handle);
        else if constexpr (std::is_same_v<H, CUevent>) api.cuEventDestroy_v2(handle);
        else if constexpr (std::is_same_v<H, CUmodule>) api.cuModuleUnload(handle);
        else if constexpr (std::is_same_v<H, CUdeviceptr>) api.cuMemFree_v2(handle);
        else api.cuMemFreeHost(handle);
        CUcontext popped = nullptr;
        api.cuCtxPopCurrent_v2(&popped);
    }
    ~resource() { release(); }

    api& current() const { return live(state).current(); }
    void require(CUcontext ctx) const {
        if (!state || state->handle != ctx) throw error{-1, "CUDA resource belongs to another context"};
    }
};

template<class T> std::size_t bytes(std::size_t count) {
    static_assert(std::is_trivially_copyable_v<T>, "buffers require trivially copyable elements");
    if (count > static_cast<std::size_t>(-1) / sizeof(T)) throw error{-1, "buffer size overflow"};
    return count * sizeof(T);
}
}

class stream {
    detail::resource<CUstream> r_;

public:
    explicit stream(const primary_context& ctx, bool nonblocking = false) : r_(ctx) {
        auto& api = r_.current();
        api.check(api.cuStreamCreate(&r_.handle, nonblocking ? 1u : 0u), "cuStreamCreate");
    }
    CUstream handle(CUcontext ctx) const { r_.require(ctx); return r_.handle; }
    void synchronize() const {
        auto& api = r_.current();
        api.check(api.cuStreamSynchronize(r_.handle), "cuStreamSynchronize");
    }
};

class event {
    detail::resource<CUevent> r_;

public:
    explicit event(const primary_context& ctx) : r_(ctx) {
        auto& api = r_.current();
        api.check(api.cuEventCreate(&r_.handle, 0), "cuEventCreate");
    }
    void record(const stream& s) const {
        auto& api = r_.current();
        api.check(api.cuEventRecord(r_.handle, s.handle(r_.state->handle)), "cuEventRecord");
    }
    void synchronize() const {
        auto& api = r_.current();
        api.check(api.cuEventSynchronize(r_.handle), "cuEventSynchronize");
    }
    float elapsed_ms(const event& stop) const {
        auto& api = r_.current();
        stop.r_.require(r_.state->handle);
        float ms = 0;
        api.check(api.cuEventElapsedTime(&ms, r_.handle, stop.r_.handle), "cuEventElapsedTime");
        return ms;
    }
};

template<class T> class pinned_buffer {
    detail::resource<void*> r_;
    std::size_t count_;

public:
    pinned_buffer(const primary_context& ctx, std::size_t count) : r_(ctx), count_(count) {
        auto& api = r_.current();
        if (count) api.check(api.cuMemAllocHost_v2(&r_.handle, detail::bytes<T>(count)), "cuMemAllocHost_v2");
    }
    T* data() { return static_cast<T*>(r_.handle); }
    const T* data() const { return static_cast<const T*>(r_.handle); }
    std::size_t size() const { return r_.handle ? count_ : 0; }
    void require(CUcontext ctx, std::size_t n) const {
        r_.require(ctx);
        if (n > size()) throw error{-1, "pinned buffer too small"};
    }
};

template<class T> class device_buffer {
    detail::resource<CUdeviceptr> r_;
    std::size_t count_;

    std::size_t checked_bytes(std::size_t n) const {
        if (n > size()) throw error{-1, "device buffer too small"};
        return detail::bytes<T>(n);
    }

public:
    device_buffer(const primary_context& ctx, std::size_t count) : r_(ctx), count_(count) {
        auto& api = r_.current();
        if (count) api.check(api.cuMemAlloc_v2(&r_.handle, detail::bytes<T>(count)), "cuMemAlloc_v2");
    }
    device_ptr<T> data() const { return {r_.handle}; }
    std::size_t size() const { return r_.handle ? count_ : 0; }
    void upload(const T* src, std::size_t n) {
        if (!n) return;
        auto& api = r_.current();
        api.check(api.cuMemcpyHtoD_v2(r_.handle, src, checked_bytes(n)), "cuMemcpyHtoD_v2");
    }
    void download(T* dst, std::size_t n) const {
        if (!n) return;
        auto& api = r_.current();
        api.check(api.cuMemcpyDtoH_v2(dst, r_.handle, checked_bytes(n)), "cuMemcpyDtoH_v2");
    }
    void upload_async(const pinned_buffer<T>& src, std::size_t n, const stream& s) {
        if (!n) return;
        auto& api = r_.current();
        src.require(r_.state->handle, n);
        api.check(api.cuMemcpyHtoDAsync_v2(r_.handle, src.data(), checked_bytes(n), s.handle(r_.state->handle)),
                  "cuMemcpyHtoDAsync_v2");
    }
    void download_async(pinned_buffer<T>& dst, std::size_t n, const stream& s) const {
        if (!n) return;
        auto& api = r_.current();
        dst.require(r_.state->handle, n);
        api.check(api.cuMemcpyDtoHAsync_v2(dst.data(), r_.handle, checked_bytes(n), s.handle(r_.state->handle)),
                  "cuMemcpyDtoHAsync_v2");
    }
};

namespace detail {
template<class... Ts> struct types {};
template<class T> struct is_device_ptr : std::false_type {};
template<class T> struct is_device_ptr<device_ptr<T>> : std::true_type {};
template<class T> void* slot(T& arg) {
    if constexpr (is_device_ptr<T>::value) return &arg.value;
    else {
        static_assert((std::is_integral_v<T> && !std::is_same_v<T, bool> && sizeof(T) <= 8)
                      || std::is_same_v<T, float> || std::is_same_v<T, double>,
                      "CUDA arguments must be fixed-width scalar values or device_ptr<T>");
        return &arg;
    }
}
}

template<class... Expected> class kernel;
class module {
    std::shared_ptr<detail::resource<CUmodule>> r_;

public:
    module(const primary_context& ctx, const void* ptx, std::size_t bytes)
        : r_(std::make_shared<detail::resource<CUmodule>>(ctx)) {
        const auto* text = static_cast<const char*>(ptx);
        if (!text || bytes < 2 || text[bytes-1]) throw error{-1, "PTX must be nonempty and NUL-terminated"};
        for (std::size_t i = 0; i + 1 < bytes; ++i)
            if (!text[i]) throw error{-1, "embedded NUL in PTX"};
        auto& api = r_->current();
        char log[4096] = {};
        int options[] = {5, 6}; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log) - 1)};
        int rc = api.cuModuleLoadDataEx(&r_->handle, ptx, 2, options, values);
        api.check(rc, "cuModuleLoadDataEx", log);
    }
    template<class Char, std::size_t N>
    module(const primary_context& ctx, const Char (&text)[N]) : module(ctx, text, N) {
        static_assert(sizeof(Char) == 1);
    }
    module(const module&) = delete;
    module& operator=(const module&) = delete;
    module(module&&) = default;
    module& operator=(module&&) = default;

    template<class... Expected> kernel<Expected...> get(const char* name) const {
        return kernel<Expected...>(r_, name);
    }
};

template<class... Expected> class kernel {
    std::shared_ptr<detail::resource<CUmodule>> module_;
    CUfunction fn_ = nullptr;

public:
    kernel(std::shared_ptr<detail::resource<CUmodule>> m, const char* name) : module_(std::move(m)) {
        auto& api = detail::live(module_).current();
        api.check(api.cuModuleGetFunction(&fn_, module_->handle, name), "cuModuleGetFunction", name);
    }

    template<class... Args>
    void launch(dim3 grid, dim3 block, unsigned shared, const stream& s, Args... args) const {
        static_assert(std::is_same_v<detail::types<Expected...>, detail::types<Args...>>,
                      "CUDA kernel argument count or type mismatch");
        if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z)
            throw error{-1, "CUDA launch dimensions must be nonzero"};
        auto& api = detail::live(module_).current();
        CUstream queue = s.handle(module_->state->handle);
        // cuLaunchKernel copies values from these addresses during the call, including device addresses.
        void* params[sizeof...(Args) ? sizeof...(Args) : 1] = {detail::slot(args)...};
        api.check(api.cuLaunchKernel(fn_, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                    shared, queue, sizeof...(Args) ? params : nullptr, nullptr), "cuLaunchKernel");
    }
};
}
