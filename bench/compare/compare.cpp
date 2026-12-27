// MIT License, see LICENSE
// Portable 4-way benchmark comparing MSVC, MinGW-w64 GCC, stock FTLC 0.4.25, and patched FTLC
// on baseline x86-64 (SSE2): host C++23 CPU matmul, Win64 DLL FFI, narrow-int ABI, and RTX 4090 PTX.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef BENCH_STRUCT_FFI
#define BENCH_STRUCT_FFI 0
#endif

struct Float2 {
    float x;
    float y;
};

struct Dim3 {
    std::uint32_t x;
    std::uint32_t y;
    std::uint32_t z;
};

#ifdef __FTLC__

extern "C" {
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("LoadLibraryExW")]]
void* win_load_library_ex(const char16_t* name, void* reserved, std::uint32_t flags);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetProcAddress")]]
void* win_get_proc_address(void* module, const char* name);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("FreeLibrary")]]
std::int32_t win_free_library(void* module);

[[gnu::import_module("ffi_bench.dll"), gnu::import_name("ffi_add_u64")]]
std::uint64_t ffi_add_u64(std::uint64_t a, std::uint64_t b);
[[gnu::import_module("ffi_bench.dll"), gnu::import_name("ffi_ret_i8")]]
std::int8_t ffi_ret_i8();
[[gnu::import_module("ffi_bench.dll"), gnu::import_name("ffi_ret_u16")]]
std::uint16_t ffi_ret_u16();
[[gnu::import_module("*")]]
std::uint64_t dyn_add_u64(void* fn, std::uint64_t a, std::uint64_t b);

#if BENCH_STRUCT_FFI
[[gnu::import_module("ffi_bench.dll"), gnu::import_name("ffi_add_float2")]]
Float2 ffi_add_float2(Float2 a, Float2 b);
[[gnu::import_module("ffi_bench.dll"), gnu::import_name("ffi_add_dim3")]]
Dim3 ffi_add_dim3(Dim3 a, Dim3 b);
#endif

// CUDA Driver API dynamic call bridges (no CUDA SDK headers or .lib files)
[[gnu::import_module("*")]] int cu_init_call(void* fn, unsigned flags);
[[gnu::import_module("*")]] int cu_dev_get_call(void* fn, int* dev, int ordinal);
[[gnu::import_module("*")]] int cu_pctx_retain_call(void* fn, void** ctx, int dev);
[[gnu::import_module("*")]] int cu_pctx_release_call(void* fn, int dev);
[[gnu::import_module("*")]] int cu_ctx_set_call(void* fn, void* ctx);
[[gnu::import_module("*")]] int cu_mod_load_call(void* fn, void** mod, const void* image);
[[gnu::import_module("*")]] int cu_mod_unload_call(void* fn, void* mod);
[[gnu::import_module("*")]] int cu_mod_fn_call(void* fn, void** func, void* mod, const char* name);
[[gnu::import_module("*")]] int cu_mem_alloc_call(void* fn, std::uint64_t* ptr, std::size_t bytes);
[[gnu::import_module("*")]] int cu_mem_free_call(void* fn, std::uint64_t ptr);
[[gnu::import_module("*")]] int cu_htod_call(void* fn, std::uint64_t dst, const void* src, std::size_t bytes);
[[gnu::import_module("*")]] int cu_dtoh_call(void* fn, void* dst, std::uint64_t src, std::size_t bytes);
[[gnu::import_module("*")]] int cu_stream_create_call(void* fn, void** s, unsigned flags);
[[gnu::import_module("*")]] int cu_stream_destroy_call(void* fn, void* s);
[[gnu::import_module("*")]] int cu_stream_sync_call(void* fn, void* s);
[[gnu::import_module("*")]] int cu_event_create_call(void* fn, void** e, unsigned flags);
[[gnu::import_module("*")]] int cu_event_destroy_call(void* fn, void* e);
[[gnu::import_module("*")]] int cu_event_record_call(void* fn, void* e, void* s);
[[gnu::import_module("*")]] int cu_event_sync_call(void* fn, void* e);
[[gnu::import_module("*")]] int cu_event_elapsed_call(void* fn, float* ms, void* a, void* b);
[[gnu::import_module("*")]] int cu_launch_call(
    void* fn, void* f,
    unsigned gx, unsigned gy, unsigned gz,
    unsigned bx, unsigned by, unsigned bz,
    unsigned shared, void* s, void** params, void** extra);
}

static void* load_dll_local(const char16_t* name) { return win_load_library_ex(name, nullptr, 0); }
static void* load_dll_sys32(const char16_t* name) { return win_load_library_ex(name, nullptr, 0x00000800u); }
static void* get_sym(void* lib, const char* name) { return win_get_proc_address(lib, name); }
static void unload_dll(void* lib) { if (lib) win_free_library(lib); }

#else

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

extern "C" {
__declspec(dllimport) std::uint64_t ffi_add_u64(std::uint64_t a, std::uint64_t b);
__declspec(dllimport) std::int8_t ffi_ret_i8();
__declspec(dllimport) std::uint16_t ffi_ret_u16();
#if BENCH_STRUCT_FFI
__declspec(dllimport) Float2 ffi_add_float2(Float2 a, Float2 b);
__declspec(dllimport) Dim3 ffi_add_dim3(Dim3 a, Dim3 b);
#endif
}

using AddU64Fn = std::uint64_t (*)(std::uint64_t, std::uint64_t);
static std::uint64_t dyn_add_u64(void* fn, std::uint64_t a, std::uint64_t b) {
    return reinterpret_cast<AddU64Fn>(fn)(a, b);
}

static void* load_dll_local(const char16_t* name) {
    return static_cast<void*>(LoadLibraryExW(reinterpret_cast<LPCWSTR>(name), nullptr, 0));
}
static void* load_dll_sys32(const char16_t* name) {
    return static_cast<void*>(LoadLibraryExW(reinterpret_cast<LPCWSTR>(name), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
}
static void* get_sym(void* lib, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
}
static void unload_dll(void* lib) {
    if (lib) FreeLibrary(static_cast<HMODULE>(lib));
}

static int cu_init_call(void* fn, unsigned flags) {
    return reinterpret_cast<int (*)(unsigned)>(fn)(flags);
}
static int cu_dev_get_call(void* fn, int* dev, int ordinal) {
    return reinterpret_cast<int (*)(int*, int)>(fn)(dev, ordinal);
}
static int cu_pctx_retain_call(void* fn, void** ctx, int dev) {
    return reinterpret_cast<int (*)(void**, int)>(fn)(ctx, dev);
}
static int cu_pctx_release_call(void* fn, int dev) {
    return reinterpret_cast<int (*)(int)>(fn)(dev);
}
static int cu_ctx_set_call(void* fn, void* ctx) {
    return reinterpret_cast<int (*)(void*)>(fn)(ctx);
}
static int cu_mod_load_call(void* fn, void** mod, const void* image) {
    return reinterpret_cast<int (*)(void**, const void*)>(fn)(mod, image);
}
static int cu_mod_unload_call(void* fn, void* mod) {
    return reinterpret_cast<int (*)(void*)>(fn)(mod);
}
static int cu_mod_fn_call(void* fn, void** func, void* mod, const char* name) {
    return reinterpret_cast<int (*)(void**, void*, const char*)>(fn)(func, mod, name);
}
static int cu_mem_alloc_call(void* fn, std::uint64_t* ptr, std::size_t bytes) {
    return reinterpret_cast<int (*)(std::uint64_t*, std::size_t)>(fn)(ptr, bytes);
}
static int cu_mem_free_call(void* fn, std::uint64_t ptr) {
    return reinterpret_cast<int (*)(std::uint64_t)>(fn)(ptr);
}
static int cu_htod_call(void* fn, std::uint64_t dst, const void* src, std::size_t bytes) {
    return reinterpret_cast<int (*)(std::uint64_t, const void*, std::size_t)>(fn)(dst, src, bytes);
}
static int cu_dtoh_call(void* fn, void* dst, std::uint64_t src, std::size_t bytes) {
    return reinterpret_cast<int (*)(void*, std::uint64_t, std::size_t)>(fn)(dst, src, bytes);
}
static int cu_stream_create_call(void* fn, void** s, unsigned flags) {
    return reinterpret_cast<int (*)(void**, unsigned)>(fn)(s, flags);
}
static int cu_stream_destroy_call(void* fn, void* s) {
    return reinterpret_cast<int (*)(void*)>(fn)(s);
}
static int cu_stream_sync_call(void* fn, void* s) {
    return reinterpret_cast<int (*)(void*)>(fn)(s);
}
static int cu_event_create_call(void* fn, void** e, unsigned flags) {
    return reinterpret_cast<int (*)(void**, unsigned)>(fn)(e, flags);
}
static int cu_event_destroy_call(void* fn, void* e) {
    return reinterpret_cast<int (*)(void*)>(fn)(e);
}
static int cu_event_record_call(void* fn, void* e, void* s) {
    return reinterpret_cast<int (*)(void*, void*)>(fn)(e, s);
}
static int cu_event_sync_call(void* fn, void* e) {
    return reinterpret_cast<int (*)(void*)>(fn)(e);
}
static int cu_event_elapsed_call(void* fn, float* ms, void* a, void* b) {
    return reinterpret_cast<int (*)(float*, void*, void*)>(fn)(ms, a, b);
}
static int cu_launch_call(
    void* fn, void* f,
    unsigned gx, unsigned gy, unsigned gz,
    unsigned bx, unsigned by, unsigned bz,
    unsigned shared, void* s, void** params, void** extra) {
    using Fn = int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    return reinterpret_cast<Fn>(fn)(f, gx, gy, gz, bx, by, bz, shared, s, params, extra);
}

#endif

static constexpr char saxpy_ptx[] = R"(
.version 7.8
.target sm_89
.address_size 64

.visible .entry saxpy(
    .param .u64 x, .param .u64 y, .param .f32 alpha, .param .u32 count
) {
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u32 %r0, [count];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p, %r4, %r0;
    @%p bra done;

    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.f32 %f0, [alpha];
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f3, %f0, %f1, %f2;
    st.global.f32 [%rd4], %f3;
done:
    ret;
}
)";

static constexpr char gemm_ptx[] = R"(
.version 7.8
.target sm_89
.address_size 64

.visible .entry gemm(
    .param .u64 a, .param .u64 b, .param .u64 c,
    .param .u32 rows, .param .u32 cols, .param .u32 depth
) {
    .reg .pred %p;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<3>;

    ld.param.u32 %r0, [rows];
    ld.param.u32 %r1, [cols];
    ld.param.u32 %r2, [depth];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p, %r6, %r1;
    @%p bra done;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %ntid.y;
    mov.u32 %r9, %tid.y;
    mad.lo.u32 %r10, %r7, %r8, %r9;
    setp.ge.u32 %p, %r10, %r0;
    @%p bra done;

    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [c];
    mul.lo.u32 %r11, %r10, %r2;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r12, 0;
dot:
    setp.ge.u32 %p, %r12, %r2;
    @%p bra store;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd4, %rd4, 4;
    add.u64 %rd6, %rd6, %rd7;
    add.u32 %r12, %r12, 1;
    bra dot;
store:
    mad.lo.u32 %r13, %r10, %r1, %r6;
    mul.wide.u32 %rd8, %r13, 4;
    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f0;
done:
    ret;
}
)";

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void fail(const char* what, int code = 1) {
    std::fprintf(stderr, "FAIL: %s (code %d)\n", what, code);
    std::exit(2);
}

static void check_cu(int rc, const char* what) {
    if (rc != 0) fail(what, rc);
}

static void bench_cpu_matmul() {
    constexpr std::size_t N = 256;
    std::vector<float> a(N * N), b(N * N), c(N * N);
    for (std::size_t i = 0; i < N * N; ++i) {
        a[i] = float((i * 17 + 3) % 29) * 0.01f;
        b[i] = float((i * 31 + 7) % 23) * 0.01f;
    }
    auto run_once = [&]() {
        std::fill(c.begin(), c.end(), 0.0f);
        for (std::size_t i = 0; i < N; ++i) {
            float* ci = c.data() + i * N;
            const float* ai = a.data() + i * N;
            for (std::size_t k = 0; k < N; ++k) {
                float aik = ai[k];
                const float* bk = b.data() + k * N;
                for (std::size_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
            }
        }
    };
    run_once(); // warmup
    double times[7];
    for (int s = 0; s < 7; ++s) {
        auto t0 = Clock::now();
        run_once();
        times[s] = elapsed_ms(t0);
    }
    std::sort(times, times + 7);
    double sum = 0.0;
    for (float v : c) sum += double(v);
    std::printf("CPU_MATMUL_MS=%.6f CPU_CHECKSUM=%.6f\n", times[3], sum / double(N * N));
}

static void bench_win64_ffi() {
    // Narrow 8/16-bit integer return check (upper bits poisoned to 0x1234ff80 by ffi_bench.dll)
    int v_i8 = static_cast<int>(ffi_ret_i8());
    int v_u16 = static_cast<int>(ffi_ret_u16());
    std::printf("NARROW_I8=%d NARROW_U16=%d\n", v_i8, v_u16);

    constexpr std::uint64_t iters = 20000000ull;

    // Direct DLL import scalar call
    std::uint64_t acc_dir = 0;
    auto t0 = Clock::now();
    for (std::uint64_t i = 0; i < iters; ++i) acc_dir = ffi_add_u64(acc_dir, i);
    double dir_ns = (elapsed_ms(t0) * 1e6) / double(iters);

    // Dynamic GetProcAddress scalar call
    void* dll = load_dll_local(u"ffi_bench.dll");
    if (!dll) fail("load ffi_bench.dll");
    void* sym = get_sym(dll, "ffi_add_u64");
    if (!sym) fail("GetProcAddress ffi_add_u64");

    std::uint64_t acc_dyn = 0;
    t0 = Clock::now();
    for (std::uint64_t i = 0; i < iters; ++i) acc_dyn = dyn_add_u64(sym, acc_dyn, i);
    double dyn_ns = (elapsed_ms(t0) * 1e6) / double(iters);
    unload_dll(dll);

    if (acc_dir != acc_dyn) fail("scalar DLL checksum mismatch");
    std::printf("FFI_DIRECT_NS=%.6f FFI_DYNAMIC_NS=%.6f FFI_SCALAR_SUM=%llu\n",
                dir_ns, dyn_ns, static_cast<unsigned long long>(acc_dir));

#if BENCH_STRUCT_FFI
    Float2 f2{0.0f, 1.0f};
    Float2 f2_step{0.25f, 0.5f};
    t0 = Clock::now();
    for (std::uint64_t i = 0; i < iters; ++i) f2 = ffi_add_float2(f2, f2_step);
    double f2_ns = (elapsed_ms(t0) * 1e6) / double(iters);

    Dim3 d3{0u, 1u, 2u};
    Dim3 d3_step{1u, 2u, 3u};
    t0 = Clock::now();
    for (std::uint64_t i = 0; i < iters; ++i) d3 = ffi_add_dim3(d3, d3_step);
    double d3_ns = (elapsed_ms(t0) * 1e6) / double(iters);

    if (d3.x != static_cast<std::uint32_t>(iters)) fail("Dim3 checksum mismatch");
    std::printf("FFI_FLOAT2_NS=%.6f FFI_DIM3_NS=%.6f FFI_STRUCT_CHECK=%.1f,%u\n",
                f2_ns, d3_ns, double(f2.x), d3.x);
#endif
}

static void bench_cuda_gpu() {
    void* nvcuda = load_dll_sys32(u"nvcuda.dll");
    if (!nvcuda) fail("load nvcuda.dll");
    auto req = [&](const char* name) -> void* {
        void* p = get_sym(nvcuda, name);
        if (!p) fail(name);
        return p;
    };
    void* f_init = req("cuInit");
    void* f_dev_get = req("cuDeviceGet");
    void* f_pctx_ret = req("cuDevicePrimaryCtxRetain");
    void* f_pctx_rel = req("cuDevicePrimaryCtxRelease_v2");
    void* f_ctx_set = req("cuCtxSetCurrent");
    void* f_mod_load = req("cuModuleLoadData");
    void* f_mod_unload = req("cuModuleUnload");
    void* f_mod_fn = req("cuModuleGetFunction");
    void* f_alloc = req("cuMemAlloc_v2");
    void* f_free = req("cuMemFree_v2");
    void* f_htod = req("cuMemcpyHtoD_v2");
    void* f_dtoh = req("cuMemcpyDtoH_v2");
    void* f_s_create = req("cuStreamCreate");
    void* f_s_destroy = req("cuStreamDestroy_v2");
    void* f_s_sync = req("cuStreamSynchronize");
    void* f_e_create = req("cuEventCreate");
    void* f_e_destroy = req("cuEventDestroy_v2");
    void* f_e_record = req("cuEventRecord");
    void* f_e_sync = req("cuEventSynchronize");
    void* f_e_elapsed = req("cuEventElapsedTime");
    void* f_launch = req("cuLaunchKernel");

    check_cu(cu_init_call(f_init, 0), "cuInit");
    int dev = 0;
    check_cu(cu_dev_get_call(f_dev_get, &dev, 0), "cuDeviceGet");
    void* ctx = nullptr;
    check_cu(cu_pctx_retain_call(f_pctx_ret, &ctx, dev), "cuDevicePrimaryCtxRetain");
    check_cu(cu_ctx_set_call(f_ctx_set, ctx), "cuCtxSetCurrent");

    void* mod_saxpy = nullptr;
    void* mod_gemm = nullptr;
    void* fn_saxpy = nullptr;
    void* fn_gemm = nullptr;
    check_cu(cu_mod_load_call(f_mod_load, &mod_saxpy, saxpy_ptx), "cuModuleLoadData saxpy");
    check_cu(cu_mod_load_call(f_mod_load, &mod_gemm, gemm_ptx), "cuModuleLoadData gemm");
    check_cu(cu_mod_fn_call(f_mod_fn, &fn_saxpy, mod_saxpy, "saxpy"), "cuModuleGetFunction saxpy");
    check_cu(cu_mod_fn_call(f_mod_fn, &fn_gemm, mod_gemm, "gemm"), "cuModuleGetFunction gemm");

    void* q = nullptr;
    void* ev_a = nullptr;
    void* ev_b = nullptr;
    check_cu(cu_stream_create_call(f_s_create, &q, 0), "cuStreamCreate");
    check_cu(cu_event_create_call(f_e_create, &ev_a, 0), "cuEventCreate a");
    check_cu(cu_event_create_call(f_e_create, &ev_b, 0), "cuEventCreate b");

    constexpr int samples = 11;
    constexpr int iters = 20;

    // 1) SAXPY: 16,777,216 floats (192 MiB total read+write traffic per launch)
    {
        unsigned n = 1u << 24;
        std::size_t bytes = std::size_t(n) * sizeof(float);
        std::vector<float> h(n, 1.0f);
        std::uint64_t dx = 0, dy = 0;
        check_cu(cu_mem_alloc_call(f_alloc, &dx, bytes), "cuMemAlloc dx");
        check_cu(cu_mem_alloc_call(f_alloc, &dy, bytes), "cuMemAlloc dy");
        check_cu(cu_htod_call(f_htod, dx, h.data(), bytes), "HtoD dx");
        check_cu(cu_htod_call(f_htod, dy, h.data(), bytes), "HtoD dy");

        float alpha = 0.5f;
        void* params[4] = {&dx, &dy, &alpha, &n};

        // >= 400 ms continuous GPU warmup to settle WDDM P5 -> P0 clocks
        int warm_launches = 0;
        auto tw = Clock::now();
        do {
            for (int j = 0; j < 20; ++j) {
                check_cu(cu_launch_call(f_launch, fn_saxpy, n / 256, 1, 1, 256, 1, 1, 0, q, params, nullptr), "saxpy warm");
                ++warm_launches;
            }
            check_cu(cu_stream_sync_call(f_s_sync, q), "saxpy warm sync");
        } while (elapsed_ms(tw) < 400.0);

        float gpu_ms[samples];
        double sub_us[samples];
        for (int s = 0; s < samples; ++s) {
            check_cu(cu_event_record_call(f_e_record, ev_a, q), "ev_a");
            auto ts = Clock::now();
            for (int j = 0; j < iters; ++j) {
                check_cu(cu_launch_call(f_launch, fn_saxpy, n / 256, 1, 1, 256, 1, 1, 0, q, params, nullptr), "saxpy");
            }
            sub_us[s] = (elapsed_ms(ts) * 1000.0) / double(iters);
            check_cu(cu_event_record_call(f_e_record, ev_b, q), "ev_b");
            check_cu(cu_event_sync_call(f_e_sync, ev_b), "ev_b sync");
            float dt = 0.0f;
            check_cu(cu_event_elapsed_call(f_e_elapsed, &dt, ev_a, ev_b), "elapsed");
            gpu_ms[s] = dt / float(iters);
        }
        check_cu(cu_dtoh_call(f_dtoh, h.data(), dy, bytes), "DtoH dy");
        float expected = 1.0f + float(warm_launches + samples * iters) * 0.5f;
        for (float v : h) {
            if (std::fabs(v - expected) > 1e-3f) fail("SAXPY validation failed");
        }
        std::sort(gpu_ms, gpu_ms + samples);
        std::sort(sub_us, sub_us + samples);
        double gbps = (12.0 * double(n)) / (double(gpu_ms[samples / 2]) * 1e6);
        std::printf("GPU_SAXPY_GBPS=%.4f GPU_SAXPY_SUBMIT_US=%.4f\n", gbps, sub_us[samples / 2]);

        cu_mem_free_call(f_free, dx);
        cu_mem_free_call(f_free, dy);
    }

    // 2) GEMM: 511 x 513 x 257
    {
        unsigned m = 511, n = 513, k = 257;
        std::vector<float> host(std::size_t(m) * n, 1.0f);
        std::uint64_t da = 0, db = 0, dc = 0;
        check_cu(cu_mem_alloc_call(f_alloc, &da, std::size_t(m) * k * sizeof(float)), "cuMemAlloc da");
        check_cu(cu_mem_alloc_call(f_alloc, &db, std::size_t(k) * n * sizeof(float)), "cuMemAlloc db");
        check_cu(cu_mem_alloc_call(f_alloc, &dc, std::size_t(m) * n * sizeof(float)), "cuMemAlloc dc");
        check_cu(cu_htod_call(f_htod, da, host.data(), std::size_t(m) * k * sizeof(float)), "HtoD da");
        check_cu(cu_htod_call(f_htod, db, host.data(), std::size_t(k) * n * sizeof(float)), "HtoD db");

        void* params[6] = {&da, &db, &dc, &m, &n, &k};
        unsigned gx = (n + 15) / 16, gy = (m + 15) / 16;

        for (int j = 0; j < 20; ++j)
            check_cu(cu_launch_call(f_launch, fn_gemm, gx, gy, 1, 16, 16, 1, 0, q, params, nullptr), "gemm warm");
        check_cu(cu_stream_sync_call(f_s_sync, q), "gemm warm sync");

        float gpu_ms[samples];
        double sub_us[samples];
        for (int s = 0; s < samples; ++s) {
            check_cu(cu_event_record_call(f_e_record, ev_a, q), "ev_a");
            auto ts = Clock::now();
            for (int j = 0; j < iters; ++j) {
                check_cu(cu_launch_call(f_launch, fn_gemm, gx, gy, 1, 16, 16, 1, 0, q, params, nullptr), "gemm");
            }
            sub_us[s] = (elapsed_ms(ts) * 1000.0) / double(iters);
            check_cu(cu_event_record_call(f_e_record, ev_b, q), "ev_b");
            check_cu(cu_event_sync_call(f_e_sync, ev_b), "ev_b sync");
            float dt = 0.0f;
            check_cu(cu_event_elapsed_call(f_e_elapsed, &dt, ev_a, ev_b), "elapsed");
            gpu_ms[s] = dt / float(iters);
        }
        check_cu(cu_dtoh_call(f_dtoh, host.data(), dc, host.size() * sizeof(float)), "DtoH dc");
        for (float v : host) {
            if (v != float(k)) fail("GEMM validation failed");
        }
        std::sort(gpu_ms, gpu_ms + samples);
        std::sort(sub_us, sub_us + samples);
        double gflops = (2.0 * double(m) * double(n) * double(k)) / (double(gpu_ms[samples / 2]) * 1e6);
        std::printf("GPU_GEMM_GFLOPS=%.4f GPU_GEMM_SUBMIT_US=%.4f\n", gflops, sub_us[samples / 2]);

        cu_mem_free_call(f_free, da);
        cu_mem_free_call(f_free, db);
        cu_mem_free_call(f_free, dc);
    }

    cu_event_destroy_call(f_e_destroy, ev_b);
    cu_event_destroy_call(f_e_destroy, ev_a);
    cu_stream_destroy_call(f_s_destroy, q);
    cu_mod_unload_call(f_mod_unload, mod_gemm);
    cu_mod_unload_call(f_mod_unload, mod_saxpy);
    cu_pctx_release_call(f_pctx_rel, dev);
    unload_dll(nvcuda);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--struct-only") == 0) {
        bench_win64_ffi();
        return 0;
    }
    bench_cpu_matmul();
    bench_win64_ffi();
    bench_cuda_gpu();
    return 0;
}
