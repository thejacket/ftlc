// MIT License, see LICENSE
#include "../../examples/cuda/example.hpp"
#include <algorithm>
#include <chrono>

using namespace demo;
using timer = std::chrono::steady_clock;
using ptr = device_ptr<float>;
constexpr int warmups = 5, samples = 11, iterations = 20;
static constexpr unsigned char saxpy_image[] = {
#embed "../../examples/cuda/ptx/saxpy.ptx" suffix(, 0) if_empty(0)
};
static constexpr unsigned char gemm_image[] = {
#embed "../../examples/cuda/ptx/gemm.ptx" suffix(, 0) if_empty(0)
};
static constexpr unsigned char sum_image[] = {
#embed "../../examples/cuda/ptx/reduce.ptx" suffix(, 0) if_empty(0)
};

static double ms(timer::time_point start) {
    return std::chrono::duration<double, std::milli>(timer::now() - start).count();
}

// Report the pipeline time per operation on a CUDA stream and the wall time to submit it.
// The former includes any queue starvation. Neither includes allocation or module loading.
template<class Submit>
static float measure(const primary_context& ctx, const stream& queue, const char* label, Submit submit) {
    event begin(ctx), end(ctx);
    for (int i = 0; i < warmups; ++i) submit();
    queue.synchronize();
    float gpu[samples];
    double cpu[samples];
    for (int i = 0; i < samples; ++i) {
        begin.record(queue);
        auto start = timer::now();
        for (int j = 0; j < iterations; ++j) submit();
        cpu[i] = ms(start) / iterations;
        end.record(queue);
        end.synchronize();
        gpu[i] = begin.elapsed_ms(end) / iterations;
    }
    std::sort(gpu, gpu + samples);
    std::sort(cpu, cpu + samples);
    std::printf("%s GPU median %.4f ms (p10 %.4f p90 %.4f), submit %.2f us\n",
                label, gpu[5], gpu[1], gpu[9], 1000 * cpu[5]);
    return gpu[5];
}

static void saxpy_bench(const primary_context& ctx) {
    constexpr unsigned n = 1u << 24;
    auto start = timer::now();
    auto fn = module(ctx, saxpy_image).get<ptr, ptr, float, unsigned>("saxpy");
    double load = ms(start);
    stream queue(ctx);
    std::vector<float> h(n, 1.f);
    start = timer::now();
    device_buffer<float> x(ctx, n), y(ctx, n);
    double allocation = ms(start);
    start = timer::now();
    x.upload(h.data(), n);
    y.upload(h.data(), n);
    queue.synchronize();
    double upload = ms(start);
    float elapsed = measure(ctx, queue, "SAXPY", [&] {
        fn.launch({n/256}, {256}, 0, queue, x.data(), y.data(), 0.5f, n);
    });
    start = timer::now();
    y.download(h.data(), n);
    double download = ms(start);
    for (float v : h) check(v == 1 + (warmups + samples*iterations) * 0.5f, "SAXPY validation failed");
    std::printf("  %u elements, %.2f effective GB/s, module+lookup %.2f ms, allocation %.2f ms, H2D %.2f ms, D2H %.2f ms\n",
                n, 12. * n / (elapsed * 1e6), load, allocation, upload, download);
}

static void gemm_bench(const primary_context& ctx) {
    constexpr unsigned m = 511, n = 513, k = 257;
    auto fn = module(ctx, gemm_image).get<ptr, ptr, ptr, unsigned, unsigned, unsigned>("gemm");
    stream queue(ctx);
    std::vector<float> host(m*n, 1.f);
    device_buffer<float> a(ctx, m*k), b(ctx, k*n), c(ctx, m*n);
    a.upload(host.data(), m*k);
    b.upload(host.data(), k*n);
    float elapsed = measure(ctx, queue, "GEMM", [&] {
        fn.launch({(n+15)/16, (m+15)/16}, {16,16}, 0, queue, a.data(), b.data(), c.data(), m, n, k);
    });
    c.download(host.data(), host.size());
    for (float v : host) check(v == float(k), "GEMM validation failed");
    std::printf("  %ux%ux%u, %.2f GFLOP/s\n", m, n, k, 2. * m * n * k / (elapsed * 1e6));
}

static void reduce_bench(const primary_context& ctx) {
    constexpr unsigned n = 1u << 22;
    auto fn = module(ctx, sum_image).get<ptr, ptr, unsigned>("reduce_sum");
    stream queue(ctx);
    std::vector<float> h(n, 1.f);
    device_buffer<float> x(ctx, n), a(ctx, n/256), b(ctx, n/65536);
    x.upload(h.data(), n);
    measure(ctx, queue, "Reduction (three launches)", [&] {
        fn.launch({n/256}, {256}, 0, queue, x.data(), a.data(), n);
        fn.launch({n/65536}, {256}, 0, queue, a.data(), b.data(), n/256);
        fn.launch({1}, {256}, 0, queue, b.data(), a.data(), n/65536);
    });
    float total;
    a.download(&total, 1);
    check(total == float(n), "reduction validation failed");
}

static void streams_bench(const primary_context& ctx) {
    constexpr unsigned n = 1u << 21;
    auto fn = module(ctx, saxpy_image).get<ptr, ptr, float, unsigned>("saxpy");
    pinned_buffer<float> x(ctx, n), y(ctx, n), a(ctx, n), b(ctx, n);
    std::fill_n(x.data(), n, 1.f);
    std::fill_n(y.data(), n, 3.f);
    device_buffer<float> x1(ctx, n), x2(ctx, n), y1(ctx, n), y2(ctx, n);
    stream q1(ctx, true), q2(ctx, true);
    auto enqueue = [&](device_buffer<float>& dx, device_buffer<float>& dy, pinned_buffer<float>& out,
                       const stream& q, float alpha) {
        dx.upload_async(x, n, q);
        dy.upload_async(y, n, q);
        fn.launch({n/256}, {256}, 0, q, dx.data(), dy.data(), alpha, n);
        dy.download_async(out, n, q);
    };
    double wall[samples];
    for (int i = -warmups; i < samples; ++i) {
        auto start = timer::now();
        enqueue(x1, y1, a, q1, 2.f);
        enqueue(x2, y2, b, q2, 4.f);
        q1.synchronize();
        q2.synchronize();
        if (i >= 0) wall[i] = ms(start);
    }
    for (unsigned i = 0; i < n; ++i)
        check(a.data()[i] == 5 && b.data()[i] == 7, "stream validation failed");
    std::sort(wall, wall + samples);
    std::printf("Two streams (2 x %u elements, H2D + SAXPY + D2H) wall median %.3f ms\n", n, wall[5]);
}

int main() {
    auto start = timer::now();
    return with_gpu([&](const primary_context& ctx) {
        std::printf("Driver and context setup %.2f ms, %d warmups, %d samples x %d iterations\n",
                    ms(start), warmups, samples, iterations);
        saxpy_bench(ctx);
        gemm_bench(ctx);
        reduce_bench(ctx);
        streams_bench(ctx);
    });
}
