// MIT License, see LICENSE
#include "example.hpp"

using namespace demo;
static constexpr unsigned char image[] = {
#embed "ptx/saxpy.ptx" suffix(, 0) if_empty(0)
};

struct batch {
    static constexpr unsigned n = 524291;
    pinned_buffer<float> x, y;
    device_buffer<float> dx, dy;
    stream queue;

    explicit batch(const primary_context& ctx)
        : x(ctx, n), y(ctx, n), dx(ctx, n), dy(ctx, n), queue(ctx, true) {}

    void enqueue(const kernel<device_ptr<float>, device_ptr<float>, float, unsigned>& saxpy, float a) {
        for (unsigned i = 0; i < n; ++i) {
            x.data()[i] = float(i % 101);
            y.data()[i] = float(i % 79);
        }
        dx.upload_async(x, n, queue);
        dy.upload_async(y, n, queue);
        saxpy.launch({(n+255)/256}, {256}, 0, queue, dx.data(), dy.data(), a, n);
        dy.download_async(y, n, queue);
    }
    void verify(float a) {
        queue.synchronize();
        for (unsigned i = 0; i < n; ++i)
            check(y.data()[i] == a * x.data()[i] + float(i % 79), "asynchronous SAXPY mismatch");
    }
};

int main() {
    return with_gpu([](const primary_context& ctx) {
        module mod(ctx, image);
        auto saxpy = mod.get<device_ptr<float>, device_ptr<float>, float, unsigned>("saxpy");
        batch a(ctx), b(ctx);
        a.enqueue(saxpy, 2.f);
        b.enqueue(saxpy, -3.f);
        a.verify(2.f);
        b.verify(-3.f);
        std::puts("Two streams and pinned transfers OK");
    });
}
