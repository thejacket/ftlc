// MIT License, see LICENSE
#include "../../examples/cuda/example.hpp"

__import("../../examples/cuda/ptx/saxpy.ptx");

using namespace demo;
static_assert(ptx_saxpy::arity == 4);

int main() {
    return with_gpu([](const primary_context& ctx) {
        module mod(ctx, ptx_saxpy::image, ptx_saxpy::bytes);
        auto saxpy = mod.get<device_ptr<float>, device_ptr<float>, float, unsigned>(ptx_saxpy::name);
        stream queue(ctx);
        device_buffer<float> x(ctx, 1), y(ctx, 1);
        float a = 3, b = 4;
        x.upload(&a, 1);
        y.upload(&b, 1);
        saxpy.launch({1}, {1}, 0, queue, x.data(), y.data(), 2.f, 1u);
        queue.synchronize();
        y.download(&b, 1);
        check(b == 10, "PTX plugin launch mismatch");
        std::printf("%s(%s) = %.0f\n", ptx_saxpy::name, ptx_saxpy::signature, b);
    });
}
