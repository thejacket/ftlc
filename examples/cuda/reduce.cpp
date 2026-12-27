// MIT License, see LICENSE
#include "example.hpp"

using namespace demo;
static constexpr unsigned char image[] = {
#embed "ptx/reduce.ptx" suffix(, 0) if_empty(0)
};

int main() {
    return with_gpu([](const primary_context& ctx) {
        module mod(ctx, image);
        auto reduce = mod.get<device_ptr<float>, device_ptr<float>, unsigned>("reduce_sum");
        stream queue(ctx);
        constexpr unsigned n = 1048579;
        std::vector<float> x(n);
        double ref = 0;
        for (unsigned i = 0; i < n; ++i) ref += x[i] = float(int(i % 19) - 8);
        device_buffer<float> a(ctx, n), b(ctx, (n+255)/256);
        a.upload(x.data(), n);
        unsigned left = n;
        while (left > 1) {
            unsigned blocks = (left+255)/256;
            reduce.launch({blocks}, {256}, 0, queue, a.data(), b.data(), left);
            std::swap(a, b);
            left = blocks;
        }
        queue.synchronize();
        float result = 0;
        a.download(&result, 1);
        check(result == ref, "reduction mismatch");
        std::printf("Reduction n=%u sum=%.0f CPU=%.0f\n", n, result, ref);
    });
}
