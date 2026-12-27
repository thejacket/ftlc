// MIT License, see LICENSE
#include "example.hpp"
#include <cmath>

using namespace demo;
static constexpr unsigned char image[] = {
#embed "ptx/saxpy.ptx" suffix(, 0) if_empty(0)
};
static_assert(sizeof(image) > 1 && image[sizeof(image)-1] == 0);

int main() {
    return with_gpu([](const primary_context& ctx) {
        module mod(ctx, image);
        auto saxpy = mod.get<device_ptr<float>, device_ptr<float>, float, unsigned>("saxpy");
        stream queue(ctx);
        constexpr float alpha = 1.25f;
        for (unsigned n : {0u, 1u, 255u, 256u, 257u, 1048579u}) {
            device_buffer<float> dx(ctx, n), dy(ctx, n);
            std::vector<float> x(n), y(n), result(n);
            for (unsigned i = 0; i < n; ++i) {
                x[i] = float(int(i % 251) - 125) / 32;
                y[i] = float(int(i % 127) - 63) / 16;
            }
            dx.upload(x.data(), n);
            dy.upload(y.data(), n);
            if (n) saxpy.launch({(n+255)/256}, {256}, 0, queue, dx.data(), dy.data(), alpha, n);
            queue.synchronize();
            dy.download(result.data(), n);
            float max_err = 0;
            for (unsigned i = 0; i < n; ++i) {
                float err = std::fabs(result[i] - (alpha * x[i] + y[i]));
                check(err <= 1e-6f, "SAXPY mismatch");
                if (err > max_err) max_err = err;
            }
            std::printf("SAXPY n=%u max_err=%.8f\n", n, max_err);
        }
    });
}
