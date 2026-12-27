// MIT License, see LICENSE
#include <ftlc/cuda_driver.hpp>
#include <cstdio>

int main() {
    using namespace ftlc::cuda;
    try {
        driver cuda;
        int n = cuda.count();
        std::printf("CUDA driver %d, devices %d\n", cuda.version(), n);
        for (int i = 0; i < n; ++i) {
            device dev(cuda, i);
            primary_context ctx(dev);
            auto guard = ctx.push();
            std::printf("%d: %s, sm_%d, %.2f GiB\n", i, dev.name().c_str(), dev.capability(),
                        double(dev.memory()) / 1073741824.);
        }
        return n ? 0 : 77;
    } catch (const error& e) {
        std::fprintf(stderr, "%s\n", e.message.c_str());
        return e.unavailable ? 77 : 1;
    }
}
