// MIT License, see LICENSE
#include "example.hpp"
#include <cmath>

using namespace demo;
static constexpr unsigned char image[] = {
#embed "ptx/gemm.ptx" suffix(, 0) if_empty(0)
};

int main() {
    return with_gpu([](const primary_context& ctx) {
        constexpr unsigned m = 127, n = 113, k = 61;
        std::vector<float> a(m*k), b(k*n), c(m*n);
        for (unsigned i = 0; i < a.size(); ++i) a[i] = float(int(i % 17) - 8) / 8;
        for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 23) - 11) / 8;
        device_buffer<float> da(ctx, m*k), db(ctx, k*n), dc(ctx, m*n);
        da.upload(a.data(), a.size());
        db.upload(b.data(), b.size());
        module mod(ctx, image);
        using ptr = device_ptr<float>;
        auto gemm = mod.get<ptr, ptr, ptr, unsigned, unsigned, unsigned>("gemm");
        stream queue(ctx);
        gemm.launch({(n+15)/16, (m+15)/16}, {16, 16}, 0, queue, da.data(), db.data(), dc.data(), m, n, k);
        queue.synchronize();
        dc.download(c.data(), c.size());
        double max_err = 0;
        for (unsigned i = 0; i < m; ++i) {
            for (unsigned j = 0; j < n; ++j) {
                double ref = 0;
                for (unsigned t = 0; t < k; ++t) ref += double(a[i*k+t]) * b[t*n+j];
                double err = std::fabs(c[i*n+j] - ref);
                check(err <= 1e-5, "GEMM mismatch");
                if (err > max_err) max_err = err;
            }
        }
        std::printf("GEMM %ux%ux%u max_err=%.8f\n", m, n, k, max_err);
    });
}
