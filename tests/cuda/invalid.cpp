// MIT License, see LICENSE
// Every variant must fail at compile time, before any driver can be loaded.
#include <ftlc/cuda_driver.hpp>
using namespace ftlc::cuda;

int main() {
    driver d;
    device dev(d);
    primary_context ctx(dev);
    auto guard = ctx.push();
    module mod(ctx, "unused");
    stream s(ctx);
#ifdef HOST_POINTER
    mod.get<float*>("f").launch({1}, {1}, 0, s, static_cast<float*>(nullptr));
#elif defined(WRONG_ARITY)
    mod.get<float>("f").launch({1}, {1}, 0, s);
#else
    mod.get<float>("f").launch({1}, {1}, 0, s, 1.0); // double, not float
#endif
}
