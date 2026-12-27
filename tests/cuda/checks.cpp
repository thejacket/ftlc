// MIT License, see LICENSE
#include "../../examples/cuda/example.hpp"
#include <cstring>

using namespace demo;
static constexpr char empty_kernel[] =
    ".version 7.8\n.target sm_89\n.address_size 64\n.visible .entry noop() { ret; }\n";

template<class F> void expect_error(F fn, const char* text) {
    try {
        fn();
    } catch (const error& e) {
        check(e.message.find(text) != std::string::npos, "incorrect CUDA diagnostic");
        return;
    }
    throw error{-1, std::string("missing diagnostic for ") + text};
}

static_assert(!std::is_copy_constructible_v<device_buffer<int>>);
static_assert(!std::is_copy_constructible_v<stream>);
static_assert(!std::is_copy_constructible_v<module>);

int main() {
    try {
#ifndef FTLC_CUDA_DIRECT
        try {
            driver missing(u"ftlc-no-such-driver-940e.dll");
            check(false, "missing driver was accepted");
        } catch (const error& e) {
            check(e.unavailable && e.code == 126, "missing driver must be distinguishable");
        }
        expect_error([] { driver wrong(u"kernel32.dll"); }, "missing CUDA export cuInit");
#endif
        driver d;
        if (!d.count()) return 77;
        device dev(d);
        CUcontext previous = d.current();
        primary_context ctx(dev);
        {
            auto guard = ctx.push();
            check(d.current() == ctx.handle(), "primary context missing");
            {
                auto nested = ctx.push();
                auto moved = std::move(nested);
                check(d.current() == ctx.handle(), "nested push failed");
            }
            check(d.current() == ctx.handle(), "nested pop failed");
            expect_error([&] { module m(ctx, ""); }, "nonempty");
            expect_error([&] { module m(ctx, "A\0B"); }, "embedded NUL");
            expect_error([&] { module m(ctx, "abc", 3); }, "NUL-terminated");
            try {
                module m(ctx, ".version 7.8\n.target sm_89\n.visible .entry bad() { invalid; }\n");
                check(false, "invalid PTX was accepted");
            } catch (const error& e) {
                check(e.code != 0 && e.message.find("cuModuleLoadDataEx") != std::string::npos &&
                      e.message.find('\n') != std::string::npos, "missing PTX JIT log");
            }
            module good(ctx, empty_kernel);
            expect_error([&] { good.get<>("missing"); }, "cuModuleGetFunction");
            // Keep a kernel alive after its original module owner goes out of scope.
            auto noop = module(ctx, empty_kernel).get<>("noop");
            stream first(ctx);
            stream s(std::move(first));
            expect_error([&] { first.synchronize(); }, "moved-from");
            noop.launch({1}, {1}, 0, s);
            s.synchronize();
            expect_error([&] { noop.launch({0}, {1}, 0, s); }, "nonzero");
            device_buffer<int> src(ctx, 3);
            int numbers[] = {7, 11, 13};
            src.upload(numbers, 3);
            device_buffer<int> dst(ctx, 1);
            dst = std::move(src);
            check(src.size() == 0 && dst.size() == 3, "buffer move failed");
            expect_error([&] { src.upload(numbers, 1); }, "moved-from");
            int out[3] = {};
            dst.download(out, 3);
            check(std::memcmp(numbers, out, sizeof out) == 0, "buffer contents changed");
            expect_error([&] { dst.upload(numbers, 4); }, "device buffer too small");
            expect_error([&] { device_buffer<int> overflow(ctx, std::size_t(-1)); }, "overflow");
            pinned_buffer<int> tiny(ctx, 1);
            expect_error([&] { dst.download_async(tiny, 3, s); }, "pinned buffer too small");
        }
        check(d.current() == previous, "context was not restored");
        if (previous != ctx.handle())
            expect_error([&] { stream s(ctx); }, "not current");
        std::puts("CUDA errors, JIT diagnostics, context and ownership OK");
        return 0;
    } catch (const error& e) {
        std::fprintf(stderr, "%s\n", e.message.c_str());
        return e.unavailable ? 77 : 1;
    }
}
