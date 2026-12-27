// MIT License, see LICENSE
#pragma once

#include <ftlc/cuda_driver.hpp>
#include <cstdio>
#include <vector>

namespace demo {
using namespace ftlc::cuda;

inline void check(bool ok, const char* message) {
    if (!ok) throw error{-1, message};
}

template<class Run> int with_gpu(Run run) {
    try {
        driver cuda;
        if (!cuda.count()) return 77;
        device dev(cuda);
        std::printf("%s, sm_%d, driver %d\n", dev.name().c_str(), dev.capability(), cuda.version());
        check(dev.capability() >= 89, "These examples require sm_89 or newer");
        primary_context ctx(dev);
        auto current = ctx.push();
        run(ctx);
        return 0;
    } catch (const error& e) {
        std::fprintf(stderr, "%s\n", e.message.c_str());
        return e.unavailable ? 77 : 1;
    }
}
}
