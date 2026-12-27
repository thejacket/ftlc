// MIT License, see LICENSE
// Compile independently with x86_64-w64-mingw32-g++. No FTLC headers or thunks.
#include <windows.h>
#include <cstdint>
#include "records.hpp"

#define API extern "C" __declspec(dllexport) __attribute__((noinline))

API unsigned poison() { return 0x1234ff80u; }
API double mixed(MIXED_PARAMS) { return MIXED_SUM; }
API float floats(float a, float b, float c, float d, float e, float f, float g, float h, float i, float j) {
    return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j;
}
API double doubles(double a, double b, double c, double d, double e, double f, double g, double h, double i) {
    return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i;
}
API Byte bump_byte(Byte a) { ++a.x; return a; }
API Half bump_half(Half a) { ++a.x; return a; }
API Color color(Color a) { return {a.a, a.b, a.g, a.r}; }
API Float2 pair_sum(Float2 a, float x, double y, int z, float w) {
    return {a.x + x + z, a.y + float(y) + w};
}

// Observe the actual incoming address, including any misalignment, before mutating the copy.
__attribute__((noinline)) static bool aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15) == 0;
}
API Dim3 grid(Dim3 d, float x, double y, int z, float w) {
    if (!aligned(&d)) return {};
    d.x += unsigned(x);
    d.y += unsigned(y);
    d.z += z + unsigned(w);
    return d;
}
API Uuid uuid(Uuid a, Uuid b) {
    if (!aligned(&a) || !aligned(&b) || &a == &b) return {};
    for (int i = 0; i < 16; ++i) a.bytes[i] ^= b.bytes[15-i];
    return a;
}
// A C++ compiler can rematerialize by-value records in its own frame. Observe the actual
// Win64 pointer slots directly for the alignment and aliasing test (including slot 5).
API unsigned inspect_copies(Dim3* d, Uuid* a, unsigned marker, double scale, Uuid* b) {
    if (!aligned(d) || !aligned(a) || !aligned(b) || a == b || marker != 31 || scale != 2.5) return 0;
    d->x += 7;
    a->bytes[0] = 97;
    return d->x + a->bytes[0] + b->bytes[0];
}
API Nested nested(Nested a) {
    a.dim.y += a.color.g;
    return a;
}
#define ODD(T) API T bump_##T(T a) { if (!aligned(&a)) return {}; ++a.bytes[sizeof(T)-1]; return a; }
ODD(Three)
ODD(Five)
ODD(Six)
ODD(Seven)

using Mixed = double (*)(MIXED_PARAMS);
using Narrow = int (*)(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
struct Callbacks { Mixed mixed; Narrow narrow; };
static DWORD WINAPI run_callbacks(void* p) {
    auto* f = static_cast<Callbacks*>(p);
    constexpr unsigned v = 0x1234ff80;
    if (f->mixed(MIXED_ARGS) != 1496.) return 1;
    return f->narrow(v, v, v, v, v, v, v, v) == 123 ? 0 : 2;
}
API unsigned on_thread(void* mixed_cb, void* narrow_cb) {
    Callbacks cb{reinterpret_cast<Mixed>(mixed_cb), reinterpret_cast<Narrow>(narrow_cb)};
    HANDLE h = CreateThread(nullptr, 0, run_callbacks, &cb, 0, nullptr);
    if (!h) return 3;
    DWORD result = 4;
    if (WaitForSingleObject(h, INFINITE) == WAIT_OBJECT_0) GetExitCodeThread(h, &result);
    CloseHandle(h);
    return result;
}
