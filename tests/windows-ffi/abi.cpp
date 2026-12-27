// MIT License, see LICENSE
#include <ftlc/win32_ffi.hpp>
#include <cstdio>
#include "records.hpp"

#if !__has_attribute(import_name) || !__has_attribute(__import_module__) || !__has_attribute(export_name)
#error missing GNU host attributes
#endif
static_assert(__has_cpp_attribute(gnu::import_module) && __has_cpp_attribute(__clang__::export_name));

#define DLL(name) [[gnu::import_module("ftlc_abi.dll"), gnu::import_name(name)]]
#define DYNAMIC [[gnu::import_module("*")]]
#define CHECK(v) do { if (!(v)) { std::printf("FAIL at %d: %s\n", __LINE__, #v); return 1; } } while (0)
extern "C" {
DLL("poison") signed char as_i8();
DLL("poison") unsigned char as_u8();
DLL("poison") short as_i16();
DLL("poison") unsigned short as_u16();
DYNAMIC signed char dyn_i8(void*);
DYNAMIC unsigned short dyn_u16(std::uintptr_t);
DLL("mixed") double test_mixed(MIXED_PARAMS);
DYNAMIC double dyn_mixed(void*, MIXED_PARAMS);
DLL("floats") float test_floats(float, float, float, float, float, float, float, float, float, float);
DLL("doubles") double test_doubles(double, double, double, double, double, double, double, double, double);
DLL("bump_byte") Byte bump_byte(Byte);
DLL("bump_half") Half bump_half(Half);
DLL("color") Color color(Color);
DLL("pair_sum") Float2 pair_sum(Float2, float, double, int, float);
DYNAMIC Float2 dyn_pair(void*, Float2, float, double, int, float);
DLL("grid") Dim3 grid(Dim3, float, double, int, float);
DYNAMIC Dim3 dyn_grid(void*, Dim3, float, double, int, float);
DLL("uuid") Uuid uuid(Uuid, Uuid);
DLL("inspect_copies") unsigned inspect_copies(Dim3, Uuid, unsigned, double, Uuid);
DLL("nested") Nested nested(Nested);
DLL("bump_Three") Three bump_Three(Three);
DLL("bump_Five") Five bump_Five(Five);
DLL("bump_Six") Six bump_Six(Six);
DLL("bump_Seven") Seven bump_Seven(Seven);
DLL("on_thread") unsigned on_thread(void*, void*);
[[__clang__::import_module("KERNEL32.dll"), gnu::import_name("GetCurrentProcessId")]]
unsigned asm_only_pid();
unsigned jump_pid();

[[gnu::export_name("mixed_cb")]] double callback(MIXED_PARAMS) { return MIXED_SUM; }
[[gnu::export_name("narrow_cb")]]
int promote(signed char a, unsigned char b, short c, unsigned short d,
            signed char e, unsigned char f, short g, unsigned short h) {
    return a == -128 && b == 128 && c == -128 && d == 65408 &&
           e == -128 && f == 128 && g == -128 && h == 65408 ? 123 : 0;
}
}

double other_unit();
using namespace ftlc::win32;
static void* lookup(const char* name) { return proc_address(module_handle(u"ftlc_abi.dll"), name); }
static int one() { return 1; }
static int two() { return 2; }
static int three() { return 3; }
static int four() { return 4; }
DLL("poison") int raw_poison();
static int (*const table[])() = {raw_poison, one, two, three, four};
static volatile int selected = 0;
static volatile int initialized = 19;
static volatile int bss[99];
static thread_local int tls = 7;

int main() {
    CHECK(jump_pid() != 0);
    CHECK(table[selected]() == 0x1234ff80);
    CHECK(initialized + bss[selected] + tls == 26);
    CHECK(as_i8() == -128 && as_u8() == 128 && as_i16() == -128 && as_u16() == 65408);
    void* dirty = lookup("poison");
    CHECK(dirty && dyn_i8(dirty) == -128 && dyn_u16(reinterpret_cast<std::uintptr_t>(dirty)) == 65408);
    CHECK(test_mixed(MIXED_ARGS) == 1496. && other_unit() == 1496.);
    CHECK(lookup("mixed") && dyn_mixed(lookup("mixed"), MIXED_ARGS) == 1496.);
    CHECK(test_floats(1,2,3,4,5,6,7,8,9,10) == 385.f);
    CHECK(test_doubles(1,2,3,4,5,6,7,8,9) == 285.);
    struct Guard { unsigned char left; Byte value; unsigned char right; };
    Guard guard{11, {3}, 13};
    guard.value = bump_byte(guard.value);
    CHECK(guard.left == 11 && guard.value.x == 4 && guard.right == 13);
    CHECK(bump_half(Half{50000}).x == 50001);
    Color c = color(Color{1, 2, 3, 4});
    CHECK(c.r == 4 && c.g == 3 && c.b == 2 && c.a == 1);
    Float2 p{1.5f, 2.f};
    Float2 r = pair_sum(p, 3, 4, 5, 6);
    CHECK(r.x == 9.5f && r.y == 12.f);
    CHECK(lookup("pair_sum"));
    r = dyn_pair(lookup("pair_sum"), p, 3, 4, 5, 6);
    CHECK(r.x == 9.5f && r.y == 12.f);
    Dim3 d{1, 2, 3};
    Dim3 q = grid(d, 4, 5, 6, 7);
    CHECK(d.x == 1 && q.x == 5 && q.y == 7 && q.z == 16);
    CHECK(lookup("grid"));
    q = dyn_grid(lookup("grid"), d, 4, 5, 6, 7);
    CHECK(d.z == 3 && q.x == 5 && q.y == 7 && q.z == 16);
    Uuid a{}, b{};
    for (int i = 0; i < 16; ++i) a.bytes[i] = i, b.bytes[i] = i + 17;
    Uuid out = uuid(a, b);
    CHECK(inspect_copies(d, a, 31, 2.5, a) == 105 && d.x == 1 && a.bytes[0] == 0);
    for (int i = 0; i < 16; ++i) CHECK(a.bytes[i] == i && out.bytes[i] == (i ^ (32-i)));
    Nested n{d, c};
    CHECK(nested(n).dim.y == 5 && n.dim.y == 2);
    CHECK(bump_Three(Three{}).bytes[2] == 1);
    CHECK(bump_Five(Five{}).bytes[4] == 1);
    CHECK(bump_Six(Six{}).bytes[5] == 1);
    CHECK(bump_Seven(Seven{}).bytes[6] == 1);
    void* m = exported_callback("mixed_cb");
    void* s = exported_callback("narrow_cb");
    CHECK(m && s && on_thread(m, s) == 0);
    std::puts("Win64 ABI OK");
}
