// MIT License, see LICENSE
// Standalone Win64 C-ABI test DLL built with MinGW-w64 g++ -O3 -march=x86-64 -shared.
#include <cstdint>

struct Float2 {
    float x;
    float y;
};

struct Dim3 {
    std::uint32_t x;
    std::uint32_t y;
    std::uint32_t z;
};

extern "C" {

__attribute__((noinline)) std::uint64_t ffi_add_u64(std::uint64_t a, std::uint64_t b) {
    return a + b + 1u;
}

__attribute__((noinline)) Float2 ffi_add_float2(Float2 a, Float2 b) {
    return {a.x + b.x, a.y + b.y};
}

__attribute__((noinline)) Dim3 ffi_add_dim3(Dim3 a, Dim3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

}

// Under the Win64 ABI, bits above AL/AX in EAX are unspecified for 8/16-bit returns.
// Emit valid Win64 stubs that intentionally leave 0x1234ff80 in EAX (low byte -128, low u16 65408).
__asm__(
    ".text\n"
    ".globl ffi_ret_i8\n"
    "ffi_ret_i8:\n"
    "  movl $0x1234ff80, %eax\n"
    "  ret\n"
    ".globl ffi_ret_u16\n"
    "ffi_ret_u16:\n"
    "  movl $0x1234ff80, %eax\n"
    "  ret\n"
);
