// MIT License, see LICENSE
#pragma once

#if !defined(__FTLC__) || !defined(__ftl_windows__)
#error "win32_ffi.hpp requires FTLC targeting x64-windows"
#endif

#include <cstdint>
#include <utility>

// Use UTF-16 literals and fixed-width Win32 integers. FTLC's Windows target is LP64.
namespace ftlc::win32 {
static_assert(sizeof(char16_t) == 2 && sizeof(void*) == 8);

extern "C" {
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("LoadLibraryExW")]]
void* load_library_ex(const char16_t* name, void* file, std::uint32_t flags);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetModuleHandleW")]]
void* module_handle(const char16_t* name);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetProcAddress")]]
void* proc_address(void* module, const char* name);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("FreeLibrary")]]
std::int32_t free_library(void* module);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetLastError")]]
std::uint32_t last_error();
}

inline void* exported_callback(const char* name) {
    return proc_address(module_handle(nullptr), name);
}

class library {
    void* handle_ = nullptr;

public:
    static constexpr std::uint32_t search_system32 = 0x800;
    library() = default;
    explicit library(const char16_t* name, std::uint32_t flags = search_system32)
        : handle_(load_library_ex(name, nullptr, flags)) {}
    library(const library&) = delete;
    library& operator=(const library&) = delete;
    library(library&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    library& operator=(library&& other) noexcept {
        if (this != &other) {
            if (handle_) free_library(handle_);
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ~library() {
        if (handle_) free_library(handle_);
    }
    explicit operator bool() const noexcept { return handle_ != nullptr; }
    // Call the returned address through an import_module("*") prototype.
    void* find(const char* name) const { return handle_ ? proc_address(handle_, name) : nullptr; }
};
}
