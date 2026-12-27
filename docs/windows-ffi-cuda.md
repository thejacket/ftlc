# Windows FFI and CUDA on x64

This fork extends FTLC's experimental Windows target. A native executable can call the NVIDIA driver in-process and load original PTX embedded in the executable. The examples require a compatible NVIDIA driver and GPU. They use PTX 7.8 targeting `sm_89` and have been tested on an RTX 4090. They need no CUDA SDK, SDK headers or import libraries.

## Build from source

Follow [the source bootstrap](build.md), starting with a locally source-built compiler or the stage 0 route. Keep source files LF throughout. After regenerating the host image and runtime memo, verify the Linux bootstrap with `cmp build/stage2 build/stage3`. For the Windows target, run these commands from the same x64 Linux or WSL checkout.

```sh
set -e
export FTLC_NOCACHE=1
flags="-std=c++23 -O3 -Wall -Wextra -Wno-unused-parameter"
defs="-DFTL_ARCH_X64 -DFTL_OS_WINDOWS"
gen=build/gen/x64-windows
mkdir -p "$gen" build/x64-windows
build/mkembed src "$gen" x64-windows
build/stage2 -std=c++23 -O3 $defs -Isrc -I"$gen" src/tools/mkimage.cpp -o build/mkimage-x64-windows
build/mkimage-x64-windows "$gen/libimage.bin" "$gen/libimage_embed.cpp"
build/stage2 $flags $defs -Isrc -I"$gen" src/unity.cpp -static -o build/cross-x64-windows
build/cross-x64-windows $flags $defs -Isrc -I"$gen" src/unity.cpp -o build/x64-windows/ftlc.exe
```

Optionally run `sh plugins/ptx/build.sh` after this build. It creates a separate provider-enabled Linux compiler, Windows cross compiler and native `build/x64-windows/ftlc-plugins.exe`. It leaves the default compiler and provider list unchanged. If using a separate WSL build directory, copy the Windows executables back under the Windows checkout's `build/x64-windows/`.

From PowerShell in the Windows checkout, the smallest driver check is the [probe](../examples/cuda/probe.cpp).

```powershell
$cc = ".\build\x64-windows\ftlc.exe"
& $cc --cache=off -std=c++23 -O3 -Iinclude examples/cuda/probe.cpp -o build/probe.exe
.\build\probe.exe
& $cc --cache=off -std=c++23 -O3 -Iinclude examples/cuda/saxpy.cpp -o build/saxpy.exe
.\build\saxpy.exe
```

Use explicit `.exe` output names with either compiler. Native FTLC adds the extension to undotted executable basenames. Compile and run separately. Use single-source invocations for `-c`, `-E` and `-fsyntax-only` on Windows. The normal link accepts multiple source files.

## Calling Windows code

Use leading GNU-scoped C++ attributes or `__attribute__((...))`. The host-name attributes are discoverable using `__has_attribute` and their namespace-qualified C and C++ equivalents on targets supporting host names. Check `__ftl_windows__` for the specific Windows ABI.

```cpp
#include <ftlc/win32_ffi.hpp>

extern "C" {
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetCurrentProcessId")]]
unsigned process_id();
[[gnu::import_module("*")]] unsigned invoke_id(void* address);
}

int main() {
    ftlc::win32::library kernel(u"kernel32.dll");
    void* addr = kernel.find("GetCurrentProcessId");
    return !addr || invoke_id(addr) != process_id();
}
```

- A literal module gives a load-time import. `"*"` consumes a data pointer or pointer-width integer as a runtime target. Check that the address is valid and keep the module alive. The target parameter is excluded from Windows argument numbering.
- FTLC uses LP64. Use `std::uint32_t` for DWORD, `std::int32_t` for BOOL, opaque data pointers for handles and `char16_t` with `u"..."` for Windows wide strings. FTLC's `long` and `wchar_t` are eight and four bytes respectively.
- FTLC function pointers are internal IDs. Pass a real callback address obtained via `ftlc::win32::exported_callback("name")` for a function carrying `[[gnu::export_name("name")]]`. Keep callback boundaries nonthrowing. Use explicit fixed prototypes. The generated PE does not provide Windows exception unwind metadata.
- By-value **imports** accept plain, complete nonempty C-layout structs with fixed-width scalar members, arrays and nested records. Check sizes, alignment and offsets against the external declaration. Unions, bit fields, packed records, alignments over 16, bases and nontrivial C++ types are outside this subset. Struct exports are unsupported. For [Microsoft x64 calling conventions](https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention?view=msvc-170), sizes 1, 2, 4 and 8 use integer bits. Other parameters use private aligned copies and other results use a hidden first pointer. This bridge does not change ordinary FTLC calls.

## Driver API and ownership

[The header](../include/ftlc/cuda_driver.hpp) uses `LoadLibraryExW` with the System32 search flag by default. It resolves the exact versioned exports listed in [the symbol inventory](../include/ftlc/detail/cuda_symbols.inc). Missing driver or device returns exit 77 in the examples. Define `FTLC_CUDA_DIRECT` consistently across all translation units for load-time CUDA imports. Direct mode requires the driver and referenced exports at process startup. A missing DLL can prevent entry to `main`.

Construct `driver`, `device` and `primary_context` in that order. Keep the guard returned by `ctx.push()` alive on the same thread while operating on that context. Unwind nested guards in reverse order. Resource owners keep their context and the driver library alive, and kernels keep the module alive. No owner resets the device. Call `stream::synchronize()` before reading results or destroying resources used by pending work. Cleanup is nonthrowing. Check errors at submission and synchronization by catching `const ftlc::cuda::error&`. The error carries a code, message and availability flag. PTX load errors include the driver JIT log when supplied.

See [SAXPY](../examples/cuda/saxpy.cpp) for the full program. FTLC supports `#embed` in C++23 mode. Include the terminator explicitly for [the module loader](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html).

```cpp
static constexpr unsigned char image[] = {
#embed "ptx/saxpy.ptx" suffix(, 0) if_empty(0)
};
module mod(ctx, image);
auto fn = mod.get<device_ptr<float>, device_ptr<float>, float, unsigned>("saxpy");
stream queue(ctx);
if (n) fn.launch({(n+255)/256}, {256}, 0, queue, dx.data(), dy.data(), 1.25f, n);
queue.synchronize();
```

The template argument list is the developer's declaration of the PTX entry. `launch` checks that exact argument count and types at compile time. It passes pointers to local scalar values and 64-bit device addresses as [CUDA kernel parameters](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html). PTX `.u64` can represent either an integer or a pointer. Verify the declaration against the PTX. Raw host pointers are rejected. The loader rejects empty, unterminated and embedded-NUL PTX.

Additional examples cover [rectangular GEMM](../examples/cuda/gemm.cpp), [shared-memory reduction](../examples/cuda/reduce.cpp) and [two nonblocking streams with pinned host buffers](../examples/cuda/streams.cpp). Keep host buffers alive through asynchronous transfers.

## Optional PTX provider

With the provider-enabled compiler, `__import("kernel.ptx");` generates a descriptor `ptx_<entry>` per entry. Its `name`, `arity`, `signature`, `image` and `bytes` refer to one shared NUL-terminated source image. It accepts simple identifiers with scalar `.u8/.s8` through `.u64/.s64` and `.f32/.f64` parameters. It rejects duplicate names, arrays and unsupported qualifiers. The driver validates instructions when the executable loads the module. See [the provider example](../plugins/ptx/example.cpp).

## Verification

Run the test drivers using Windows Python 3.9 or later. They use only the standard library. The ABI test builds its own independent DLL from source with MinGW-w64. Override `--mingw` if the compiler lives elsewhere.

```powershell
python tests/windows-ffi/run.py
python tests/cuda/run.py --plugin build/x64-windows/ftlc-plugins.exe --bench --require-gpu
```

Pass `--cross /absolute/WSL/path/to/build/cross-x64-windows` to either script to build the same programs with both compilers and execute the resulting PEs on Windows. Omit `--plugin` to run the core suite without the optional provider. Omit `--require-gpu` to allow exit 77 on systems without CUDA. To verify the negative Linux probes, use `build/stage2 -std=c23 -DEXPECT=0 tests/windows-ffi/probes.c -o build/probes` in WSL.

The [benchmark](../bench/cuda/bench.cpp) validates every output before reporting results. It separates driver startup, module loading, transfers and host submission time from warmed CUDA event timings. Each GPU sample averages 20 operations, with 11 samples after warmup. The two-stream test measures end-to-end wall time for one pair of transfers and launches per sample. Host optimization levels apply to the C++ program. The NVIDIA driver JIT compiles the embedded PTX.

## Four-way benchmark: MSVC 2022 vs. GCC 14.2 vs. stock FTLC 0.4.25 vs. patched FTLC

Reproducible via `python bench/compare/run_compare.py` (using [bench/compare/compare.cpp](../bench/compare/compare.cpp) and [bench/compare/ffi_bench.cpp](../bench/compare/ffi_bench.cpp)). Measured on Windows 11 x64 with an **NVIDIA GeForce RTX 4090** (24 GiB GDDR6X, `sm_89`, Windows Driver `621.01`, CUDA Driver API `13050`), comparing four compilers at baseline `x86-64` (SSE2) ISA on the same portable C++23 host + Win64 DLL FFI + CUDA Driver API + PTX 7.8 workload:
1. **MSVC 2022 19.44.35221** (`cl.exe /nologo /std:c++latest /EHsc /O2 /MT` standalone static CRT, plus `/O2 /MD` dynamic CRT)
2. **MinGW-w64 GCC 14.2.0** (`g++.exe -std=c++23 -O3 -march=x86-64 -static`)
3. **Stock FTLC 0.4.25** (unmodified commit `9100b97`, `ftlc.exe --cache=off -std=c++23 -O3 -march=x86-64`)
4. **Patched FTLC 0.4.25** (this `feat/windows-ffi-cuda` branch, `ftlc.exe --cache=off -std=c++23 -O3 -march=x86-64`)

All timings report **`median [IQR]`** (`IQR = Q3 - Q1`) across **`N = 21` interleaved, cyclic-order-rotated runs** after warm-up (`20,000,000` DLL calls per run; `>= 400 ms` GPU P0 clock-lock warm-up + `11 CUDA event samples x 20 launches` per run; identical CPU matmul checksum `3.9422` across all four compilers):

### Performance, compile time and binary size (`median [IQR]`, `N = 21`)

| Metric | MSVC 19.44 (`/O2 /MT`) | GCC 14.2 (`-O3 -static`) | Stock FTLC `0.4.25` (`-O3`) | Patched FTLC `0.4.25` (`-O3`) |
|---|---:|---:|---:|---:|
| Fresh uncached compile (standalone `.exe`) | `1,121.6 ms [97.8]` | `1,527.2 ms [157.8]` | `35.5 ms [3.6]` | `35.3 ms [6.2]` |
| Fresh uncached compile (`p10-p90` range) | `1,078.8-1,227.8 ms` | `1,419.4-1,605.5 ms` | `32.5-40.6 ms` | `32.2-40.3 ms` |
| Fresh uncached compile (dynamic CRT `/MD`) | `1,195.1 ms [71.2]` | — | — | — |
| Standalone `.exe` size *(dynamic CRT in parens)* | `164.5 KiB` *(`28.5 KiB` + DLLs)* | `454.5 KiB` | `74.0 KiB` | `74.0 KiB` |
| Host C++23 CPU `256^3` FP32 matmul | `0.90 ms [0.03]` | `0.81 ms [0.02]` | `1.24 ms [0.02]` | `1.24 ms [0.03]` |
| Win64 DLL scalar call (direct import) | `0.93 ns [0.02]` | `0.93 ns [0.01]` | `2.25 ns [0.06]` | `2.24 ns [0.08]` |
| Win64 DLL scalar call (`GetProcAddress`) | `0.94 ns [0.02]` | `0.93 ns [0.02]` | `2.41 ns [0.06]` | `2.43 ns [0.06]` |
| Win64 DLL struct-by-value (`Float2` 8B / `Dim3` 12B) | `7.11 [0.11]` / `3.54 ns [0.08]` | `3.61 [0.10]` / `6.67 ns [0.09]` | *compile error* | `8.10 [0.10]` / `5.87 ns [0.12]` |
| RTX 4090 SAXPY (`16,777,216` floats) | `929.82 GB/s [0.44]` (`3.53 us`) | `929.59 GB/s [0.44]` (`3.65 us`) | `929.59 GB/s [0.56]` (`3.56 us`) | `929.81 GB/s [0.33]` (`3.54 us`) |
| RTX 4090 GEMM (`511x513x257`) | `4,177.25 GFLOP/s [6.62]` (`3.46 us`) | `4,171.46 GFLOP/s [7.03]` (`3.48 us`) | `4,177.25 GFLOP/s [6.62]` (`3.48 us`) | `4,171.05 GFLOP/s [11.57]` (`3.50 us`) |

### Correctness and FFI capability comparison

| Edge case / capability test | MSVC 19.44 (`/O2`) | GCC 14.2 (`-O3`) | Stock FTLC `0.4.25` (without fix) | Patched FTLC `0.4.25` (with fix) |
|---|---|---|---|---|
| Narrow `int8_t` / `uint16_t` DLL return & callback (`0x1234ff80` dirty upper bits) | Pass (`-128` / `65408`) | Pass (`-128` / `65408`) | Fail — wrong code (`305463168` / `305463168`) | Pass (`-128` / `65408`) |
| Plain Win64 C structs by value (`1/2/4/8`B + `12`B `Dim3` + `16`B `CUuuid`) | Pass | Pass | Fail — compile error (*"must be numbers or pointers"*) | Pass |
| `__has_attribute(import_module)` / `__has_cpp_attribute` | N/A (`__declspec`) | N/A (`__declspec`) | Fail (evaluates to `0`) | Pass (`1` on Win/macOS/WASI, `0` on Linux) |
| Assembly `jmp` (`CallRel32Off`) to imported DLL function | Pass | Pass | Fail (skips thunk, `text_pos == -1`, runtime `0xC0000005`) | Pass |
| Malformed 0-arg `import_module("*")` | N/A | N/A | Fail (compiles with `mov rax, rdi; call rax`, runtime `0xC0000005`) | Pass (clean diagnostic) |
| Native `-x c++ name.exe -o name` overwrite guard | N/A | Pass | Fail (overwrites input `.exe`) | Pass (diagnosed cleanly) |
| Multibyte UTF-8 Windows path (`łódź tests/x.c` vs `łódź tests/x.c/`) | Pass | Pass | Fail (UTF-8 indexed by UTF-16 length) | Pass |
