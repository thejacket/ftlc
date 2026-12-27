#!/bin/sh
# Build optional provider-enabled compilers alongside a source bootstrap on x86-64 Linux.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build/ptx build/x64-windows
printf '#include "ptx/ptx.cpp"\n' > build/ptx/ftlc_plugins.inc
flags="-std=c++23 -O3 -DFTLC_PLUGINS -Isrc -Ibuild/ptx -Iplugins"
win="-DFTL_ARCH_X64 -DFTL_OS_WINDOWS -Ibuild/gen/x64-windows"
build/stage2 $flags -Ibuild/gen src/unity.cpp -static -o build/ftlc-plugins
build/stage2 $flags $win src/unity.cpp -static -o build/ptx/cross-x64-windows
build/ptx/cross-x64-windows $flags $win src/unity.cpp -o build/x64-windows/ftlc-plugins.exe
