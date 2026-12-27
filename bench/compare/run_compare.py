#!/usr/bin/env python3
# MIT License, see LICENSE
"""Reproducible 4-way benchmark: MSVC vs MinGW-w64 GCC vs stock FTLC 0.4.25 vs patched FTLC."""

import argparse
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import time


def run(cmd, env=None, cwd=None, check=True):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p, dt_ms


def find_vcvars64():
    candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if os.path.isfile(vswhere):
        p = subprocess.run([vswhere, "-all", "-products", "*", "-property", "installationPath"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in p.stdout.splitlines():
            vc = os.path.join(line.strip(), "VC", "Auxiliary", "Build", "vcvars64.bat")
            if os.path.isfile(vc):
                return vc
    return None


def capture_msvc_env(vcvars):
    p = subprocess.run(f'cmd /d /s /c ""{vcvars}" >nul && set"',
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    env = os.environ.copy()
    for line in p.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    env["FTLC_NOCACHE"] = "1"
    return env


def stats_summary(vals):
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    if n < 2:
        q1 = q3 = med
    else:
        q1 = statistics.median(s[: n // 2])
        q3 = statistics.median(s[(n + 1) // 2 :])
    iqr = q3 - q1
    p10 = s[max(0, int(0.10 * (n - 1)))]
    p90 = s[min(n - 1, int(0.90 * (n - 1)))]
    return {"median": med, "iqr": iqr, "q1": q1, "q3": q3, "p10": p10, "p90": p90, "n": n, "raw": vals}


def parse_kv(text):
    out = {}
    for m in re.finditer(r"([A-Z0-9_]+)=([^\s]+)", text):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
        except ValueError:
            out[k] = v
    return out


def rotated_order(items, round_idx):
    n = len(items)
    rot = items[round_idx % n :] + items[: round_idx % n]
    return list(reversed(rot)) if (round_idx % 2 == 1) else rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default="build/seed/ftlc.exe")
    ap.add_argument("--patched", default="build/x64-windows/ftlc.exe")
    ap.add_argument("--gxx", default=shutil.which("g++") or r"C:\msys64\mingw64\bin\g++.exe")
    ap.add_argument("--vcvars", default=None)
    ap.add_argument("--rounds", type=int, default=21)
    ap.add_argument("--out", default="build/compare")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[2]
    here = pathlib.Path(__file__).resolve().parent
    out = (repo / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    stock = str((repo / args.stock).resolve())
    patched = str((repo / args.patched).resolve())
    gxx = args.gxx
    vcvars = args.vcvars or find_vcvars64()
    if not vcvars:
        sys.exit("Could not find vcvars64.bat for MSVC")
    msvc_env = capture_msvc_env(vcvars)
    base_env = os.environ.copy()
    base_env["FTLC_NOCACHE"] = "1"
    mingw_bin = str(pathlib.Path(gxx).resolve().parent)
    base_env["PATH"] = str(out) + os.pathsep + mingw_bin + os.pathsep + base_env.get("PATH", "")
    msvc_env["PATH"] = str(out) + os.pathsep + msvc_env.get("PATH", "")

    cl_exe = shutil.which("cl.exe", path=msvc_env["PATH"])
    lib_exe = shutil.which("lib.exe", path=msvc_env["PATH"])
    if not cl_exe or not lib_exe:
        sys.exit("Could not find cl.exe / lib.exe in MSVC environment")

    # 1. Build independent MinGW-w64 Win64 DLL + MSVC import library
    dll_path = out / "ffi_bench.dll"
    lib_path = out / "ffi_bench.lib"
    run([gxx, "-std=c++23", "-O3", "-march=x86-64", "-shared", "-static-libgcc", "-static-libstdc++",
         str(here / "ffi_bench.cpp"), str(here / "ffi_bench.def"),
         "-o", str(dll_path)], env=base_env)
    run([lib_exe, "/nologo", "/machine:x64",
         f"/def:{here / 'ffi_bench.def'}", f"/out:{lib_path}"], env=msvc_env)

    src = str(here / "compare.cpp")
    compilers = [
        {
            "id": "msvc_mt",
            "label": "MSVC 19.44 (/O2 /MT)",
            "env": msvc_env,
            "cmd": lambda exe, struct_ffi=0: [
                cl_exe, "/nologo", "/std:c++latest", "/EHsc", "/O2", "/MT",
                f"/DBENCH_STRUCT_FFI={struct_ffi}",
                f"/Fo{out / ('msvc_mt_' + str(struct_ffi) + '.obj')}",
                src, str(lib_path), f"/Fe:{exe}",
            ],
        },
        {
            "id": "gcc_static",
            "label": "GCC 14.2 (-O3 -static)",
            "env": base_env,
            "cmd": lambda exe, struct_ffi=0: [
                gxx, "-std=c++23", "-O3", "-march=x86-64", "-static",
                f"-DBENCH_STRUCT_FFI={struct_ffi}",
                src, str(dll_path), "-o", str(exe),
            ],
        },
        {
            "id": "ftlc_stock",
            "label": "Stock FTLC 0.4.25 (-O3)",
            "env": base_env,
            "cmd": lambda exe, struct_ffi=0: [
                stock, "--cache=off", "-std=c++23", "-O3", "-march=x86-64",
                f"-DBENCH_STRUCT_FFI={struct_ffi}",
                src, "-o", str(exe),
            ],
        },
        {
            "id": "ftlc_patched",
            "label": "Patched FTLC 0.4.25 (-O3)",
            "env": base_env,
            "cmd": lambda exe, struct_ffi=0: [
                patched, "--cache=off", "-std=c++23", "-O3", "-march=x86-64",
                f"-DBENCH_STRUCT_FFI={struct_ffi}",
                src, "-o", str(exe),
            ],
        },
    ]

    msvc_md = {
        "id": "msvc_md",
        "label": "MSVC 19.44 (/O2 /MD)",
        "env": msvc_env,
        "cmd": lambda exe: [
            cl_exe, "/nologo", "/std:c++latest", "/EHsc", "/O2", "/MD",
            "/DBENCH_STRUCT_FFI=0",
            f"/Fo{out / 'msvc_md.obj'}",
            src, str(lib_path), f"/Fe:{exe}",
        ],
    }

    # 2. Fresh uncached compile benchmark (2 warm-ups + N interleaved order-rotated rounds)
    compile_times = {c["id"]: [] for c in compilers}
    compile_times["msvc_md"] = []
    exe_sizes = {}

    all_compile = compilers + [msvc_md]
    for r in range(-2, args.rounds):
        for c in rotated_order(all_compile, max(0, r)):
            exe = out / f"cmp_{c['id']}.exe"
            if exe.exists():
                exe.unlink()
            cmd = c["cmd"](exe) if c["id"] == "msvc_md" else c["cmd"](exe, 0)
            _, dt = run(cmd, env=c["env"], cwd=out)
            if r >= 0:
                compile_times[c["id"]].append(dt)
                exe_sizes[c["id"]] = exe.stat().st_size

    # 3. Verify struct-by-value builds (MSVC, GCC, Patched FTLC pass; Stock FTLC compile error)
    stock_struct_p, _ = run(compilers[2]["cmd"](out / "struct_stock.exe", 1), env=base_env, cwd=out, check=False)
    if stock_struct_p.returncode == 0:
        raise RuntimeError("Expected Stock FTLC 0.4.25 to reject struct-by-value import!")
    struct_exes = {}
    for c in [compilers[0], compilers[1], compilers[3]]:
        exe = out / f"struct_{c['id']}.exe"
        run(c["cmd"](exe, 1), env=c["env"], cwd=out)
        struct_exes[c["id"]] = exe

    # 4. Runtime benchmarks (1 warm-up + N interleaved order-rotated outer process executions)
    metrics = {c["id"]: {k: [] for k in [
        "CPU_MATMUL_MS", "FFI_DIRECT_NS", "FFI_DYNAMIC_NS",
        "GPU_SAXPY_GBPS", "GPU_SAXPY_SUBMIT_US",
        "GPU_GEMM_GFLOPS", "GPU_GEMM_SUBMIT_US",
        "FFI_FLOAT2_NS", "FFI_DIM3_NS",
    ]} for c in compilers}
    narrow_results = {}
    cpu_checksums = set()

    for r in range(-1, args.rounds):
        for c in rotated_order(compilers, max(0, r)):
            exe = out / f"cmp_{c['id']}.exe"
            p, _ = run([str(exe)], env=c["env"], cwd=out)
            kv = parse_kv(p.stdout)
            if r >= 0:
                for k in ["CPU_MATMUL_MS", "FFI_DIRECT_NS", "FFI_DYNAMIC_NS",
                          "GPU_SAXPY_GBPS", "GPU_SAXPY_SUBMIT_US",
                          "GPU_GEMM_GFLOPS", "GPU_GEMM_SUBMIT_US"]:
                    metrics[c["id"]][k].append(kv[k])
                narrow_results[c["id"]] = (kv["NARROW_I8"], kv["NARROW_U16"])
                cpu_checksums.add(round(kv["CPU_CHECKSUM"], 4))
        # Struct-by-value runtime for the 3 compilers that support it
        for cid in rotated_order(["msvc_mt", "gcc_static", "ftlc_patched"], max(0, r)):
            p, _ = run([str(struct_exes[cid]), "--struct-only"], env=msvc_env if cid == "msvc_mt" else base_env, cwd=out)
            kv = parse_kv(p.stdout)
            if r >= 0:
                metrics[cid]["FFI_FLOAT2_NS"].append(kv["FFI_FLOAT2_NS"])
                metrics[cid]["FFI_DIM3_NS"].append(kv["FFI_DIM3_NS"])

    if len(cpu_checksums) != 1:
        raise RuntimeError(f"CPU matmul checksums diverged across compilers: {cpu_checksums}")

    summary = {
        "rounds": args.rounds,
        "cpu_checksum": next(iter(cpu_checksums)),
        "stock_struct_error": stock_struct_p.stderr.strip().splitlines()[0] if stock_struct_p.stderr.strip() else "compile error",
        "compile_ms": {k: stats_summary(v) for k, v in compile_times.items()},
        "exe_bytes": exe_sizes,
        "narrow": narrow_results,
        "runtime": {
            cid: {mk: stats_summary(mv) for mk, mv in mdict.items() if mv}
            for cid, mdict in metrics.items()
        },
    }
    json_path = out / "results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def fmt(d, decimals=2, unit=""):
        u = f" {unit}" if unit else ""
        return f"{d['median']:,.{decimals}f}{u} [{d['iqr']:,.{decimals}f}]"

    cids = ["msvc_mt", "gcc_static", "ftlc_stock", "ftlc_patched"]
    print(f"\n=== 4-Way Results (N = {args.rounds}, median [IQR]) ===")
    print(f"CPU checksum (identical across all 4): {summary['cpu_checksum']}")
    print(f"MSVC /MD dynamic CRT: {fmt(summary['compile_ms']['msvc_md'], 1, 'ms')}, {exe_sizes['msvc_md']/1024:.1f} KiB")
    print(f"Stock FTLC struct-by-value error: {summary['stock_struct_error']}\n")

    print("| Metric (`median [IQR]`, `N = " + str(args.rounds) + "`) | MSVC 19.44 (`/O2 /MT`) | GCC 14.2 (`-O3 -static`) | Stock FTLC 0.4.25 (`-O3`) | Patched FTLC 0.4.25 (`-O3`) |")
    print("|---|---:|---:|---:|---:|")
    print("| Fresh uncached compile | " + " | ".join(fmt(summary["compile_ms"][c], 1, "ms") for c in cids) + " |")
    print("| Standalone `.exe` size | " + " | ".join(f"{exe_sizes[c]/1024:.1f} KiB" for c in cids) + " |")
    print("| Host CPU 256^3 FP32 matmul | " + " | ".join(fmt(summary["runtime"][c]["CPU_MATMUL_MS"], 2, "ms") for c in cids) + " |")
    print("| Win64 DLL scalar call (direct / `GetProcAddress`) | " + " | ".join(
        f"{summary['runtime'][c]['FFI_DIRECT_NS']['median']:.2f} [{summary['runtime'][c]['FFI_DIRECT_NS']['iqr']:.2f}] / "
        f"{summary['runtime'][c]['FFI_DYNAMIC_NS']['median']:.2f} ns [{summary['runtime'][c]['FFI_DYNAMIC_NS']['iqr']:.2f}]"
        for c in cids) + " |")
    struct_cells = []
    for c in cids:
        if c == "ftlc_stock":
            struct_cells.append("compile error")
        else:
            f2 = summary["runtime"][c]["FFI_FLOAT2_NS"]
            d3 = summary["runtime"][c]["FFI_DIM3_NS"]
            struct_cells.append(f"{f2['median']:.2f} [{f2['iqr']:.2f}] / {d3['median']:.2f} ns [{d3['iqr']:.2f}]")
    print("| Win64 DLL struct-by-value (`Float2` 8B / `Dim3` 12B) | " + " | ".join(struct_cells) + " |")
    print("| Narrow `int8_t` / `uint16_t` return (`0x1234ff80`) | " + " | ".join(f"{narrow_results[c][0]} / {narrow_results[c][1]}" for c in cids) + " |")
    print("| RTX 4090 SAXPY (16.78M floats) | " + " | ".join(fmt(summary["runtime"][c]["GPU_SAXPY_GBPS"], 2, "GB/s") for c in cids) + " |")
    print("| RTX 4090 SAXPY host launch submit | " + " | ".join(fmt(summary["runtime"][c]["GPU_SAXPY_SUBMIT_US"], 2, "us") for c in cids) + " |")
    print("| RTX 4090 GEMM (511x513x257) | " + " | ".join(fmt(summary["runtime"][c]["GPU_GEMM_GFLOPS"], 2, "GFLOP/s") for c in cids) + " |")
    print("| RTX 4090 GEMM host launch submit | " + " | ".join(fmt(summary["runtime"][c]["GPU_GEMM_SUBMIT_US"], 2, "us") for c in cids) + " |")
    print("\nCompile p10-p90 ranges:")
    for c in cids + ["msvc_md"]:
        d = summary["compile_ms"][c]
        print(f"  {c}: {d['p10']:.1f}-{d['p90']:.1f} ms")
    print(f"\nSaved raw JSON to {json_path}")


if __name__ == "__main__":
    main()
