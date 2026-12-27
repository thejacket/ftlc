"""Build, inspect and execute the CUDA examples on Windows. No SDK or package installs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CALLER_CWD = Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "tests/windows-ffi"))
from pe import imports

OUT = Path("build/cuda")
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(FTLC_NOCACHE="1", FTLC_VERIFY_IR="1")
parser = argparse.ArgumentParser()
parser.add_argument("--compiler", type=Path, default=Path("build/x64-windows/ftlc.exe"))
parser.add_argument("--plugin", type=Path, help="provider-enabled native compiler")
parser.add_argument("--cross", help="absolute WSL path to cross-x64-windows")
parser.add_argument("--require-gpu", action="store_true", help="fail instead of skipping without a driver/device")
parser.add_argument("--bench", action="store_true", help="also run checked CUDA event benchmarks")
args = parser.parse_args()


def resolve_cli_path(p: Path) -> str:
    if p.is_absolute():
        return str(p)
    from_caller = CALLER_CWD / p
    if from_caller.exists():
        return str(from_caller.resolve())
    return str((ROOT / p).resolve())


native = [resolve_cli_path(args.compiler)]


def run(cmd, failure=None, allow_skip=False):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    output = p.stdout.decode("utf-8", "replace")
    if failure:
        if p.returncode != 1 or failure not in output:
            raise RuntimeError(f"expected {failure} from {cmd}\n{output}")
    elif allow_skip and p.returncode == 77 and not args.require_gpu:
        print("SKIP CUDA unavailable", output)
        sys.exit(77)
    elif p.returncode:
        raise RuntimeError(f"{cmd} returned {p.returncode}\n{output}")
    return output


def compile_source(cmd, path, tag, flags=(), failure=None):
    target = OUT / (tag + ".exe")
    run(cmd + ["-std=c++23", "-Iinclude", *flags, str(path).replace("\\", "/"), "-o", target.as_posix()], failure)
    return target


for case, diagnostic in [("WRONG_TYPE", "argument count or type mismatch"),
                         ("WRONG_ARITY", "argument count or type mismatch"),
                         ("HOST_POINTER", "fixed-width scalar values or device_ptr")]:
    compile_source(native, "tests/cuda/invalid.cpp", "invalid", ["-D" + case], diagnostic)
print("CUDA launch diagnostics OK")

if args.plugin:
    plugin = [resolve_cli_path(args.plugin)]
    run([compile_source(plugin, "tests/cuda/ptx.cpp", "entries")])
    src = OUT / "invalid-ptx.cpp"
    src.write_bytes(b'__import("invalid.ptx");\nint main() { return 0; }\n')
    for bad, diagnostic in [
        (".entry a(.param .u32 x[2]) {}", "after scalar PTX parameter"),
        (".entry a(.param .align 4 .b8 x[4]) {}", "unsupported PTX parameter type"),
        (".entry a() {} .entry a() {}", "duplicate PTX entry"),
        (".entry a(.param .f32 x, .param .f64 x) {}", "duplicate PTX parameter"),
        (".entry a(.param .f32 x", "after scalar PTX parameter"),
        (".entry a() {", "unterminated PTX body"),
        ("/*", "unterminated PTX comment"),
        ("// .entry fake() {}", "no .entry"),
    ]:
        (OUT / "invalid.ptx").write_bytes(bad.encode())
        compile_source(plugin, src, "invalid", failure=diagnostic)
    print("PTX provider interface and diagnostics OK")

compilers = [("native", native)]
if args.cross:
    compilers.append(("cross", ["wsl.exe", "--", "env", "FTLC_NOCACHE=1", "FTLC_VERIFY_IR=1", args.cross]))
for label, cmd in compilers:
    for opt in ("-O0", "-O3"):
        for direct in (False, True):
            mode = "direct" if direct else "dynamic"
            flags = [opt] + (["-DFTLC_CUDA_DIRECT"] if direct else [])
            prefix = f"{label}{opt}-{mode}"
            programs = ["examples/cuda/" + p for p in ("probe", "saxpy", "gemm", "reduce", "streams")]
            programs.append("tests/cuda/checks")
            if args.bench and label == "native" and not direct:
                programs.append("bench/cuda/bench")
            for program in programs:
                exe = compile_source(cmd, program + ".cpp", prefix + "-" + Path(program).name, flags)
                libs = imports(exe)
                if ("nvcuda.dll" in libs) != direct:
                    raise RuntimeError(f"wrong CUDA import mode in {exe}")
                if direct and program.endswith("saxpy") and "cuLaunchKernel" not in libs["nvcuda.dll"]:
                    raise RuntimeError("missing direct cuLaunchKernel")
                output = run([exe], allow_skip=not direct and program.endswith("probe"))
                print(prefix, program, output.strip(), flush=True)
        if args.plugin and label == "native":
            exe = compile_source(plugin, "plugins/ptx/example.cpp", "provider" + opt, [opt])
            print("PTX provider", opt, run([exe]).strip())
