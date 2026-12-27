"""Run from Windows with Python 3.9+. Optional --cross compares WSL-built PEs."""
import argparse
import os
from pathlib import Path
import subprocess
from pe import imports

ROOT = Path(__file__).resolve().parents[2]
CALLER_CWD = Path.cwd()
os.chdir(ROOT)
HERE = Path("tests/windows-ffi")
OUT = Path("build/windows-ffi")
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(FTLC_NOCACHE="1", FTLC_VERIFY_IR="1")
parser = argparse.ArgumentParser()
parser.add_argument("--compiler", default="build/x64-windows/ftlc.exe")
parser.add_argument("--mingw", default=r"C:\msys64\mingw64\bin\g++.exe")
parser.add_argument("--cross", help="absolute WSL path to cross-x64-windows")
args = parser.parse_args()


def resolve_cli_path(raw: str) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    from_caller = CALLER_CWD / p
    if from_caller.exists():
        return str(from_caller.resolve())
    return str((ROOT / p).resolve())


args.compiler = resolve_cli_path(args.compiler)
args.mingw = resolve_cli_path(args.mingw)
os.environ["PATH"] = str(Path(args.mingw).parent) + os.pathsep + os.environ["PATH"]


def run(cmd, failure=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    output = p.stdout.decode("utf-8", "replace")
    if failure:
        assert p.returncode == 1 and failure in output, (cmd, p.returncode, output)
    elif p.returncode:
        raise RuntimeError(f"{cmd} returned {p.returncode}\n{output}")
    return output


run([args.mingw, "-std=c++17", "-shared", "-O2", "-Wall", "-Wextra", "-static-libgcc",
     "-static-libstdc++", HERE / "fixture.cpp", "-o", OUT / "ftlc_abi.dll"])
sources = [(HERE / name).as_posix() for name in ("abi.cpp", "other.cpp", "jump.s")]
compilers = [("native", [args.compiler])]
if args.cross:
    compilers.append(("cross", ["wsl.exe", "--", "env", "FTLC_NOCACHE=1", "FTLC_VERIFY_IR=1", args.cross]))
for label, cmd in compilers:
    c = OUT / f"probes-{label}.exe"
    run(cmd + ["-std=c23", "-DEXPECT=1", "tests/windows-ffi/probes.c", "-o", c.as_posix()])
    run([c])
    for opt in ("-O0", "-O3"):
        rec = OUT / f"records-{label}{opt}.exe"
        run(cmd + ["-std=c23", opt, "tests/windows-ffi/records.c", "-o", rec.as_posix()])
        run([rec])
        exe = OUT / f"abi-{label}{opt}.exe"
        run(cmd + ["-std=c++23", opt, "-Iinclude", *sources, "-o", exe.as_posix()])
        libs = imports(exe)
        assert "GetCurrentProcessId" in libs["KERNEL32.dll"]
        assert {"poison", "grid", "mixed", "bump_byte"} <= set(libs["ftlc_abi.dll"])
        print(label, opt, run([exe]).strip(), "PE OK")

negative = [
    ('[[gnu::import_module("*")]] int unused(); int f(){return 0;}', 'requires a data pointer'),
    ('struct R{int a;}; [[gnu::import_module("*")]] R dyn(); int f(){return dyn().a;}', 'requires a data pointer'),
    ('[[gnu::import_name]] int f();', 'expects one string literal'),
    ('__attribute__((import_name(123))) int f();', 'expects one string literal'),
    ('[[gnu::import_name("a","b")]] int f();', 'expects one string literal'),
    ('[[gnu::import_name(L"foo")]] int f();', 'expects one string literal'),
    ('[[gnu::import_module("")]] int f();', 'nonempty name'),
    ('[[gnu::export_name("")]] int f();', 'nonempty name'),
    (r'[[gnu::import_name("abc\0def")]] int f();', 'embedded NUL'),
    ('[[gnu::import_name("a"),gnu::import_name("b")]] int f();', "conflicting 'import_name'"),
    ('[[gnu::import_module("a")]] int f(); [[gnu::import_module("b")]] int f();', "conflicting 'import_module'"),
    ('[[gnu::export_name("e")]] int f(){return 1;} [[gnu::export_name("e")]] int g(){return 2;}',
     'duplicate export_name'),
]
for decl, value in [("", ""), ("float", "1.f"), ("int", "1"), ("S", "S{}"), ("void (*)()", "nullptr")]:
    negative.append(('struct S{int a;}; [[gnu::import_module("*")]] int dyn(' + decl +
                     '); int f(){return dyn(' + value + ');}', 'requires a data pointer'))
for record in ("union S{int x; float y;};", "struct S{int b:3;};", "struct S{};",
               "struct __attribute__((packed)) S{int x;};", "struct alignas(32) S{int x;};",
               "struct B{int x;}; struct S:B{int y;};", "struct S{int x; ~S(){}};",
               "struct S{void (*p)();};", "struct S{int x; S():x(1){}};",
               "struct T{int x:1;}; struct S{T x[2];};"):
    negative.append((record + ' [[gnu::import_module("x")]] int bad(S); int f(){return bad(S{});}',
                     'plain, unpacked C structs'))
src = OUT / "invalid.cpp"
for decl, error in negative:
    src.write_bytes((decl + "\nint main(){return f();}\n").encode())
    run([args.compiler, src, "-o", OUT / "invalid.exe"], error)
src = OUT / "invalid.c"
src.write_bytes(b'struct S {unsigned x; unsigned : 4;}; [[gnu::import_module("x")]] int bad(struct S);\n'
                b'int main(void) { struct S s = {1}; return bad(s); }\n')
run([args.compiler, src, "-o", OUT / "invalid.exe"], "plain, unpacked C structs")
print(len(negative)+1, "invalid programs diagnosed")

# Exercise the native suffix guard only on a disposable source file.
disposable = OUT / "identity.exe"
source = b"int main(){return 0;}\n"
disposable.write_bytes(source)
run([args.compiler, "-x", "c++", disposable, "-o", disposable.with_suffix("")], "same as output")
assert disposable.read_bytes() == source
unicode_dir = OUT / "łódź tests"
unicode_dir.mkdir(exist_ok=True)
# Three multibyte characters and a three-byte basename used to make x.c look like a directory.
(unicode_dir / "x.c").write_bytes(
    b'#include <sys/stat.h>\n#include <errno.h>\nint main(int n, char** a) { struct stat s;\n'
    b' return n!=3 || stat(a[1], &s) || stat(a[2], &s)!=-1 || errno!=ENOTDIR; }\n')
run([args.compiler, unicode_dir / "x.c", "-o", unicode_dir / "result"])
run([unicode_dir / "result.exe", unicode_dir.as_posix() + "/.", (unicode_dir / "x.c").as_posix() + "/"])
print("native output identity and Unicode paths OK")
