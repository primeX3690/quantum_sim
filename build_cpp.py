"""Build the native cores and remove stale binaries first.

    python build_cpp.py              # clean stale binaries, rebuild the C++17 core and the C kernels
    python build_cpp.py --clean-only # only delete stale binaries
    python build_cpp.py --force      # delete ALL compiled binaries first, then rebuild
    python build_cpp.py --no-kernels # skip the C kernel library

Needs g++ >= 9 and pybind11 (Eigen is bundled in ./third_party/eigen).

A binary is STALE when it is older than any source it was built from (qkernels.c, qk_impl.h, the .cpp/.hpp
files) or when it is a ".failed" marker left by an earlier failed build. Stale binaries used to stay in use
silently after a source update; now they are removed, and a binary is never removed unless a compiler is
available to replace it (so a prebuilt wheel without a compiler keeps working).
"""
import glob
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE_C = os.path.join(HERE, "core_engine", "native")
NATIVE_CPP = os.path.join(HERE, "core_engine", "native_cpp")
C_SOURCES = ("qkernels.c", "qk_impl.h")


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _newest(directory, suffixes):
    files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(suffixes)]
    return max(map(_mtime, files), default=0.0)


def cpp_module_path():
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    return os.path.join(NATIVE_CPP, "_qcore_cpp" + ext)


def cpp_is_stale():
    """True when the compiled C++ module is missing or older than any of its sources."""
    p = cpp_module_path()
    return not os.path.exists(p) or _mtime(p) < _newest(NATIVE_CPP, (".cpp", ".hpp", ".inc"))


def _kernel_dirs():
    dirs = [NATIVE_C, os.path.join(os.path.expanduser("~"), ".cache", "my_quantum_core"), tempfile.gettempdir()]
    return [d for d in dict.fromkeys(dirs) if os.path.isdir(d)]


def clean_stale_native(force=False, log=print):
    """Delete stale libqkernels_* binaries (and .failed markers) and, when `force` is set or the C++ module is
    stale, the compiled C++ module. Returns the list of removed paths."""
    newest_c = max(_mtime(os.path.join(NATIVE_C, f)) for f in C_SOURCES)
    removed = []

    def rm(path, why):
        try:
            os.remove(path)
            removed.append(path)
            log(f"removed {os.path.relpath(path, HERE) if path.startswith(HERE) else path}  ({why})")
        except OSError as e:                      # e.g. a loaded DLL on Windows: tell the user instead of crashing
            log(f"could not remove {path}: {e}  (close Python processes using it and retry)")

    for d in _kernel_dirs():
        for path in sorted(glob.glob(os.path.join(d, "libqkernels_*"))):
            if path.endswith(".failed"):
                rm(path, "marker of an earlier failed build")
            elif force:
                rm(path, "--force")
            elif _mtime(path) < newest_c:
                rm(path, "older than qkernels.c / qk_impl.h")
    marker = os.path.join(NATIVE_CPP, ".build_failed")
    if os.path.exists(marker):
        rm(marker, "marker of an earlier failed build")
    mod = cpp_module_path()
    if os.path.exists(mod) and (force or cpp_is_stale()):
        rm(mod, "--force" if force else "older than the C++ sources")
    return removed


def build():
    """Compile the C++ core. Returns (path or None, message). The old module is only replaced on success."""
    try:
        import pybind11
    except ImportError:
        return None, "pybind11 not installed (pip install pybind11)"
    out = cpp_module_path()
    tmp = out + ".new"
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O3", "-std=c++17", "-fPIC", "-shared", "-fopenmp", "-DNDEBUG", "-Wall", "-Wextra",
           "-I", pybind11.get_include(), "-I", sysconfig.get_paths()["include"], "-I", os.path.join(HERE, "third_party", "eigen"),
           os.path.join(NATIVE_CPP, "qcore_cpp.cpp"), "-o", tmp]
    cmd[1:1] = ["-fcx-limited-range", "-ffp-contract=fast"]     # plain complex multiply, fused multiply-add
    if sys.platform == "win32":
        # MinGW-w64 does not keep the stack 32-byte aligned, so AVX spills must use unaligned moves (GCC bug
        # 54412); link the runtime statically and against this interpreter's import library.
        ver = f"{sys.version_info[0]}{sys.version_info[1]}"
        cmd[1:1] = ["-Wa,-muse-unaligned-vector-move", "-DMS_WIN64", "-static"]
        cmd[-2:-2] = ["-L", os.path.join(sys.base_prefix, "libs"), "-lpython" + ver]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        return None, f"compiler {cxx!r} could not be run: {e}"
    if r.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        return None, r.stderr[-2000:]
    os.replace(tmp, out)                          # atomic: never leaves a half-written module behind
    return out, "ok"


def build_kernels():
    """Compile the C kernel library with the loader's own build logic. Returns (path or None, message)."""
    old = os.environ.get("QCORE_NATIVE")
    os.environ["QCORE_NATIVE"] = "0"              # importing core_engine.kernels must not auto-load/build anything
    try:
        sys.path.insert(0, HERE)
        from core_engine import kernels
        return kernels.build_native()
    except Exception as e:
        return None, repr(e)
    finally:
        sys.path.pop(0)
        if old is None:
            os.environ.pop("QCORE_NATIVE", None)
        else:
            os.environ["QCORE_NATIVE"] = old


def _compiler_available(cc_names):
    return any(shutil.which(c) for c in cc_names if c)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    force, clean_only, kernels = "--force" in argv, "--clean-only" in argv, "--no-kernels" not in argv
    can_cpp = _compiler_available([os.environ.get("CXX", "g++")])
    can_c = _compiler_available([os.environ.get("CC"), "gcc", "clang", "cc"])
    # never delete a binary we cannot replace
    if not can_cpp and not can_c and not clean_only:
        print("no C/C++ compiler found: existing binaries (if any) are left untouched")
        return 1
    removed = clean_stale_native(force=force)
    print(f"{len(removed)} stale file(s) removed")
    if clean_only:
        return 0
    status = 0
    p, m = build()
    print("C++ core:", p or "FAILED", "-", m if p is None else "ok")
    status |= 0 if p else 1
    if kernels:
        kp, km = build_kernels()
        print("C kernels:", kp or "FAILED", "-", km)
        status |= 0 if kp else 1
    return status


if __name__ == "__main__":
    sys.exit(main())
