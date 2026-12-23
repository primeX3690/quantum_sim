#!/usr/bin/env python
"""Build the closed-source my-quantum-core wheel.

    python packaging/build_wheel.py                 # stage -> compile -> wheel in ./dist_protected
    python packaging/build_wheel.py --stage-only    # only prepare build/wheel_stage (inspect, then build by hand)
    python packaging/build_wheel.py --repair        # + auditwheel repair (manylinux tag, bundles libgomp) on Linux

What it does (nothing in your source tree is modified):
  1. copies the internal packages into  build/wheel_stage/quantum_core/_impl/  (namespaced, so `utils`, `api`... can never
     collide with other site-packages)  and rewrites their imports  `from core_engine.x` -> `from quantum_core._impl.core_engine.x`
  2. compiles the C kernels (libqkernels) and drops the .c/.h sources, the CUDA sources and the CMake/build helpers
  3. adds the thin readable public API (packaging/public_api/quantum_core/*.py), pyproject.toml, setup.py, licence texts
  4. runs `pip wheel` -> setup.py -> Cython turns EVERY internal .py into a binary extension, pybind11 builds the C++ core
  5. checks the finished wheel: no internal .py / .c / .cpp / .hpp / .h inside, only the public API stays readable
Manual equivalent of step 4:   cd build/wheel_stage && python -m pip wheel . --no-deps -w ../../dist_protected
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGE = os.path.join(ROOT, "build", "wheel_stage")
PKGS = ["core_engine", "algorithms", "noise_channel", "utils", "api", "chemistry", "qasm", "verticals"]
EXTRA_MODULES = {"cli.py": "cli.py"}                         # root module -> _impl/<name>
SKIP_DIRS = {"__pycache__", "native_cuda", ".pytest_cache"}
SKIP_SUFFIX = (".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib", ".failed", ".md", ".lock")
SKIP_FILES = {".build_failed"}
IMPORT_RE = re.compile(r"^(\s*)(from|import)\s+(%s)(?=[\s.])" % "|".join(PKGS), re.M)
DYN_RE = re.compile(r"""(["'])(%s)(\.[A-Za-z_.]+)?\1""" % "|".join(PKGS))


def log(*a):
    print("[build_wheel]", *a, flush=True)


def copy_tree(src, dst):
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            if f.endswith(SKIP_SUFFIX) or f in SKIP_FILES:
                continue
            shutil.copy2(os.path.join(root, f), os.path.join(dst, rel, f))


def rewrite(path):
    s = open(path, encoding="utf-8").read()
    for m in re.finditer(r"^\s*import\s+(%s)\b" % "|".join(PKGS), s, re.M):
        raise SystemExit(f"{path}: bare 'import {m.group(1)}' cannot be namespaced automatically; use 'from ... import'")
    s = IMPORT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)} quantum_core._impl.{m.group(3)}", s)
    # dynamic imports / module-name strings such as import_module("core_engine.native_cpp._qcore_cpp")
    s = re.sub(r"""(import_module\(\s*)(["'])(%s)\.""" % "|".join(PKGS), lambda m: f"{m.group(1)}{m.group(2)}quantum_core._impl.{m.group(3)}.", s)
    # editable-path hacks that would put _impl on sys.path
    s = re.sub(r"^(\s*)sys\.path\.insert\(0, os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\)\s*$", r"\1pass  # (path hack removed in the wheel)", s, flags=re.M)
    open(path, "w", encoding="utf-8").write(s)


def build_c_kernels(impl):
    sys.path.insert(0, ROOT)
    nat = os.path.join(impl, "core_engine", "native")
    src = os.path.join(nat, "qkernels.c")
    ext = ".dll" if sys.platform.startswith("win") else (".dylib" if sys.platform == "darwin" else ".so")
    target = os.path.join(nat, f"libqkernels_{sys.platform}{ext}")
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    ok = False
    if cc:
        for flags in (["-fopenmp"], []):
            r = subprocess.run([cc, "-O3", "-shared", "-fPIC", *flags, src, "-o", target, "-lm"], capture_output=True, text=True)
            if r.returncode == 0:
                ok = True
                log("C kernels built", "(OpenMP)" if flags else "(no OpenMP)")
                break
    elif shutil.which("cl"):
        r = subprocess.run(["cl", "/nologo", "/O2", "/openmp", "/LD", src, f"/Fe:{target}"], capture_output=True, text=True, cwd=nat)
        ok = r.returncode == 0
    if not ok:
        log("WARNING: C kernels not built; the wheel falls back to NumPy kernels (the C++ core is unaffected)")
    for f in ("qkernels.c", "qk_impl.h"):
        p = os.path.join(nat, f)
        if os.path.exists(p):
            os.remove(p)


def stage():
    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    impl = os.path.join(STAGE, "quantum_core", "_impl")
    os.makedirs(impl)
    open(os.path.join(impl, "__init__.py"), "w").close()
    for p in PKGS:
        copy_tree(os.path.join(ROOT, p), os.path.join(impl, p))
    for src, dst in EXTRA_MODULES.items():
        shutil.copy2(os.path.join(ROOT, src), os.path.join(impl, dst))
    shutil.copytree(os.path.join(ROOT, "webapp", "static"), os.path.join(impl, "webapp", "static"))   # dashboard.html
    # sources of the C++ core stay only long enough to be compiled (removed after the build, see check_wheel)
    shutil.copytree(os.path.join(ROOT, "third_party"), os.path.join(STAGE, "third_party"))
    for d, _dirs, files in os.walk(impl):                               # make every directory importable
        if d.endswith(os.sep + "native") or "/webapp" in d.replace(os.sep, "/"):
            continue
        init = os.path.join(d, "__init__.py")
        if not os.path.exists(init):
            open(init, "w").close()
    for d, _dirs, files in os.walk(impl):
        for f in files:
            if f.endswith(".py"):
                rewrite(os.path.join(d, f))
    # the pybind11 module must be importable as a package member
    os.makedirs(os.path.join(impl, "core_engine", "native_cpp"), exist_ok=True)
    open(os.path.join(impl, "core_engine", "native_cpp", "__init__.py"), "a").close()
    build_c_kernels(impl)
    shutil.copytree(os.path.join(HERE, "public_api", "quantum_core"), os.path.join(STAGE, "quantum_core"), dirs_exist_ok=True)
    for f in ("pyproject.toml", "setup.py"):
        shutil.copy2(os.path.join(HERE, f), os.path.join(STAGE, f))
    shutil.copy2(os.path.join(ROOT, "LICENSE_PROPRIETARY.txt"), os.path.join(STAGE, "LICENSE.txt"))
    shutil.copy2(os.path.join(ROOT, "THIRD_PARTY_NOTICES.txt"), os.path.join(STAGE, "THIRD_PARTY_NOTICES.txt"))
    shutil.copy2(os.path.join(HERE, "README_WHEEL.md"), os.path.join(STAGE, "README_WHEEL.md"))
    shutil.copy2(os.path.join(HERE, "MANIFEST.in"), os.path.join(STAGE, "MANIFEST.in"))
    # leftover string references to un-namespaced packages would break at run time: report them
    leaks = []
    for d, _dirs, files in os.walk(os.path.join(STAGE, "quantum_core", "_impl")):
        for f in files:
            if f.endswith(".py"):
                for i, line in enumerate(open(os.path.join(d, f), encoding="utf-8"), 1):
                    if DYN_RE.search(line) and "import_module" in line:
                        leaks.append(f"{f}:{i}: {line.strip()}")
    if leaks:
        raise SystemExit("un-namespaced dynamic import left:\n" + "\n".join(leaks))
    log("staged at", STAGE)


def allowed_source(name):
    n = name.replace("\\", "/")
    if n in ("quantum_core/__init__.py", "quantum_core/_api.py", "quantum_core/cli.py", "quantum_core/__main__.py"):
        return True
    return n.endswith("/__init__.py") and "/_impl" in n or n == "quantum_core/_impl/__init__.py"


def check_wheel(path):
    bad, sources, binaries = [], [], []
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith((".py",)) and not allowed_source(n):
                bad.append(n)
            if n.endswith((".c", ".cpp", ".hpp", ".h", ".cu", ".pyx", ".pyc", ".md")) and "dist-info" not in n:
                bad.append(n)
            if n.endswith(".py"):
                sources.append(n)
            if n.endswith((".so", ".pyd", ".dylib", ".dll")):
                binaries.append(n)
        for n in z.namelist():
            if n.endswith(".py") and allowed_source(n) and "/_impl/" in n:
                src = z.read(n).decode("utf-8", "replace")
                if re.search(r"^\s*(def|class)\s", src, re.M) or len(src) > 600:
                    bad.append(n + " (package __init__ holds code)")
    if bad:
        raise SystemExit("wheel check FAILED, readable internals found:\n  " + "\n  ".join(bad))
    log(f"wheel check OK: {len(binaries)} binary modules, readable Python = {len(sources)} files "
        f"({', '.join(s for s in sources if '/_impl' not in s)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--no-isolation", action="store_true", help="use the current environment (needs cython, pybind11, setuptools, wheel)")
    ap.add_argument("--repair", action="store_true", help="Linux: auditwheel repair (manylinux tag, vendors libgomp)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist_protected"))
    ap.add_argument("--threads", default="1", help="Cython parallel jobs (RAM!)")
    a = ap.parse_args()
    stage()
    if a.stage_only:
        return 0
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    for old in glob.glob(os.path.join(a.out, "my_quantum_core-*.whl")):
        os.remove(old)
    env = dict(os.environ, CYTHON_THREADS=a.threads)
    cmd = [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-w", a.out]
    if a.no_isolation:
        cmd.append("--no-build-isolation")
    log("running:", " ".join(cmd), "(Cython compiles every module: several minutes)")
    r = subprocess.run(cmd, cwd=STAGE, env=env)
    if r.returncode:
        raise SystemExit("pip wheel failed")
    wheels = glob.glob(os.path.join(a.out, "my_quantum_core-*.whl"))
    if a.repair and sys.platform.startswith("linux"):
        rep = os.path.join(a.out, "repaired")
        subprocess.run([sys.executable, "-m", "auditwheel", "repair", wheels[0], "-w", rep], check=True)
        os.remove(wheels[0])
        for w in glob.glob(os.path.join(rep, "*.whl")):
            shutil.move(w, a.out)
        shutil.rmtree(rep)
        wheels = glob.glob(os.path.join(a.out, "my_quantum_core-*.whl"))
    for w in wheels:
        check_wheel(w)
        log("built", w, f"({os.path.getsize(w) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
