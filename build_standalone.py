#!/usr/bin/env python3
"""Build a single-file Linux executable: dist/qsim  (PyInstaller, build host only).

    pip install numpy psutil pybind11 pyinstaller
    python build_standalone.py

The result needs no Python on the target. It does need a glibc at least as new as the build host's, so build on
the OLDEST distribution you intend to support (the Dockerfile's Debian bookworm builder is a good choice).
"""
import ast
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PACKAGES = ("public_api", "core_engine", "noise_channel", "qasm", "sensing", "algorithms", "chemistry",
            "verticals", "validation", "benchmarks", "utils", "hardware_validation")
TOP_FILES = ("build_cpp.py",)
SKIP_MODULES = {"qiskit", "qiskit_aer", "qiskit_ibm_runtime", "cirq", "pennylane", "qutip", "stim",
                "matplotlib", "pytest", "fastapi", "uvicorn", "httpx", "pydantic", "cupy", "tkinter", "starlette"}

ENTRY = r'''
import os, runpy, sys
BASE = os.path.join(sys._MEIPASS, "app")
sys.path.insert(0, BASE)
import glob
for so in glob.glob(os.path.join(BASE, "core_engine", "native*", "*.so")):
    os.utime(so)                       # never treat the bundled binaries as stale
# validation runs helper scripts as `sys.executable script.py args`
if len(sys.argv) > 1 and sys.argv[1].endswith(".py") and os.path.isfile(sys.argv[1]):
    sys.argv = sys.argv[1:]
    sys.path.insert(0, BASE)
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
from public_api.quantum_core.cli import main
sys.exit(main())
'''


def imported_modules():
    """Every top-level absolute import in the bundled sources (the sources ship as data, so say what they need)."""
    found = set()
    files = [f for p in PACKAGES for f in glob.glob(os.path.join(ROOT, p, "**", "*.py"), recursive=True)]
    for path in files + [os.path.join(ROOT, f) for f in TOP_FILES]:
        with open(path, encoding="utf-8") as fh:
            for node in ast.walk(ast.parse(fh.read())):
                if isinstance(node, ast.Import):
                    found.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    found.add(node.module)
    local = set(PACKAGES) | {"build_cpp", "tests"}
    return sorted(m for m in found if m.split(".")[0] not in local | SKIP_MODULES)


def main():
    if not sys.platform.startswith("linux"):
        print("build_standalone.py supports Linux only")
        return 1
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("PyInstaller is required on the build host: pip install pyinstaller")
        return 1
    if subprocess.call([sys.executable, os.path.join(ROOT, "build_cpp.py")]) != 0:
        return 1
    stage = os.path.join(ROOT, "build", "stage")
    shutil.rmtree(stage, ignore_errors=True)
    app = os.path.join(stage, "app")
    ignore = shutil.ignore_patterns("__pycache__", "*.so", "*.pyc", "*.failed")
    for p in PACKAGES:
        shutil.copytree(os.path.join(ROOT, p), os.path.join(app, p), ignore=ignore)
    for f in TOP_FILES:
        shutil.copy2(os.path.join(ROOT, f), app)
    entry = os.path.join(stage, "qsim_entry.py")
    with open(entry, "w", encoding="utf-8") as fh:
        fh.write(ENTRY)
    cmd = [sys.executable, "-m", "PyInstaller", "--onefile", "--clean", "--noconfirm", "--name", "qsim",
           "--distpath", os.path.join(ROOT, "dist"), "--workpath", os.path.join(stage, "work"),
           "--specpath", stage, "--add-data", f"{app}{os.pathsep}app"]
    import sysconfig
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    binaries = [os.path.join("core_engine", "native_cpp", "_qcore_cpp" + suffix),
                os.path.join("core_engine", "native", "libqkernels_linux.so")]
    for rel in binaries:
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print("missing native binary:", rel)
            return 1
        cmd += ["--add-binary", f"{path}{os.pathsep}{os.path.join('app', os.path.dirname(rel))}"]
    for m in imported_modules():
        cmd += ["--hidden-import", m]
    for m in sorted(SKIP_MODULES):
        cmd += ["--exclude-module", m]
    if subprocess.call(cmd + [entry]) != 0:
        return 1
    out = os.path.join(ROOT, "dist", "qsim")
    print(f"built {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
