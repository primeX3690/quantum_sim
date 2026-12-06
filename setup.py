"""Builds the closed-source wheel: every internal .py module -> Cython -> binary extension (.so / .pyd),
plus the pybind11 C++ core. Runs inside the staging tree prepared by packaging/build_wheel.py.

Only these stay readable Python: quantum_core/__init__.py, _api.py, cli.py, __main__.py (thin public API) and the
empty package __init__.py files that make the directories importable.
"""
import os
import sys

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.join("quantum_core", "_impl")
PUBLIC = {os.path.join("quantum_core", f) for f in ("__init__.py", "_api.py", "cli.py", "__main__.py")}
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"


def cython_modules():
    mods = []
    for root, _dirs, files in os.walk(IMPL):
        for f in files:
            if f.endswith(".py") and f != "__init__.py":
                mods.append(os.path.join(root, f))
    return sorted(mods)


def extensions():
    from Cython.Build import cythonize
    from Cython.Compiler import Options
    from pybind11.setup_helpers import Pybind11Extension
    Options.docstrings = False                # no docstrings embedded in the binaries
    Options.emit_code_comments = False        # no source lines echoed into the generated C
    cflags = ["/O2"] if IS_WIN else ["-O2", "-g0", "-fvisibility=hidden"]
    lflags = [] if IS_WIN else (["-Wl,-s"] if not IS_MAC else ["-Wl,-x"])      # strip symbol tables
    exts = []
    for path in cython_modules():
        name = os.path.splitext(path)[0].replace(os.sep, ".")
        exts.append(Extension(name, [path], extra_compile_args=cflags, extra_link_args=lflags))
    cy = cythonize(exts, language_level=3, build_dir=os.path.join("build", "cython"), quiet=True,
                   compiler_directives={"embedsignature": False, "binding": True, "boundscheck": True,
                                        "wraparound": True, "linetrace": False, "profile": False},
                   nthreads=int(os.environ.get("CYTHON_THREADS", "1")))
    comp = ["/openmp", "/O2", "/EHsc", "/bigobj"] if IS_WIN else ["-O3", "-DNDEBUG", "-g0"] + ([] if IS_MAC else ["-fopenmp"])
    link = [] if IS_WIN else ([] if IS_MAC else ["-fopenmp", "-Wl,-s"])
    cpp = Pybind11Extension(
        "quantum_core._impl.core_engine.native_cpp._qcore_cpp",
        [os.path.join(IMPL, "core_engine", "native_cpp", "qcore_cpp.cpp")],
        include_dirs=[os.path.join(IMPL, "core_engine", "native_cpp"), os.path.join("third_party", "eigen")],
        define_macros=[("QCORE_VERSION", '"3.2.0"')], extra_compile_args=comp, extra_link_args=link, cxx_std=17)
    return cy + [cpp]


class BuildPyNoSource(build_py):
    """Do not copy the .py of any internal module into the wheel: the compiled extension replaces it."""

    def find_package_modules(self, package, package_dir):
        mods = super().find_package_modules(package, package_dir)
        if not package.startswith("quantum_core._impl"):
            return mods
        return [(p, m, f) for (p, m, f) in mods if m == "__init__"]


setup(ext_modules=extensions(), cmdclass={"build_ext": build_ext, "build_py": BuildPyNoSource})
