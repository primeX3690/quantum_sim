# Shipping my_quantum_core as a closed-source wheel

Verified end to end on the build sandbox (Linux x86-64, Python 3.12): staged -> Cython + pybind11 compiled -> wheel (3.9 MB plain / 4.1 MB manylinux-repaired, 45 binary modules, 4 readable .py files) -> installed into a CLEAN venv -> `quantum_core` loads the C++ core, runs OpenQASM/BB84/MPS/VQE through the public API only, and matches the NumPy reference to 1e-12.

Goal: clients/universities run `pip install my_quantum_core-3.2.0-*.whl` and get the full engine, while the wheel contains
**no readable Python or C++ source** except a ~100-line public API (`quantum_core/__init__.py`, `_api.py`, `cli.py`, `__main__.py`).

## What goes in the wheel

| piece | how it is protected |
|---|---|
| C++17/Eigen/OpenMP core (statevector, MPS, Kraus noise, BB84 kernel) | compiled by pybind11 into `_qcore_cpp.*.so / .pyd`; sources not shipped |
| every internal Python module (QKD protocols `algorithms/qkd_*.py`, VQE `algorithms/vqe_toy.py`, `chemistry/*`, noise models, MPS engine, QASM parser, API, CLI) | **Cython** -> C -> binary extension (`.so` on Linux/macOS, `.pyd` on Windows); the `.py` is *not* copied into the wheel |
| C gate kernels (`libqkernels_*`) | compiled shared library, `.c/.h` removed |
| CUDA sources | not shipped |
| public API `quantum_core` | plain Python, intentionally readable, forwards to the compiled engine |

Internal packages live under `quantum_core._impl.*` (namespaced), so names like `utils` / `api` cannot clash with other packages.

## Exact build commands (Linux, verified in the build sandbox)

```bash
python -m pip install -U pip setuptools wheel cython pybind11 numpy psutil   # build tools
python packaging/build_wheel.py --no-isolation --repair                      # -> dist_protected/my_quantum_core-3.2.0-cp312-cp312-manylinux_2_38_x86_64.whl
python packaging/verify_wheel.py dist_protected/*.whl                        # clean-venv install + smoke test + "no source inside" checks
# --repair (manylinux tag, bundles libgomp) needs: python -m pip install auditwheel patchelf
```

By hand (what the script does for you):

```bash
python packaging/build_wheel.py --stage-only          # builds build/wheel_stage/  (namespaced copy + pyproject.toml + setup.py)
cd build/wheel_stage
python -m pip wheel . --no-deps -w ../../dist_protected       # or: python -m build --wheel
```

`packaging/pyproject.toml` (build requirements, metadata, console script `quantum-core`, cibuildwheel settings) and
`packaging/setup.py` (Cython for every internal module + the pybind11 extension) are the exact files used.
Closed-source builds are slow on a small machine (Cython + a large C++ translation unit): budget ~5-10 min and ~2 GB RAM;
`--threads N` parallelises Cython.

## Windows (`.pyd`) and macOS

A wheel is platform-specific: the Linux wheel will not install on Windows. Build the Windows wheel **on Windows**:

```powershell
# one-time: install "Build Tools for Visual Studio" (Desktop development with C++), then:
py -m pip install -U pip setuptools wheel cython pybind11 numpy psutil
py packaging\build_wheel.py --no-isolation
py packaging\verify_wheel.py dist_protected\my_quantum_core-3.2.0-*-win_amd64.whl
```

or let GitHub build all three platforms for you: `.github/workflows/build_wheels.yml` (cibuildwheel). **Not tested by the author:**
the Windows/macOS builds (the MSVC `/openmp /O2 /EHsc` flags are in `packaging/setup.py`; macOS builds without OpenMP unless libomp is installed).

## Honest limits of "closed source"

* Cython/pybind11 binaries are **obfuscation, not encryption**. They stop casual reading and copying; a determined reverse engineer can still
  disassemble them, read string literals (error messages, function and class *names* stay visible) and call every function.
  `verify_wheel.py` reports which sentinel comments/docstrings survive (comments and docstrings are stripped; identifiers and string constants are not).
* Protect secrets (API keys, licence servers) server-side, never in the wheel. For real licence enforcement add a licence-key check
  (e.g. signed licence file verified inside the compiled code) -- not included here.
* **Licensing:** the repository's `LICENSE` is MIT. MIT lets anyone who has the source copy and redistribute it. A closed-source wheel only makes
  sense if the source repository is **private** (or you re-license it); the wheel ships `LICENSE_PROPRIETARY.txt`, a *template* -- have a lawyer review it.
* Eigen (MPL-2.0) is compiled in unmodified; keep `THIRD_PARTY_NOTICES.txt` in the wheel. `auditwheel repair` additionally bundles `libgomp` (GPL + runtime exception).
