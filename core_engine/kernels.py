"""
kernels.py
-----------
Gate-application kernels for the dense statevector, with two interchangeable
backends and automatic fallback:

  native : C + OpenMP (core_engine/native/qkernels.c), loaded with ctypes.
           In place (no temporary copy of the state) and multi-threaded.
           Built on the user's own machine on first use with whatever
           compiler is installed (gcc / clang / cl). Nothing precompiled is
           shipped, and nothing external is downloaded.
  numpy  : pure NumPy, no compiler needed. Slice-based and mostly in place
           (extra memory ~1x the state instead of the old ~3x), with fast
           paths for diagonal gates (Z, S, T, RZ, CZ, CPHASE...).

Control:  QCORE_NATIVE=0 disables native.   QCORE_THREADS=N sets threads.
`info()` tells which backend is active. Every native kernel is checked
against the NumPy path at load time; on any mismatch native is disabled.

Convention (unchanged): qubit 0 is the most significant bit of the index.
"""
import ctypes
import os
import subprocess
import sys
import shutil
import tempfile
import numpy as np
from core_engine import guards

_HERE = os.path.dirname(os.path.abspath(__file__))
_NATIVE_DIR = os.path.join(_HERE, "native")
_SRC = os.path.join(_NATIVE_DIR, "qkernels.c")

_lib = None
_status = "not loaded"
_openmp = False


# ---------------------------------------------------------------------------
# Native backend: build + load + self-test
# ---------------------------------------------------------------------------
def _build_dir():
    """Where the compiled library lives: the package folder if writable,
    otherwise a per-user cache (e.g. after `pip install` into a read-only site)."""
    if os.access(_NATIVE_DIR, os.W_OK) or os.path.exists(os.path.join(_NATIVE_DIR, _lib_basename())):
        return _NATIVE_DIR                      # writable, or a PREBUILT library ships in the package (wheel)
    d = os.path.join(os.path.expanduser("~"), ".cache", "my_quantum_core")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        d = tempfile.gettempdir()
    return d


def _lib_basename():
    ext = ".dll" if sys.platform.startswith("win") else (".dylib" if sys.platform == "darwin" else ".so")
    return f"libqkernels_{sys.platform}{ext}"


def _lib_name():
    return os.path.join(_build_dir(), _lib_basename())


def _compilers():
    out = []
    for cc in (os.environ.get("CC"), "gcc", "clang", "cc", "x86_64-w64-mingw32-gcc"):
        if cc and shutil.which(cc):
            out.append(cc)
    return list(dict.fromkeys(out))


def build_native(verbose=False):
    """Compile qkernels.c -> shared library. Returns (path or None, message)."""
    target = _lib_name()
    tried = []
    for cc in _compilers():
        for flags in (["-fopenmp"], []):
            cmd = [cc, "-O3", "-shared", "-fPIC", *flags, _SRC, "-o", target, "-lm"]
            tried.append(" ".join(cmd))
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            except Exception as e:                      # compiler missing / hung
                tried.append(f"  -> {e}")
                continue
            if r.returncode == 0 and os.path.exists(target):
                return target, ("built with OpenMP" if flags else "built WITHOUT OpenMP (single thread)")
            tried.append("  -> " + (r.stderr.strip().splitlines() or ["failed"])[-1])
    cl = shutil.which("cl")
    if cl:                                             # MSVC (untested path)
        cmd = [cl, "/nologo", "/O2", "/openmp", "/LD", _SRC, f"/Fe:{target}"]
        tried.append(" ".join(cmd))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, cwd=os.path.dirname(target))
            if r.returncode == 0 and os.path.exists(target):
                return target, "built with MSVC /openmp"
        except Exception as e:
            tried.append(f"  -> {e}")
    if verbose:
        print("\n".join(tried))
    return None, "no working C compiler found"


def _win_add_dll_dirs():
    """Windows only: since Python 3.8, ctypes no longer searches PATH for the DLLs a library
    depends on. A MinGW build with OpenMP needs libgomp-1.dll (and libgcc/winpthread), which sit
    next to gcc.exe, so register those folders before loading. No-op on Linux/macOS."""
    if not sys.platform.startswith("win") or not hasattr(os, "add_dll_directory"):
        return
    dirs = set()
    for cc in _compilers():
        p = shutil.which(cc)
        if p:
            dirs.add(os.path.dirname(os.path.abspath(p)))
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d and os.path.exists(os.path.join(d, "libgomp-1.dll")):
            dirs.add(d)
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass


def _bind(lib):
    P = ctypes.c_void_p
    for suf in ("_d", "_f"):
        getattr(lib, "qk_apply_1q" + suf).argtypes = [P, ctypes.c_int, ctypes.c_int, P]
        getattr(lib, "qk_apply_2q" + suf).argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
        getattr(lib, "qk_reduced_1q" + suf).argtypes = [P, ctypes.c_int, ctypes.c_int, P]
    lib.qk_set_threads.argtypes = [ctypes.c_int]
    lib.qk_max_threads.restype = ctypes.c_int


def _load(auto_build=True):
    global _lib, _status, _openmp
    if os.environ.get("QCORE_NATIVE", "1") == "0":
        _status = "disabled by QCORE_NATIVE=0"
        return
    path = _lib_name()
    _srcs = [p for p in (_SRC, os.path.join(_NATIVE_DIR, "qk_impl.h")) if os.path.exists(p)]
    stale = os.path.exists(path) and bool(_srcs) and os.path.getmtime(path) < max(map(os.path.getmtime, _srcs))
    msg = "prebuilt"
    if (not os.path.exists(path) or stale) and auto_build:
        marker = path + ".failed"
        if os.path.exists(marker) and os.path.getmtime(marker) > max(map(os.path.getmtime, _srcs or [_SRC])):
            _status = "numpy (compiler previously failed; run build_native.py -v to retry)"
            return
        path, msg = build_native()
        if path is None:
            try:
                open(_lib_name() + ".failed", "w").write(msg)
            except OSError:
                pass
            _status = f"numpy ({msg})"
            return
    if not os.path.exists(path):
        _status = "numpy (no native library)"
        return
    try:
        _win_add_dll_dirs()
        lib = ctypes.CDLL(path)
        _bind(lib)
    except OSError as e:
        hint = (" -- on Windows with MinGW, make sure the folder containing libgomp-1.dll is on PATH,"
                " or build without OpenMP; the engine continues on NumPy") if sys.platform.startswith("win") else ""
        _status = f"numpy (could not load native lib: {e}{hint})"
        return
    _lib = lib
    if not _self_test():
        _lib = None
        _status = "numpy (native self-test FAILED, native disabled)"
        return
    _openmp = lib.qk_max_threads() > 1 or "without" not in msg.lower()
    t = os.environ.get("QCORE_THREADS")
    if t:
        lib.qk_set_threads(int(t))
    _status = f"native C ({msg if msg != 'prebuilt' else 'loaded'}, {lib.qk_max_threads()} thread(s))"


# ---------------------------------------------------------------------------
# NumPy backend (in place, sparse-aware)
# ---------------------------------------------------------------------------
def _apply_1q_np(state, g, q, n):
    L, R = 1 << q, 1 << (n - 1 - q)
    t = state.reshape(L, 2, R)
    g00, g01, g10, g11 = g[0, 0], g[0, 1], g[1, 0], g[1, 1]
    a0, a1 = t[:, 0, :], t[:, 1, :]
    if g01 == 0 and g10 == 0:                       # diagonal: Z, S, T, RZ, P
        if g00 != 1:
            a0 *= g00
        if g11 != 1:
            a1 *= g11
        return state
    if g00 == 0 and g11 == 0:                       # anti-diagonal: X, Y
        x = a1 * g01
        a1[...] = a0 * g10
        a0[...] = x
        return state
    x = a0 * g00
    tmp = a1 * g01
    x += tmp
    np.multiply(a0, g10, out=tmp)
    a1 *= g11
    a1 += tmp
    a0[...] = x
    return state


def _views_2q(state, q0, q1, n):
    qa, qb = (q0, q1) if q0 < q1 else (q1, q0)
    t = state.reshape(1 << qa, 2, 1 << (qb - qa - 1), 2, 1 << (n - 1 - qb))
    v = [[t[:, i, :, j, :] for j in (0, 1)] for i in (0, 1)]   # v[i_a][i_b]
    if q0 < q1:
        return [v[r >> 1][r & 1] for r in range(4)]
    return [v[r & 1][r >> 1] for r in range(4)]


def _apply_2q_np(state, g, q0, q1, n):
    vs = _views_2q(state, q0, q1, n)
    off = g - np.diag(np.diag(g))
    if not off.any():                               # diagonal: CZ, CPHASE, ZZ...
        for r in range(4):
            if g[r, r] != 1:
                vs[r] *= g[r, r]
        return state
    outs = []
    for r in range(4):
        acc, single = None, None
        for c in range(4):
            coef = g[r, c]
            if coef == 0:
                continue
            if acc is None:
                acc, single = (vs[c].copy() if coef == 1 else vs[c] * coef), True
            else:
                acc += vs[c] * coef
        outs.append(acc)
    for r in range(4):
        vs[r][...] = outs[r]
    return state


def _apply_kq_np(state, g, qubits, n):
    """General k-qubit gate, O(2^n) memory (never builds a 2^n x 2^n matrix)."""
    k = len(qubits)
    t = np.moveaxis(state.reshape([2] * n), list(qubits), list(range(k)))
    shape = t.shape
    out = (g @ t.reshape(1 << k, -1)).reshape(shape)
    return np.ascontiguousarray(np.moveaxis(out, list(range(k)), list(qubits))).reshape(-1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _ok(state):
    return (isinstance(state, np.ndarray) and state.ndim == 1 and state.flags.c_contiguous
            and state.flags.writeable and state.dtype in (np.complex128, np.complex64))


def _suffix(state):
    return "_d" if state.dtype == np.complex128 else "_f"


def _real_ptr(arr):
    return arr.ctypes.data_as(ctypes.c_void_p)


def _check_args(state, qubits, n, gate=None):
    """Every index is validated BEFORE it reaches C pointer arithmetic: a bad qubit
    used to segfault, hang or wipe the state."""
    n = guards.as_index(n, "n_qubits")
    if not 1 <= n <= 62 or np.size(state) != (1 << n):
        raise ValueError(f"state of length {np.size(state)} does not match n_qubits={n}")
    qs = guards.qubits(qubits, n)
    if gate is not None:
        guards.gate_shape(gate, len(qs))
    return qs


def apply_1q(state, gate, q, n, use_native=None):
    """Apply a 2x2 gate to qubit q. In place when possible; ALWAYS use the
    returned array (it may be a new array if the input was not contiguous)."""
    q, = _check_args(state, [q], n, gate)
    if not _ok(state):
        state = np.ascontiguousarray(state, dtype=np.complex128)
    g = np.asarray(gate, dtype=state.dtype)
    native = (_lib is not None) if use_native is None else use_native
    diagonal = g[0, 1] == 0 and g[1, 0] == 0        # touches half the memory: numpy wins
    if native and _lib is not None and n >= 2 and not (diagonal and use_native is None):
        gr = np.ascontiguousarray(np.stack([g.real, g.imag], -1).astype(state.real.dtype))
        getattr(_lib, "qk_apply_1q" + _suffix(state))(
            _real_ptr(state), n, n - 1 - q, _real_ptr(gr))
        return state
    return _apply_1q_np(state, g, q, n)


def apply_2q(state, gate, q0, q1, n, use_native=None):
    q0, q1 = _check_args(state, [q0, q1], n, gate)
    if not _ok(state):
        state = np.ascontiguousarray(state, dtype=np.complex128)
    g = np.asarray(gate, dtype=state.dtype)
    native = (_lib is not None) if use_native is None else use_native
    diagonal = not (g - np.diag(np.diag(g))).any()
    if native and _lib is not None and n >= 2 and not (diagonal and use_native is None):
        gr = np.ascontiguousarray(np.stack([g.real, g.imag], -1).astype(state.real.dtype))
        getattr(_lib, "qk_apply_2q" + _suffix(state))(
            _real_ptr(state), n, n - 1 - q0, n - 1 - q1, _real_ptr(gr))
        return state
    return _apply_2q_np(state, g, q0, q1, n)


def apply_kq(state, gate, qubits, n):
    """Any k-qubit gate (k>=1). Uses the fast kernels for k=1,2."""
    qubits = _check_args(state, qubits, n, gate)
    if len(qubits) == 1:
        return apply_1q(state, gate, qubits[0], n)
    if len(qubits) == 2:
        return apply_2q(state, gate, qubits[0], qubits[1], n)
    g = np.asarray(gate, dtype=state.dtype)
    if 3 <= len(qubits) <= 8 and n >= 10 and state.dtype == np.complex128 and state.flags.c_contiguous:
        try:                                    # optional C++/OpenMP/Eigen core (core_engine/cpp_backend.py)
            from core_engine import cpp_backend as _cpp
            if _cpp.available():
                _cpp.apply_kq(state, g, qubits, n)
                return state
        except Exception:                       # never let the accelerator break a run
            pass
    return _apply_kq_np(state, g, list(qubits), n)


def reduced_1q(state, q, n):
    """(p0, p1, rho01) of qubit q: diagonal of the reduced density matrix and
    the off-diagonal element <a0|a1>-style sum; one pass over the state."""
    q, = _check_args(state, [q], n)
    if _lib is not None and _ok(state) and n >= 2:
        out = np.zeros(4)
        getattr(_lib, "qk_reduced_1q" + _suffix(state))(
            _real_ptr(state), n, n - 1 - q, _real_ptr(out))
        return out[0], out[1], complex(out[2], out[3])
    t = state.reshape(1 << q, 2, 1 << (n - 1 - q))
    a0, a1 = t[:, 0, :], t[:, 1, :]
    return (float(np.vdot(a0, a0).real), float(np.vdot(a1, a1).real),
            complex(np.vdot(a1, a0)))


def available_memory_bytes():
    """Free RAM. QCORE_MAX_MEM_GB overrides; psutil or /proc/meminfo otherwise."""
    env = os.environ.get("QCORE_MAX_MEM_GB")
    if env:
        return float(env) * 1e9
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    return 4e9


def max_dense_qubits(dtype=np.complex128, fraction=0.7):
    """Largest n whose statevector (plus sampling scratch) fits in RAM.
    Native kernels work in place (state + 0.5x scratch for sampling);
    the NumPy path needs about one extra copy, so it gets less headroom."""
    per_amp = np.dtype(dtype).itemsize
    factor = 1.6 if _lib is not None else 2.6
    budget = available_memory_bytes() * fraction / factor
    n = 1
    while per_amp * 2 ** (n + 1) <= budget:
        n += 1
    return n


def set_threads(n):
    if _lib is not None:
        _lib.qk_set_threads(int(n))


def info():
    return {"backend": "native" if _lib is not None else "numpy",
            "status": _status,
            "threads": _lib.qk_max_threads() if _lib is not None else 1}


def _self_test():
    """Compare native vs numpy for random gates on both precisions."""
    rng = np.random.default_rng(1234)
    for dt in (np.complex128, np.complex64):
        tol = 1e-10 if dt == np.complex128 else 2e-5
        for n in (2, 3, 5):
            base = (rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)).astype(dt)
            for q in range(n):
                g = (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
                a, b = base.copy(), base.copy()
                apply_1q(a, g, q, n, use_native=True)
                apply_1q(b, g, q, n, use_native=False)
                if np.abs(a - b).max() > tol:
                    return False
            for q0 in range(n):
                for q1 in range(n):
                    if q0 == q1:
                        continue
                    g = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
                    a, b = base.copy(), base.copy()
                    apply_2q(a, g, q0, q1, n, use_native=True)
                    apply_2q(b, g, q0, q1, n, use_native=False)
                    if np.abs(a - b).max() > tol:
                        return False
            for q in range(n):
                p0, p1, c = reduced_1q(base, q, n)
                t = base.reshape(1 << q, 2, -1)
                if abs(p0 - np.vdot(t[:, 0, :], t[:, 0, :]).real) > 1e-3 * max(1, p0):
                    return False
    return True


_load()
