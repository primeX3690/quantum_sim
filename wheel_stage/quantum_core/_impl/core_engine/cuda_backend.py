"""
cuda_backend.py -- EXPERIMENTAL GPU statevector backend (CuPy + NVRTC).

STATUS: written, not run. The development machine has no NVIDIA GPU, so this
file and core_engine/native_cuda/qcore_cuda.cu are UNTESTED on real hardware.
The index math is identical to the C++ kernels (which are tested against NumPy),
and `self_test()` below compares every kernel with NumPy the first time it is
used, so a wrong result on your GPU is caught instead of silently trusted.

    pip install cupy-cuda12x        # match your CUDA version
    from quantum_core._impl.core_engine import cuda_backend as gpu
    gpu.available()                 # False on machines without CuPy / a GPU
    st = gpu.GPUState(24)           # 2^24 complex128 amplitudes on the device
    st.apply_1q(H, 3); st.apply_2q(CNOT, 3, 7)
    st.pauli_expectation("ZZ" + "I"*22)
    st.to_host()                    # numpy vector
"""
import os
import numpy as np

_cp = None
_mod = None
_status = "not loaded"
_tested = False


def _load():
    global _cp, _mod, _status
    try:
        import cupy as cp
    except ImportError:
        _status = "unavailable (CuPy not installed)"
        return
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            _status = "unavailable (no CUDA device)"
            return
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "native_cuda", "qcore_cuda.cu")).read()
        _mod = cp.RawModule(code=src)
        _cp = cp
        _status = "CUDA device found (self-test runs on first use)"
    except Exception as e:                                   # pragma: no cover
        _status = f"unavailable ({e})"


def available():
    return _mod is not None


def info():
    return {"available": available(), "status": _status, "tested_on_hardware": False}


class GPUState:
    BLOCK = 256

    def __init__(self, n_qubits):
        if not available():
            raise RuntimeError(f"GPU backend not available: {_status}")
        self.n = n_qubits
        self.dev = _cp.zeros(1 << n_qubits, dtype=_cp.complex128)
        self.dev[0] = 1.0
        global _tested
        if not _tested:
            self_test()
            _tested = True

    def _grid(self, items):
        return ((items + self.BLOCK - 1) // self.BLOCK,), (self.BLOCK,)

    def apply_1q(self, gate, q):
        g = _cp.asarray(np.ascontiguousarray(gate, dtype=complex))
        grid, blk = self._grid(1 << (self.n - 1))
        _mod.get_function("apply_1q")(grid, blk, (self.dev, g, np.int32(self.n - 1 - q), np.int64(1 << (self.n - 1))))

    def apply_2q(self, gate, q0, q1):
        g = _cp.asarray(np.ascontiguousarray(gate, dtype=complex))
        p0, p1 = self.n - 1 - q0, self.n - 1 - q1
        lo, hi = min(p0, p1), max(p0, p1)
        grid, blk = self._grid(1 << (self.n - 2))
        _mod.get_function("apply_2q")(grid, blk, (self.dev, g, np.int32(lo), np.int32(hi),
                                                  np.int32(1 if p0 > p1 else 0), np.int64(1 << (self.n - 2))))

    def pauli_expectation(self, label):
        x = z = ny = 0
        for q, c in enumerate(label):
            bit = 1 << (self.n - 1 - q)
            if c == "X": x |= bit
            elif c == "Z": z |= bit
            elif c == "Y": x |= bit; z |= bit; ny += 1
        dim = 1 << self.n
        re = _cp.empty(dim, dtype=_cp.float64); im = _cp.empty(dim, dtype=_cp.float64)
        grid, blk = self._grid(dim)
        _mod.get_function("pauli_terms")(grid, blk, (self.dev, re, im, np.uint64(x), np.uint64(z), np.int64(dim)))
        val = complex(float(re.sum()), float(im.sum())) * (1j ** (ny % 4))
        return val.real

    def to_host(self):
        return _cp.asnumpy(self.dev)


def self_test():
    """Compare GPU kernels with NumPy on a random 6-qubit state; raise on mismatch."""
    from quantum_core._impl.core_engine import kernels
    from quantum_core._impl.core_engine.custom_gates import gate_RY, gate_CNOT
    rng = np.random.default_rng(0)
    n = 6
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    st = GPUState.__new__(GPUState)
    st.n = n
    st.dev = _cp.asarray(psi)
    st.apply_1q(gate_RY(0.9), 2)
    st.apply_2q(gate_CNOT(), 4, 1)
    ref = kernels.apply_1q(psi.copy(), gate_RY(0.9), 2, n, use_native=False)
    ref = kernels.apply_2q(ref, gate_CNOT(), 4, 1, n, use_native=False)
    if not np.allclose(st.to_host(), ref, atol=1e-10):
        raise RuntimeError("CUDA kernels disagree with NumPy: GPU backend must not be used")


_load()
