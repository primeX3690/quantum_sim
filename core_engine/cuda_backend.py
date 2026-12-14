"""
cuda_backend.py -- GPU statevector engine (CuPy + NVRTC) with automatic fallback to the C++ core.

STATUS (be precise):
  * kernel logic     : native_cuda/qcore_cuda.cu is compiled UNCHANGED on the CPU through cuda_cpu_shim.h and checked
                       against NumPy for every kernel (tests/test_cuda_kernels_cpu_shim.py).
  * this Python layer: exercised end-to-end against a CuPy stand-in whose "kernels" are those CPU-compiled kernels
                       (tests/test_cuda_backend.py) -- argument order/types, grids, fusion, sampling, Kraus, measurement.
  * real GPU         : NOT run (no NVIDIA GPU was available).  GPUState performs a GPU-vs-NumPy self-test before first use
                       and refuses to run if it fails.  info()["tested_on_hardware"] therefore stays False.

    pip install cupy-cuda12x                         # match your CUDA toolkit
    from core_engine import cuda_backend as gpu
    gpu.info()                                       # which engine will run
    res = gpu.run_circuit(circuit, shots=100000)     # GPU if present, otherwise the C++ core, otherwise NumPy
    st = gpu.create_state(26)                        # same API either way (GPUState or CPUState)

Optimisations
  * 2-qubit gate fusion (`fuse_gates`): consecutive gates on the same qubit pair, plus the 1-qubit gates around them,
    collapse into one 4x4 matrix -> one memory pass instead of several.
  * specialised kernels: diagonal 1q (Z/S/T/RZ/P), multi-controlled X (CNOT/Toffoli/MCX = pure swaps), multi-controlled
    phase (CZ/CCZ/CP), SWAP, generic multi-controlled 1q (CRZ, CU...).
  * shots: |psi|^2 -> cumulative sum -> binary search of every shot on the device; only the shot indices are copied back.
  * Kraus channels: reduced density matrix of the target qubit(s) reduced on the device, branch drawn on the host,
    branch applied on the device (trajectory method).
"""
import os

import numpy as np
from core_engine import guards

_cp = None
_mod = None
_status = "not loaded"
_tested = False
_BLOCK = 256


# ----------------------------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------------------------
def _source():
    return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "native_cuda", "qcore_cuda.cu")).read()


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
        _mod = cp.RawModule(code=_source(), options=("--std=c++14",))
        _cp = cp
        _status = "CUDA device found (GPU-vs-NumPy self-test runs on first use)"
    except Exception as e:                                   # pragma: no cover
        _mod = None
        _status = f"unavailable ({e})"


def available():
    return _mod is not None


def _install_for_testing(fake_cp, fake_mod):
    """tests/test_cuda_backend.py injects a CPU stand-in for CuPy; never used in production."""
    global _cp, _mod, _status, _tested
    _cp, _mod, _status, _tested = fake_cp, fake_mod, "TEST STAND-IN (CPU)", False


def _uninstall_for_testing():
    global _cp, _mod, _status, _tested
    _cp, _mod, _status, _tested = None, None, "not loaded", False
    _load()


def info():
    from core_engine import cpp_backend
    cpu = "C++ core" if cpp_backend.available() else "NumPy"
    return {"available": available(), "status": _status, "tested_on_hardware": False,
            "kernel_logic_verified_on_cpu_shim": True, "fallback_engine": cpu,
            "engine_for_run_circuit": "cuda" if available() else cpu}


# ----------------------------------------------------------------------------------------------------------------
# gate library + 2-qubit fusion (hardware independent, fully tested)
# ----------------------------------------------------------------------------------------------------------------
_I2 = np.eye(2, dtype=complex)
_SWAP4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def gate_matrix(name, params=()):
    from noise_channel.pulse_noise import _GATE_1Q, _GATE_2Q
    if name in _GATE_1Q:
        return np.asarray(_GATE_1Q[name](tuple(params)), dtype=complex)
    if name in _GATE_2Q:
        return np.asarray(_GATE_2Q[name](tuple(params)), dtype=complex)
    raise ValueError(f"gate '{name}' has no matrix (dynamic op in a unitary-only path?)")


def fuse_gates(ops):
    """Fuse a unitary op list [(name, qubits, params)] into [('m1', (q,), U2) | ('m2', (a, b), U4)].
    Gates on the same unordered qubit pair merge into one 4x4 (U4 acts in |a b> order); 1-qubit gates adjacent to a
    2-qubit block are absorbed into it, leftover 1-qubit runs become one 2x2.  Gate order per qubit is preserved."""
    out, pending, blocks, qblock = [], {}, {}, {}

    def flush_block(key):
        a, b, M = blocks.pop(key)
        qblock.pop(a)
        qblock.pop(b)
        out.append(("m2", (a, b), M))

    for name, qs, ps in ops:
        U = gate_matrix(name, ps)
        if len(qs) == 1:
            q = qs[0]
            if q in qblock:
                blk = blocks[qblock[q]]
                blk[2] = (np.kron(U, _I2) if q == blk[0] else np.kron(_I2, U)) @ blk[2]
            else:
                pending[q] = U @ pending.get(q, _I2)
        elif len(qs) == 2:
            a, b = qs
            key = frozenset(qs)
            if qblock.get(a) == key and qblock.get(b) == key:
                blk = blocks[key]
                G = U if (a, b) == (blk[0], blk[1]) else _SWAP4 @ U @ _SWAP4
                blk[2] = G @ blk[2]
            else:
                for q in (a, b):
                    if q in qblock:
                        flush_block(qblock[q])
                M = U @ np.kron(pending.pop(a, _I2), pending.pop(b, _I2))
                blocks[key] = [a, b, M]
                qblock[a] = qblock[b] = key
        else:
            raise ValueError("fusion supports 1- and 2-qubit gates (3-qubit gates are expanded on circuit.add)")
    for key in list(blocks):
        flush_block(key)
    for q, M in pending.items():
        out.append(("m1", (q,), M))
    return out


def fusion_stats(ops, fused):
    return {"gates_in": len(ops), "launches_out": len(fused), "saved": len(ops) - len(fused)}


# ----------------------------------------------------------------------------------------------------------------
# shared state API
# ----------------------------------------------------------------------------------------------------------------
def _check_label(label, n):
    if len(label) != n or set(label) - set("IXYZ"):
        raise ValueError(f"Pauli label must be {n} characters from IXYZ")


class _StateAPI:
    """Everything above the primitives is shared by GPUState and CPUState."""

    def _chk(self, *qs):
        guards.qubits(qs, self.n)

    def apply_1q(self, gate, q):
        self._chk(q)
        g = np.ascontiguousarray(gate, dtype=complex)
        if g.shape != (2, 2):
            raise ValueError("1q gate must be 2x2")
        if g[0, 1] == 0 and g[1, 0] == 0:
            self._kdiag(g[0, 0], g[1, 1], q)
        else:
            self._k1(g, q)

    def apply_2q(self, gate, q0, q1):
        self._chk(q0, q1)
        g = np.ascontiguousarray(gate, dtype=complex)
        if g.shape != (4, 4):
            raise ValueError("2q gate must be 4x4")
        self._k2(g, q0, q1)

    def apply_mcx(self, controls, target):
        self._chk(*controls, target)
        self._kmcx(target, list(controls))

    def apply_toffoli(self, c1, c2, t):
        self.apply_mcx([c1, c2], t)

    def apply_mc_phase(self, qubits, phase):
        self._chk(*qubits)
        self._kmcph(list(qubits), complex(phase))

    def apply_mc_1q(self, gate, controls, target):
        self._chk(*controls, target)
        g = np.ascontiguousarray(gate, dtype=complex)
        guards.gate_shape(g, 1)                       # the kernel reads exactly 4 elements
        self._kmc1(g, target, list(controls))

    def apply_cu(self, gate, control, target):
        """Controlled arbitrary 1q unitary (CRZ, CRX, CU ...)."""
        self.apply_mc_1q(gate, [control], target)

    def apply_swap(self, a, b):
        self._chk(a, b)
        self._kswap(a, b)

    def apply_unitary_matrix(self, U, qubits):
        U = np.asarray(U, dtype=complex)
        if len(qubits) == 1:
            self.apply_1q(U, qubits[0])
        elif len(qubits) == 2:
            self.apply_2q(U, *qubits)
        else:
            raise ValueError("only 1- and 2-qubit matrices are supported (3-qubit gates are decomposed upstream)")

    def apply_op(self, name, qs, params=()):
        """Dispatch a circuit op to the cheapest kernel."""
        if name == "cnot":
            self.apply_mcx([qs[0]], qs[1])
        elif name == "cz":
            self.apply_mc_phase(qs, -1.0)
        elif name == "cphase":
            self.apply_mc_phase(qs, np.exp(1j * params[0]))
        elif name == "swap":
            self.apply_swap(*qs)
        else:
            self.apply_unitary_matrix(gate_matrix(name, params), list(qs))

    def apply_kraus(self, ops, qubits, rng):
        """Draw one Kraus branch with probability tr(K rho K^dag) (rho = reduced state of `qubits`) and apply it."""
        if len(qubits) not in (1, 2):
            raise ValueError("Kraus channels on 1 or 2 qubits are supported")
        self._chk(*qubits)
        ops = [np.asarray(K, dtype=complex) for K in ops]
        rho = self._rdm(list(qubits))
        w = np.array([float(np.real(np.trace(K @ rho @ K.conj().T))) for K in ops])
        if w.sum() <= 0 or abs(w.sum() - 1.0) > 1e-6:
            raise ValueError(f"Kraus operators are not trace preserving on this state (sum of weights = {w.sum():.6g})")
        k = int(rng.choice(len(ops), p=w / w.sum()))
        self.apply_unitary_matrix(ops[k] / np.sqrt(w[k]), list(qubits))
        return k

    def probability_of_one(self, q):
        self._chk(q)
        return self._prob_one(q)

    def measure_qubit(self, q, rng):
        p1 = min(max(self.probability_of_one(q), 0.0), 1.0)
        outcome = 1 if rng.random() < p1 else 0
        pk = p1 if outcome else 1.0 - p1
        if pk <= 0:
            raise RuntimeError("measurement outcome with zero probability")
        self._collapse(q, outcome, pk)
        return outcome

    def reset_qubit(self, q, rng):
        if self.measure_qubit(q, rng):
            self.apply_1q(gate_matrix("x"), q)

    def sample_counts(self, shots, seed=None):
        idx = self.sample_indices(int(shots), seed)
        vals, freq = np.unique(idx, return_counts=True)
        return {format(int(v), f"0{self.n}b"): int(c) for v, c in zip(vals, freq)}


# ----------------------------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------------------------
class GPUState(_StateAPI):
    BLOCK = _BLOCK
    engine = "cuda"

    def __init__(self, n_qubits):
        if not available():
            raise RuntimeError(f"GPU backend not available: {_status}")
        self.n = int(n_qubits)
        if not 2 <= self.n <= 40:
            raise ValueError("GPUState needs 2 <= n_qubits <= 40")
        try:                                           # free device memory, when CuPy can report it
            free = _cp.cuda.Device().mem_info[0]
        except AttributeError:
            free = None
        if free is not None:
            guards.require_memory(16 << self.n, f"a {self.n}-qubit GPU statevector", available=free)
        self.dev = _cp.zeros(1 << self.n, dtype=_cp.complex128)
        self.dev[0] = 1.0
        global _tested
        if not _tested:
            _tested = True
            try:
                self_test()
            except Exception:
                _tested = False
                raise

    def _launch(self, name, items, *args):
        grid = max(1, min((items + self.BLOCK - 1) // self.BLOCK, 1 << 16))
        _mod.get_function(name)((grid,), (self.BLOCK,), args)

    @staticmethod
    def _m(M):
        return _cp.asarray(np.ascontiguousarray(M, dtype=complex))

    def _bp(self, q):
        return np.int32(self.n - 1 - q)

    def _mask(self, q):
        return 1 << (self.n - 1 - q)

    def _k1(self, g, q):
        self._launch("apply_1q", 1 << (self.n - 1), self.dev, self._m(g), self._bp(q), np.int64(1 << (self.n - 1)))

    def _kdiag(self, d0, d1, q):
        self._launch("apply_diag_1q", 1 << self.n, self.dev, np.float64(d0.real), np.float64(d0.imag),
                     np.float64(d1.real), np.float64(d1.imag), self._bp(q), np.int64(1 << self.n))

    def _k2(self, g, q0, q1):
        p0, p1 = self.n - 1 - q0, self.n - 1 - q1
        self._launch("apply_2q", 1 << (self.n - 2), self.dev, self._m(g), np.int32(min(p0, p1)), np.int32(max(p0, p1)),
                     np.int32(1 if p0 > p1 else 0), np.int64(1 << (self.n - 2)))

    def _kmc1(self, g, t, ctrls):
        cnt = 1 << (self.n - 1 - len(ctrls))
        self._launch("apply_mc_1q", cnt, self.dev, self._m(g), np.uint64(self._mask(t)),
                     np.uint64(sum(self._mask(c) for c in ctrls)), np.int64(cnt))

    def _kmcx(self, t, ctrls):
        cnt = 1 << (self.n - 1 - len(ctrls))
        self._launch("apply_mcx", cnt, self.dev, np.uint64(self._mask(t)),
                     np.uint64(sum(self._mask(c) for c in ctrls)), np.int64(cnt))

    def _kmcph(self, qubits, phase):
        m = sum(self._mask(q) for q in qubits)
        cnt = 1 << (self.n - len(qubits))
        self._launch("apply_mc_phase", cnt, self.dev, np.float64(phase.real), np.float64(phase.imag),
                     np.uint64(m), np.int64(cnt))

    def _kswap(self, a, b):
        cnt = 1 << (self.n - 2)
        self._launch("apply_swap", cnt, self.dev, np.uint64(self._mask(a)), np.uint64(self._mask(b)), np.int64(cnt))

    def _rdm(self, qubits):
        out = _cp.zeros(2 * (1 << (2 * len(qubits))), dtype=_cp.float64)
        if len(qubits) == 1:
            self._launch("rdm_1q", 1 << (self.n - 1), self.dev, self._bp(qubits[0]), np.int64(1 << (self.n - 1)), out)
            d = 2
        else:
            q0, q1 = qubits
            p0, p1 = self.n - 1 - q0, self.n - 1 - q1
            self._launch("rdm_2q", 1 << (self.n - 2), self.dev, np.int32(min(p0, p1)), np.int32(max(p0, p1)),
                         np.int32(1 if p0 > p1 else 0), np.int64(1 << (self.n - 2)), out)
            d = 4
        h = _cp.asnumpy(out)
        return (h[0::2] + 1j * h[1::2]).reshape(d, d)

    def _prob_one(self, q):
        out = _cp.zeros(1, dtype=_cp.float64)
        self._launch("prob_one", 1 << (self.n - 1), self.dev, self._bp(q), np.int64(1 << (self.n - 1)), out)
        return float(_cp.asnumpy(out)[0])

    def _collapse(self, q, outcome, pk):
        self._launch("collapse", 1 << (self.n - 1), self.dev, self._bp(q), np.int32(outcome),
                     np.float64(1.0 / np.sqrt(pk)), np.int64(1 << (self.n - 1)))

    def probabilities_device(self):
        p = _cp.empty(1 << self.n, dtype=_cp.float64)
        self._launch("abs2", 1 << self.n, self.dev, p, np.int64(1 << self.n))
        return p

    def probabilities(self):
        return _cp.asnumpy(self.probabilities_device())

    def sample_indices(self, shots, seed=None):
        """Binary search of every shot in the device CDF; only `shots` int64 values travel back to the host."""
        cdf = _cp.cumsum(self.probabilities_device())
        u = _cp.random.default_rng(seed).random(shots)
        out = _cp.empty(shots, dtype=_cp.int64)
        self._launch("sample_cdf", shots, cdf, np.int64(1 << self.n), u, np.int64(shots), out)
        return _cp.asnumpy(out)

    def pauli_expectation(self, label):
        _check_label(label, self.n)                   # a bad mask would read out of bounds on the device
        x = z = ny = 0
        for q, c in enumerate(label):
            bit = 1 << (self.n - 1 - q)
            if c == "X":
                x |= bit
            elif c == "Z":
                z |= bit
            elif c == "Y":
                x |= bit
                z |= bit
                ny += 1
        dim = 1 << self.n
        re = _cp.empty(dim, dtype=_cp.float64)
        im = _cp.empty(dim, dtype=_cp.float64)
        self._launch("pauli_terms", dim, self.dev, re, im, np.uint64(x), np.uint64(z), np.int64(dim))
        val = complex(float(re.sum()), float(im.sum())) * (1j ** (ny % 4))
        return val.real

    def to_host(self):
        return _cp.asnumpy(self.dev)

    def clone(self):
        c = GPUState.__new__(GPUState)
        c.n, c.dev = self.n, self.dev.copy()
        return c


def self_test():
    """GPU kernels vs NumPy on a random 6-qubit state; raises (and the GPU engine stays unused) on any mismatch."""
    rng = np.random.default_rng(0)
    n = 6
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    ref = CPUState(n, vector=psi.copy(), force_numpy=True)
    st = GPUState.__new__(GPUState)
    st.n, st.dev = n, _cp.asarray(psi)
    seq = [("apply_1q", (gate_matrix("ry", (0.9,)), 2)), ("apply_2q", (gate_matrix("cnot"), 4, 1)),
           ("apply_mcx", ([0, 3], 5)), ("apply_mc_phase", ([1, 2, 4], np.exp(0.4j))), ("apply_swap", (0, 5)),
           ("apply_1q", (gate_matrix("rz", (0.3,)), 3)), ("apply_cu", (gate_matrix("ry", (1.2,)), 5, 0))]
    for name, args in seq:
        getattr(st, name)(*args)
        getattr(ref, name)(*args)
    if not np.allclose(st.to_host(), ref.to_host(), atol=1e-10):
        raise RuntimeError("CUDA kernels disagree with NumPy: GPU backend must not be used")
    if abs(st.probability_of_one(2) - ref.probability_of_one(2)) > 1e-10:
        raise RuntimeError("CUDA reduction kernel disagrees with NumPy: GPU backend must not be used")


# ----------------------------------------------------------------------------------------------------------------
# CPU fallback with the identical API  (_qcore_cpp when built, otherwise NumPy)
# ----------------------------------------------------------------------------------------------------------------
def _np_holes(count, holes_mask):
    """NumPy twin of the kernels' insert_holes over x = 0..count-1."""
    x = np.arange(count, dtype=np.int64)
    m = holes_mask
    while m:
        low = (m & -m) - 1
        x = ((x & ~low) << 1) | (x & low)
        m &= m - 1
    return x


class CPUState(_StateAPI):
    def __init__(self, n_qubits, vector=None, force_numpy=False):
        from core_engine import cpp_backend
        self.n = guards.qubit_count(n_qubits)
        if vector is not None and np.size(vector) != (1 << self.n):
            raise ValueError("vector length must be 2**n_qubits")
        if vector is None:
            guards.require_memory(16 << self.n, f"a {self.n}-qubit dense statevector")
            self.v = np.zeros(1 << self.n, dtype=np.complex128)
            self.v[0] = 1.0
        else:
            self.v = np.ascontiguousarray(vector, dtype=np.complex128)
        self._cpp = cpp_backend if (cpp_backend.available() and not force_numpy) else None
        self.engine = "cpp" if self._cpp else "numpy"

    def _mask(self, q):
        return 1 << (self.n - 1 - q)

    def _k1(self, g, q):
        if self._cpp and self.n >= 2:
            self._cpp.apply_1q(self.v, g, q, self.n)
            return
        t = self.v.reshape(1 << q, 2, -1)
        a, b = t[:, 0, :].copy(), t[:, 1, :].copy()
        t[:, 0, :] = g[0, 0] * a + g[0, 1] * b
        t[:, 1, :] = g[1, 0] * a + g[1, 1] * b

    def _kdiag(self, d0, d1, q):
        t = self.v.reshape(1 << q, 2, -1)
        t[:, 0, :] *= d0
        t[:, 1, :] *= d1

    def _k2(self, g, q0, q1):
        if self._cpp and self.n >= 2:
            self._cpp.apply_2q(self.v, g, q0, q1, self.n)
            return
        t = np.moveaxis(self.v.reshape([2] * self.n), [q0, q1], [0, 1])
        shp = t.shape
        res = (g @ t.reshape(4, -1)).reshape(shp)
        self.v[:] = np.moveaxis(res, [0, 1], [q0, q1]).reshape(-1)

    def _kmc1(self, g, t, ctrls):
        tm = self._mask(t)
        cm = sum(self._mask(c) for c in ctrls)
        x = _np_holes(1 << (self.n - 1 - len(ctrls)), tm | cm)
        i0 = x | cm
        i1 = i0 | tm
        a, b = self.v[i0].copy(), self.v[i1].copy()
        self.v[i0] = g[0, 0] * a + g[0, 1] * b
        self.v[i1] = g[1, 0] * a + g[1, 1] * b

    def _kmcx(self, t, ctrls):
        tm = self._mask(t)
        cm = sum(self._mask(c) for c in ctrls)
        x = _np_holes(1 << (self.n - 1 - len(ctrls)), tm | cm)
        i0 = x | cm
        i1 = i0 | tm
        tmp = self.v[i0].copy()
        self.v[i0] = self.v[i1]
        self.v[i1] = tmp

    def _kmcph(self, qubits, phase):
        m = sum(self._mask(q) for q in qubits)
        i = _np_holes(1 << (self.n - len(qubits)), m) | m
        self.v[i] *= phase

    def _kswap(self, a, b):
        am, bm = self._mask(a), self._mask(b)
        x = _np_holes(1 << (self.n - 2), am | bm)
        i, j = x | am, x | bm
        tmp = self.v[i].copy()
        self.v[i] = self.v[j]
        self.v[j] = tmp

    def _rdm(self, qubits):
        t = np.moveaxis(self.v.reshape([2] * self.n), qubits, list(range(len(qubits)))).reshape(1 << len(qubits), -1)
        return t @ t.conj().T

    def _prob_one(self, q):
        t = self.v.reshape(1 << q, 2, -1)
        return float(np.sum(np.abs(t[:, 1, :]) ** 2))

    def _collapse(self, q, outcome, pk):
        t = self.v.reshape(1 << q, 2, -1)
        t[:, 1 - outcome, :] = 0.0
        self.v /= np.sqrt(pk)

    def probabilities(self):
        return np.abs(self.v) ** 2

    def sample_indices(self, shots, seed=None):
        p = self.probabilities()
        cdf = np.cumsum(p)
        u = np.random.default_rng(seed).random(shots)
        return np.minimum(np.searchsorted(cdf, u * cdf[-1], side="right"), len(p) - 1).astype(np.int64)

    def pauli_expectation(self, label):
        _check_label(label, self.n)
        P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
        out = self.v.reshape([2] * self.n)
        for q, c in enumerate(label):
            if c != "I":
                out = np.moveaxis(np.tensordot(P[c], out, axes=([1], [q])), 0, q)
        return float(np.real(np.vdot(self.v, out.reshape(-1))))

    def to_host(self):
        return self.v.copy()

    def clone(self):
        c = CPUState.__new__(CPUState)
        c.n, c.v, c._cpp, c.engine = self.n, self.v.copy(), self._cpp, self.engine
        return c


def create_state(n_qubits, prefer="auto"):
    """GPUState when a working GPU is present (and prefer allows), otherwise CPUState (C++ core, else NumPy)."""
    global _status
    if prefer not in ("auto", "cuda", "cpu"):
        raise ValueError("prefer must be 'auto', 'cuda' or 'cpu'")
    if prefer == "cuda" and not available():
        raise RuntimeError(f"GPU backend not available: {_status}")
    if prefer != "cpu" and available() and n_qubits >= 2:
        try:
            return GPUState(n_qubits)
        except Exception as e:                      # failed self-test, OOM, driver error -> fall back
            if prefer == "cuda":
                raise
            _status = f"GPU disabled after error: {e}"
    return CPUState(n_qubits)


# ----------------------------------------------------------------------------------------------------------------
# circuit execution
# ----------------------------------------------------------------------------------------------------------------
def _apply_ops(st, ops, fuse):
    stats = {"gates_in": len(ops), "launches_out": len(ops), "saved": 0}
    if fuse:
        fused = fuse_gates(ops)
        stats = fusion_stats(ops, fused)
        for _kind, qs, M in fused:
            st.apply_unitary_matrix(M, list(qs))
    else:
        for name, qs, ps in ops:
            st.apply_op(name, qs, ps)
    return stats


def run_circuit(circuit, shots=1024, seed=None, fuse=True, prefer="auto", noise=None, trajectories=None):
    """Run a QuantumCircuit on the GPU (or the CPU fallback) and return counts.
    noise: a noise_channel.kraus.NoiseModel -> Monte-Carlo trajectories with Kraus channels on the device.
    Dynamic circuits (measure/reset/if) run one collapsed trajectory per shot."""
    if shots < 1:
        raise ValueError("shots must be >= 1")
    rng = np.random.default_rng(seed)
    n = circuit.n_qubits
    st = create_state(n, prefer)
    res = {"backend": st.engine, "shots": shots, "n_qubits": n}
    if circuit.has_dynamic:
        if noise is not None:           # noisy dynamic circuits run on the CPU trajectory engine (GPU kernels not used)
            from core_engine.dynamic import execute
            r = execute(circuit, shots=shots, backend="statevector", seed=seed, noise=noise)
            r.update(backend="cpu-trajectories", note="noisy dynamic circuits are executed by core_engine.dynamic, not on the GPU")
            return r
        res.update(_run_dynamic(circuit, st, shots, rng))
        return res
    if noise is None:
        res["fusion"] = _apply_ops(st, circuit.ops, fuse)
        res["counts"] = st.sample_counts(shots, seed)
        return res
    steps = noise.compile_circuit(circuit)
    T = min(shots, 100) if trajectories is None else guards.as_index(trajectories, "trajectories")
    if T < 1:
        raise ValueError("trajectories must be >= 1")
    per, extra = divmod(shots, T)
    counts = {}
    for t in range(T):
        s = create_state(n, prefer) if t else st
        for kind, obj, qs in steps:
            if kind == "unitary":
                s.apply_unitary_matrix(obj, list(qs))
            else:
                s.apply_kraus(obj, list(qs), rng)
        m = per + (1 if t < extra else 0)
        if m:
            for k, v in s.sample_counts(m, int(rng.integers(1 << 62))).items():
                counts[k] = counts.get(k, 0) + v
    if noise.has_readout():
        from core_engine.measurement_channel import apply_readout_error
        ro = noise.readout_for(n)
        counts = apply_readout_error(counts, [ro[q].p01 if ro[q] else 0.0 for q in range(n)],
                                     [ro[q].p10 if ro[q] else 0.0 for q in range(n)],
                                     seed=int(rng.integers(1 << 62)))
    res.update(counts=counts, trajectories=T, noise_model=noise.name)
    return res


def _run_dynamic(circuit, st, shots, rng):
    from core_engine.dynamic import split_prefix, cond_truth

    def run(ops, s, c):
        for name, qs, ps in ops:
            if name == "measure":
                out = s.measure_qubit(qs[0], rng)
                c = (c & ~(1 << int(ps[0]))) | (out << int(ps[0]))
            elif name == "reset":
                s.reset_qubit(qs[0], rng)
            elif name == "if":
                c = run(ps[1] if cond_truth(ps[0], c) else ps[2], s, c)
            else:
                s.apply_op(name, qs, ps)
        return c

    prefix, rest = split_prefix(circuit.ops)
    _apply_ops(st, prefix, fuse=True)
    ncl = circuit.n_clbits
    width = ncl if ncl else circuit.n_qubits
    counts = {}
    for _ in range(shots):
        s = st.clone()
        c = run(rest, s, 0)
        key = c if ncl else int(s.sample_indices(1, int(rng.integers(1 << 62)))[0])
        k = format(int(key), f"0{width}b")
        counts[k] = counts.get(k, 0) + 1
    return {"counts": counts, "method": "monte-carlo", "n_clbits": ncl}


_load()
