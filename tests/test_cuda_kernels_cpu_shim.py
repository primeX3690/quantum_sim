"""Compiles core_engine/native_cuda/qcore_cuda.cu UNCHANGED with g++ through cuda_cpu_shim.h and checks every kernel against
independent NumPy references, for several (grid, block) configurations (exercises the grid-stride loops).
Validates the kernel LOGIC on a CPU; it does not run on a GPU."""
import ctypes, os, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
CUDA_DIR = os.path.join(HERE, "core_engine", "native_cuda")
_lib = None


def lib():
    global _lib
    if _lib is None:
        if shutil.which("g++") is None:
            return None
        out = os.path.join(tempfile.mkdtemp(), "shim.so")
        subprocess.run(["g++", "-O2", "-std=c++14", "-fPIC", "-shared", "-o", out,
                        os.path.join(CUDA_DIR, "cuda_shim_harness.cpp")], check=True)
        _lib = ctypes.CDLL(out)
    return _lib


def P(a): return a.ctypes.data_as(ctypes.c_void_p)
CFG = [(1, 1), (3, 5), (8, 16), (64, 64)]              # (grid, block): tiny grids force many grid-stride iterations
I, LL, D = ctypes.c_int, ctypes.c_longlong, ctypes.c_double
ULL = ctypes.c_ulonglong


def rand_state(n, seed):
    r = np.random.default_rng(seed)
    v = r.normal(size=1 << n) + 1j * r.normal(size=1 << n)
    return np.ascontiguousarray(v / np.linalg.norm(v))


def rand_unitary(k, seed):
    r = np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.normal(size=(1 << k, 1 << k)) + 1j * r.normal(size=(1 << k, 1 << k)))
    return np.ascontiguousarray(q)


def ref_apply(psi, U, qubits, n):
    """Independent reference: qubit 0 = MSB; U indexed in |q_qubits[0] q_qubits[1]...> order."""
    k = len(qubits)
    t = psi.reshape([2] * n)
    t = np.moveaxis(t, qubits, list(range(k))).reshape(1 << k, -1)
    t = (U @ t).reshape([2] * n)
    return np.moveaxis(t, list(range(k)), qubits).reshape(-1)


def bitpos(q, n): return n - 1 - q
def mask(q, n): return 1 << bitpos(q, n)


def test_apply_1q_and_diag():
    L = lib()
    if L is None: return
    n = 7
    for grid, block in CFG:
        for q in (0, 3, 6):
            psi = rand_state(n, q); U = rand_unitary(1, q + 10)
            s = psi.copy()
            L.h_apply_1q(P(s), P(U), I(bitpos(q, n)), LL(1 << (n - 1)), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, U, [q], n)).max() < 1e-13
            d0, d1 = np.exp(0.3j), np.exp(-1.1j)
            s = psi.copy()
            L.h_apply_diag_1q(P(s), D(d0.real), D(d0.imag), D(d1.real), D(d1.imag), I(bitpos(q, n)), LL(1 << n), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, np.diag([d0, d1]), [q], n)).max() < 1e-13


def test_apply_2q_all_orderings():
    L = lib()
    if L is None: return
    n = 6
    for grid, block in CFG:
        for q0, q1 in ((0, 1), (1, 0), (2, 5), (5, 2), (0, 5), (4, 3)):
            psi = rand_state(n, q0 * 7 + q1); U = rand_unitary(2, q0 + 3 * q1)
            p0, p1 = bitpos(q0, n), bitpos(q1, n)
            s = psi.copy()
            L.h_apply_2q(P(s), P(U), I(min(p0, p1)), I(max(p0, p1)), I(1 if p0 > p1 else 0), LL(1 << (n - 2)), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, U, [q0, q1], n)).max() < 1e-13, (q0, q1)


def _controlled(U, nctrl):
    k = nctrl + 1
    M = np.eye(1 << k, dtype=complex)
    M[-2:, -2:] = U
    return M


def test_multi_controlled_kernels():
    L = lib()
    if L is None: return
    n = 7
    cases = [(3, [0]), (0, [6]), (2, [5, 1]), (6, [0, 1, 2]), (4, [0, 1, 2, 3, 5])]
    for grid, block in CFG:
        for t, ctrl in cases:
            psi = rand_state(n, t + len(ctrl)); U = rand_unitary(1, 5 + t)
            tm = mask(t, n); cm = sum(mask(c, n) for c in ctrl)
            cnt = 1 << (n - 1 - len(ctrl))
            s = psi.copy()
            L.h_apply_mc_1q(P(s), P(U), ULL(tm), ULL(cm), LL(cnt), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, _controlled(U, len(ctrl)), ctrl + [t], n)).max() < 1e-13, (t, ctrl)
            X = np.array([[0, 1], [1, 0]], dtype=complex)
            s = psi.copy()
            L.h_apply_mcx(P(s), ULL(tm), ULL(cm), LL(cnt), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, _controlled(X, len(ctrl)), ctrl + [t], n)).max() < 1e-13
            m = cm | tm
            ph = np.exp(0.77j)
            s = psi.copy()
            L.h_apply_mc_phase(P(s), D(ph.real), D(ph.imag), ULL(m), LL(1 << (n - bin(m).count("1"))), I(grid), I(block))
            Mp = np.eye(1 << (len(ctrl) + 1), dtype=complex); Mp[-1, -1] = ph
            assert np.abs(s - ref_apply(psi, Mp, ctrl + [t], n)).max() < 1e-13


def test_swap():
    L = lib()
    if L is None: return
    n = 6
    SW = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    for grid, block in CFG:
        for a, b in ((0, 1), (5, 0), (2, 4)):
            psi = rand_state(n, a + b)
            s = psi.copy()
            L.h_apply_swap(P(s), ULL(mask(a, n)), ULL(mask(b, n)), LL(1 << (n - 2)), I(grid), I(block))
            assert np.abs(s - ref_apply(psi, SW, [a, b], n)).max() < 1e-15


def test_probabilities_sampling_and_measurement():
    L = lib()
    if L is None: return
    n = 8
    psi = rand_state(n, 1)
    psi[17] = 0; psi[200] = 0; psi /= np.linalg.norm(psi)           # exact zeros must never be sampled
    for grid, block in CFG:
        p = np.zeros(1 << n)
        L.h_abs2(P(psi), P(p), LL(1 << n), I(grid), I(block))
        assert np.abs(p - np.abs(psi) ** 2).max() < 1e-16
        cdf = np.cumsum(p)
        shots = 60000
        u = np.random.default_rng(3).random(shots)
        out = np.zeros(shots, dtype=np.int64)
        L.h_sample_cdf(P(cdf), LL(1 << n), P(u), LL(shots), P(out), I(grid), I(block))
        assert (out >= 0).all() and (out < (1 << n)).all()
        assert not np.isin(out, [17, 200]).any()
        assert np.array_equal(out, np.minimum(np.searchsorted(cdf, u * cdf[-1], side="right"), (1 << n) - 1))
        freq = np.bincount(out, minlength=1 << n) / shots
        assert 0.5 * np.abs(freq - p).sum() < 0.04
        for q in (0, 4, 7):
            acc = np.zeros(1)
            L.h_prob_one(P(psi), I(bitpos(q, n)), LL(1 << (n - 1)), P(acc), I(grid), I(block))
            idx = np.arange(1 << n)
            assert abs(acc[0] - p[((idx >> bitpos(q, n)) & 1) == 1].sum()) < 1e-13
            for outcome in (0, 1):
                s = psi.copy()
                p1 = acc[0]
                pk = p1 if outcome else 1 - p1
                L.h_collapse(P(s), I(bitpos(q, n)), I(outcome), D(1 / np.sqrt(pk)), LL(1 << (n - 1)), I(grid), I(block))
                keep = (((idx >> bitpos(q, n)) & 1) == outcome)
                assert np.abs(s[~keep]).max() == 0
                assert abs(np.linalg.norm(s) - 1) < 1e-12


def test_reduced_density_matrices_and_pauli_terms():
    L = lib()
    if L is None: return
    n = 6
    for grid, block in CFG:
        psi = rand_state(n, 2)
        for q in (0, 3, 5):
            out = np.zeros(8)
            L.h_rdm_1q(P(psi), I(bitpos(q, n)), LL(1 << (n - 1)), P(out), I(grid), I(block))
            rho = (out[0::2] + 1j * out[1::2]).reshape(2, 2)
            t = np.moveaxis(psi.reshape([2] * n), q, 0).reshape(2, -1)
            assert np.abs(rho - t @ t.conj().T).max() < 1e-13
        for q0, q1 in ((0, 1), (4, 2), (1, 5)):
            out = np.zeros(32)
            p0, p1 = bitpos(q0, n), bitpos(q1, n)
            L.h_rdm_2q(P(psi), I(min(p0, p1)), I(max(p0, p1)), I(1 if p0 > p1 else 0), LL(1 << (n - 2)), P(out), I(grid), I(block))
            rho = (out[0::2] + 1j * out[1::2]).reshape(4, 4)
            t = np.moveaxis(psi.reshape([2] * n), [q0, q1], [0, 1]).reshape(4, -1)
            assert np.abs(rho - t @ t.conj().T).max() < 1e-13
        # <X0 Z2 Y4>
        xm = mask(0, n) | mask(4, n); zm = mask(2, n) | mask(4, n)
        re = np.zeros(1 << n); im = np.zeros(1 << n)
        L.h_pauli_terms(P(psi), P(re), P(im), ULL(xm), ULL(zm), LL(1 << n), I(grid), I(block))
        val = (re.sum() + 1j * im.sum()) * 1j
        Xm = np.array([[0, 1], [1, 0]]); Zm = np.diag([1, -1]); Ym = np.array([[0, -1j], [1j, 0]]); Id = np.eye(2)
        mats = [Xm, Id, Zm, Id, Ym, Id]
        full = mats[0]
        for m in mats[1:]:
            full = np.kron(full, m)
        assert abs(val - np.vdot(psi, full @ psi)) < 1e-12
