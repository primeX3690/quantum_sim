"""
reference_cross_check.py
------------------------
VALIDATION-ONLY (never imported by the engine).

An INDEPENDENT reference implementation of quantum circuit simulation, written
the "textbook" way and deliberately sharing NO code with core_engine/:

  * every gate matrix is re-derived here (rotations via eigendecomposition of
    the Pauli generator, not by copying core_engine/custom_gates.py)
  * circuits are simulated by building the FULL 2^n x 2^n unitary with
    Kronecker products (slow, memory hungry, but conceptually trivial, so it is
    easy to trust)
  * QFT is compared to the closed-form DFT matrix AND to numpy.fft
  * Grover / Deutsch-Jozsa are compared to closed-form formulas

It needs only NumPy, so anybody (e.g. a review committee) can run it in
seconds with no Qiskit installation:

    PYTHONPATH=. python3 validation/reference_cross_check.py

It writes validation/results/reference_cross_check.json, which
validation/make_validation_report.py turns into a table + chart.

HONEST SCOPE: this is a cross-check against an independent NumPy
implementation. It is NOT a Qiskit comparison. The Qiskit comparison lives in
validation/qiskit_cross_check.py (+ qiskit_report_runner.py) and needs
`pip install -r requirements-dev.txt`.

Convention: qubit 0 is the most-significant bit (leftmost Kronecker factor),
the same convention core_engine uses.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_engine.circuit import QuantumCircuit                      # noqa: E402
from core_engine.statevector import QuantumState                    # noqa: E402
from algorithms.qft import apply_qft                                # noqa: E402
from algorithms.grover_search import run_grover, optimal_iterations, grover_statevector  # noqa: E402
from algorithms.deutsch_jozsa import balanced_oracle_indices, run_deutsch_jozsa  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TOL = 1e-9

# --------------------------------------------------------------------------
# Independent gate library (re-derived, textbook definitions)
# --------------------------------------------------------------------------
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def _exp_pauli(P, theta):
    """exp(-i * theta/2 * P) via eigendecomposition (P Hermitian)."""
    w, v = np.linalg.eigh(P)
    return (v * np.exp(-1j * theta / 2 * w)) @ v.conj().T


def _ref_1q(name, params):
    s2 = 1 / np.sqrt(2)
    if name == "h":
        return s2 * np.array([[1, 1], [1, -1]], dtype=complex)
    if name == "x":
        return _X
    if name == "y":
        return _Y
    if name == "z":
        return _Z
    if name == "s":
        return np.diag([1, 1j]).astype(complex)
    if name == "sdg":
        return np.diag([1, -1j]).astype(complex)
    if name == "t":
        return np.diag([1, np.exp(1j * np.pi / 4)])
    if name == "tdg":
        return np.diag([1, np.exp(-1j * np.pi / 4)])
    if name == "sx":                      # principal sqrt of X: V with V@V = X
        w, v = np.linalg.eigh(_X)
        return (v * np.sqrt(w.astype(complex))) @ v.conj().T
    if name == "rx":
        return _exp_pauli(_X, params[0])
    if name == "ry":
        return _exp_pauli(_Y, params[0])
    if name == "rz":
        return _exp_pauli(_Z, params[0])
    if name == "p":
        return np.diag([1, np.exp(1j * params[0])])
    if name == "u3":                      # standard u3(theta, phi, lambda)
        th, ph, lam = params
        return np.array([[np.cos(th / 2), -np.exp(1j * lam) * np.sin(th / 2)],
                         [np.exp(1j * ph) * np.sin(th / 2),
                          np.exp(1j * (ph + lam)) * np.cos(th / 2)]], dtype=complex)
    raise KeyError(name)


def _embed_1q(g, q, n):
    mats = [_I] * n
    mats[q] = g
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _embed_2q_by_basis(kind, q0, q1, n, theta=0.0):
    """Build the 2-qubit gate as a permutation / diagonal on the FULL basis,
    index by index (no kron tricks) -- independent of how the engine does it."""
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        bits = [(idx >> (n - 1 - k)) & 1 for k in range(n)]
        a, b = bits[q0], bits[q1]
        amp, out_bits = 1.0 + 0j, list(bits)
        if kind == "cnot":                       # q0 control, q1 target
            if a == 1:
                out_bits[q1] = 1 - b
        elif kind == "cz":
            if a == 1 and b == 1:
                amp = -1
        elif kind == "cphase":
            if a == 1 and b == 1:
                amp = np.exp(1j * theta)
        elif kind == "swap":
            out_bits[q0], out_bits[q1] = b, a
        elif kind == "iswap":
            if a != b:
                out_bits[q0], out_bits[q1] = b, a
                amp = 1j
        else:
            raise KeyError(kind)
        out = 0
        for bit in out_bits:
            out = (out << 1) | bit
        U[out, idx] += amp
    return U


def reference_statevector(n, ops):
    """Full-unitary reference simulation. ops = [(name, qubits, params)]."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    for name, qs, params in ops:
        if len(qs) == 1:
            U = _embed_1q(_ref_1q(name, params), qs[0], n)
        else:
            U = _embed_2q_by_basis(name, qs[0], qs[1], n, params[0] if params else 0.0)
        psi = U @ psi
    return psi


# --------------------------------------------------------------------------
# Comparison helpers
# --------------------------------------------------------------------------
def compare_states(a, b):
    """(fidelity, max |amp diff| after removing the unobservable global phase)."""
    ov = np.vdot(a, b)
    fid = float(abs(ov) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))
    phase = ov / abs(ov) if abs(ov) > 1e-12 else 1.0
    return fid, float(np.max(np.abs(a * phase - b)))


def _row(category, name, n, backend, fid, err, seconds, extra=None):
    r = {"category": category, "name": name, "n_qubits": n, "backend": backend,
         "fidelity": fid, "max_amp_error": err, "tolerance": TOL,
         "passed": bool(err < TOL), "seconds": seconds}
    if extra:
        r.update(extra)
    return r


def _engine_sv(qc, backend):
    if backend == "statevector":
        return qc.statevector()
    return qc._run_mps().to_statevector(max_qubits=24)


def _random_ops(n, depth, rng):
    one = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]
    rot = ["rx", "ry", "rz", "p"]
    two = ["cnot", "cz", "swap", "iswap"]
    ops = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.35:
            ops.append((str(rng.choice(one)), (int(rng.integers(n)),), ()))
        elif r < 0.55:
            ops.append((str(rng.choice(rot)), (int(rng.integers(n)),), (float(rng.uniform(-np.pi, np.pi)),)))
        elif r < 0.62:
            ops.append(("u3", (int(rng.integers(n)),), tuple(float(x) for x in rng.uniform(-np.pi, np.pi, 3))))
        elif r < 0.70 and n >= 2:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(("cphase", (int(a), int(b)), (float(rng.uniform(-np.pi, np.pi)),)))
        elif n >= 2:
            a, b = rng.choice(n, 2, replace=False)      # NON-adjacent pairs included
            ops.append((str(rng.choice(two)), (int(a), int(b)), ()))
    return ops


def _circuit_from_ops(n, ops):
    qc = QuantumCircuit(n)
    for name, qs, params in ops:
        qc.add(name, qs, params)
    return qc


# --------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------
def check_named_states():
    rows = []
    for backend in ("statevector", "mps"):
        for n in (2, 3, 4, 6, 8, 10):
            ops = [("h", (0,), ())] + [("cnot", (i, i + 1), ()) for i in range(n - 1)]
            t0 = time.perf_counter()
            mine = _engine_sv(_circuit_from_ops(n, ops), backend)
            dt = time.perf_counter() - t0
            fid, err = compare_states(mine, reference_statevector(n, ops))
            rows.append(_row("Entangled states", f"GHZ-{n}" if n > 2 else "Bell", n, backend, fid, err, dt))
    return rows


def check_random_circuits(seeds=20):
    rows = []
    rng = np.random.default_rng(2026)
    for backend in ("statevector", "mps"):
        for k in range(seeds):
            n = int(rng.integers(3, 9))
            ops = _random_ops(n, 60, rng)
            t0 = time.perf_counter()
            mine = _engine_sv(_circuit_from_ops(n, ops), backend)
            dt = time.perf_counter() - t0
            fid, err = compare_states(mine, reference_statevector(n, ops))
            rows.append(_row("Random circuits (all gates, non-adjacent)",
                             f"random #{k} ({n}q, 60 gates)", n, backend, fid, err, dt))
    return rows


def check_toffoli():
    rows = []
    T = np.eye(8, dtype=complex)
    T[6, 6] = T[7, 7] = 0
    T[6, 7] = T[7, 6] = 1
    worst = 0.0
    for basis in range(8):
        qc = QuantumCircuit(3)
        for k in range(3):
            if (basis >> (2 - k)) & 1:
                qc.x(k)
        qc.ccx(0, 1, 2)
        mine = qc.statevector()
        exp = T[:, basis]
        worst = max(worst, float(np.max(np.abs(mine - exp))))
    rows.append(_row("Toffoli (ccx)", "all 8 basis inputs vs 8x8 matrix", 3, "statevector",
                     1.0 - worst, worst, 0.0))
    return rows


def check_qft():
    rows = []
    rng = np.random.default_rng(7)
    for n in range(2, 9):
        N = 2 ** n
        omega = np.exp(2j * np.pi / N)
        F = omega ** np.outer(np.arange(N), np.arange(N)) / np.sqrt(N)    # closed form
        worst_dft, worst_fft = 0.0, 0.0
        t0 = time.perf_counter()
        for _ in range(5):
            v = rng.normal(size=N) + 1j * rng.normal(size=N)
            v /= np.linalg.norm(v)
            qs = QuantumState(n)
            qs.state = v.copy()
            apply_qft(qs)
            worst_dft = max(worst_dft, float(np.max(np.abs(qs.state - F @ v))))
            # numpy.fft: QFT uses e^{+2 pi i jk/N}  ==  N * ifft / sqrt(N)
            worst_fft = max(worst_fft, float(np.max(np.abs(qs.state - np.fft.ifft(v) * np.sqrt(N)))))
        dt = time.perf_counter() - t0
        rows.append(_row("QFT", f"QFT-{n} vs closed-form DFT matrix", n, "statevector",
                         1 - worst_dft, worst_dft, dt))
        rows.append(_row("QFT", f"QFT-{n} vs numpy.fft.ifft", n, "statevector",
                         1 - worst_fft, worst_fft, dt))
    return rows


def check_grover():
    rows = []
    for n, target in ((3, 5), (4, 9), (6, 37), (8, 200)):
        N = 2 ** n
        iters = optimal_iterations(n)
        theta = np.arcsin(1 / np.sqrt(N))
        p_t = np.sin((2 * iters + 1) * theta) ** 2           # closed-form success probability
        exp = np.full(N, (1 - p_t) / (N - 1))
        exp[target] = p_t
        # (a) full-precision engine state vs closed form
        mine = np.abs(grover_statevector(n, target, iters)) ** 2
        err = float(np.max(np.abs(mine - exp)))
        rows.append(_row("Grover", f"n={n}, target={target}, {iters} iters vs sin^2((2k+1)theta)",
                         n, "statevector", 1 - err, err, 0.0))
        # (b) the public run_grover() dict is rounded to 6 decimals by design -> 1e-6 tolerance
        pub = run_grover(n, target, iters)
        pub_p = np.array([pub.get(format(i, f"0{n}b"), 0.0) for i in range(N)])
        err_pub = float(np.max(np.abs(pub_p - exp)))
        rows.append(_row("Grover (public run_grover output, 6-decimal rounding)",
                         f"n={n}, target={target}", n, "statevector", 1 - err_pub, err_pub, 0.0,
                         {"tolerance": 1e-6, "passed": bool(err_pub < 1e-6)}))
    return rows


def check_deutsch_jozsa():
    rows = []
    for n in (3, 4, 5):
        marked = balanced_oracle_indices(n)
        res = run_deutsch_jozsa(n, marked)
        mine = np.array([res["probabilities"].get(format(i, f"0{n}b"), 0.0) for i in range(2 ** n)])
        N = 2 ** n
        Hn = np.array([[1.0]])
        h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for _ in range(n):
            Hn = np.kron(Hn, h)
        oracle = np.ones(N)
        for i in marked:
            oracle[i] = -1
        psi = Hn @ (oracle * (Hn @ np.eye(N)[0]))
        exp = np.abs(psi) ** 2
        err = float(np.max(np.abs(mine - exp)))
        rows.append(_row("Deutsch-Jozsa", f"balanced oracle, n={n} vs explicit H^n.O.H^n", n,
                         "statevector", 1 - err, err, 0.0))
    return rows


def run_all(verbose=True):
    t_start = time.perf_counter()
    rows = []
    for fn in (check_named_states, check_random_circuits, check_toffoli, check_qft,
               check_grover, check_deutsch_jozsa):
        rows += fn()
    summary = {
        "title": "my_quantum_core vs independent NumPy reference",
        "reference": "textbook full-unitary NumPy simulator (validation/reference_cross_check.py)",
        "is_qiskit_comparison": False,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "total_checks": len(rows),
        "passed": sum(r["passed"] for r in rows),
        # strict checks only (the public run_grover() dict is rounded to 6 decimals by design
        # and is judged against its own 1e-6 tolerance instead)
        "worst_amp_error": max(r["max_amp_error"] for r in rows if r["tolerance"] == TOL),
        "worst_infidelity": max(1 - r["fidelity"] for r in rows if r["tolerance"] == TOL),
        "tolerance": TOL,
        "wall_seconds": time.perf_counter() - t_start,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "reference_cross_check.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    if verbose:
        print("=" * 72)
        print("INDEPENDENT-REFERENCE CROSS-CHECK (NumPy full-unitary reference)")
        print("=" * 72)
        cats = {}
        for r in rows:
            cats.setdefault(r["category"], []).append(r)
        for c, rs in cats.items():
            ok = sum(x["passed"] for x in rs)
            worst = max(x["max_amp_error"] for x in rs)
            print(f"[{'PASS' if ok == len(rs) else 'FAIL'}] {c:46s} {ok:3d}/{len(rs):<3d} worst amp err {worst:.2e}")
        print("-" * 72)
        print(f"{summary['passed']}/{summary['total_checks']} checks passed "
              f"(tolerance {TOL:g}); worst amplitude error (strict checks) {summary['worst_amp_error']:.2e}")
        print("wrote", path)
    return summary["passed"] == summary["total_checks"]


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
