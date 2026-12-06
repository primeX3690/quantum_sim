"""
algorithm_cross_check.py
------------------------
VALIDATION-ONLY. Cross-checks the two "numerical result" algorithms, QFT and
VQE, against implementations that share no code with the engine:

QFT  (algorithms/qft.py)
  1. engine QFT circuit  vs  closed-form DFT matrix   w_jk = exp(2*pi*i*jk/N)/sqrt(N)
  2. engine QFT circuit  vs  numpy.fft.ifft * sqrt(N)  (independent FFT library code)
  3. engine QFT on |k>   vs  analytic output  exp(2*pi*i*jk/N)/sqrt(N)
  4. same circuit through the MPS backend (non-adjacent controlled phases) vs numpy.fft
  5. period-finding property used by Shor: QFT of a period-r comb peaks at multiples of N/r

VQE  (algorithms/vqe_toy.py)
  1. Hamiltonian rebuilt from Pauli matrices written here -> eigh ground energy
  2. closed-form eigenvalues of the 2x2 blocks (H conserves parity) -> same energy
  3. engine energy_of(params) (state prep + measure-in-rotated-basis) vs the plain
     <psi|H|psi> matrix expectation, for random parameters
  4. engine run_vqe (from-scratch Adam + parameter-shift) vs an INDEPENDENT optimizer
     (scipy BFGS on a separately-built full-matrix ansatz; scipy is used HERE only,
     never in the engine)
  5. total energy = electronic + nuclear repulsion (1/R) vs the published FCI value
     quoted in the vqe_toy.py docstring

    PYTHONPATH=. python3 validation/algorithm_cross_check.py

Writes validation/results/algorithm_cross_check.json (+ markdown lines used by
make_validation_report.py).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_engine.circuit import QuantumCircuit                       # noqa: E402
from core_engine.statevector import QuantumState                     # noqa: E402
from algorithms.qft import apply_qft                                 # noqa: E402
from algorithms import vqe_toy                                       # noqa: E402
from validation.reference_cross_check import reference_statevector   # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Published value quoted in algorithms/vqe_toy.py (Qiskit-Nature VQE repository, H2 STO-3G, 0.735 A).
# I could not re-fetch it from this offline sandbox, so it is cited, not re-verified, here.
PUBLISHED_H2_TOTAL_ENERGY_HA = -1.1373060358
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903


def _row(cat, name, engine, ref, tol, extra=None):
    err = float(abs(np.max(np.abs(np.asarray(engine) - np.asarray(ref)))))
    r = {"category": cat, "name": name, "engine": _jsonable(engine), "reference": _jsonable(ref),
         "abs_error": err, "tolerance": tol, "passed": bool(err < tol),
         # when the "engine" slot already IS an error and the reference is 0, don't print a fake pair of values
         "show_values": not (np.ndim(ref) == 0 and float(ref) == 0.0)}
    if extra:
        r.update(extra)
    return r


def _jsonable(x):
    a = np.asarray(x)
    return float(a) if a.ndim == 0 else "array"


# ----------------------------------------------------------------------------- QFT
def qft_checks():
    rows = []
    rng = np.random.default_rng(11)
    for n in range(2, 11):
        N = 2 ** n
        F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
        w1 = w2 = 0.0
        for _ in range(3):
            v = rng.normal(size=N) + 1j * rng.normal(size=N)
            v /= np.linalg.norm(v)
            qs = QuantumState(n)
            qs.state = v.copy()
            apply_qft(qs)
            w1 = max(w1, float(np.max(np.abs(qs.state - F @ v))))
            w2 = max(w2, float(np.max(np.abs(qs.state - np.fft.ifft(v) * np.sqrt(N)))))
        rows.append(_row("QFT", f"n={n}: circuit vs closed-form DFT matrix", w1, 0.0, 1e-9, {"n_qubits": n}))
        rows.append(_row("QFT", f"n={n}: circuit vs numpy.fft.ifft*sqrt(N)", w2, 0.0, 1e-9, {"n_qubits": n}))

    # analytic output on a computational basis state |k>
    for n, k in ((4, 5), (6, 37), (8, 201)):
        N = 2 ** n
        qs = QuantumState(n)
        qs.state = np.zeros(N, dtype=complex)
        qs.state[k] = 1
        apply_qft(qs)
        exp = np.exp(2j * np.pi * np.arange(N) * k / N) / np.sqrt(N)
        rows.append(_row("QFT", f"n={n}: QFT|{k}> vs analytic exp(2*pi*i*j*k/N)/sqrt(N)",
                         np.max(np.abs(qs.state - exp)), 0.0, 1e-9, {"n_qubits": n}))

    # hand-built reference circuit on the independent full-unitary simulator
    for n in (3, 5, 7):
        ops = []
        for i in range(n):
            ops.append(("h", (i,), ()))
            for j in range(i + 1, n):
                ops.append(("cphase", (j, i), (2 * np.pi / 2 ** (j - i + 1),)))
        for i in range(n // 2):
            ops.append(("swap", (i, n - 1 - i), ()))
        v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        v /= np.linalg.norm(v)
        # push v through the reference gate sequence by using it as the start state
        from validation.reference_cross_check import _ref_1q, _embed_1q, _embed_2q_by_basis
        psi = v.copy()
        for name, qs_, params in ops:
            U = (_embed_1q(_ref_1q(name, params), qs_[0], n) if len(qs_) == 1
                 else _embed_2q_by_basis(name, qs_[0], qs_[1], n, params[0] if params else 0.0))
            psi = U @ psi
        qs = QuantumState(n)
        qs.state = v.copy()
        apply_qft(qs)
        rows.append(_row("QFT", f"n={n}: engine vs independent full-unitary QFT circuit",
                         np.max(np.abs(qs.state - psi)), 0.0, 1e-9, {"n_qubits": n}))

    # MPS backend through the circuit builder (non-adjacent cphase handled by SWAP network)
    for n in (6, 10, 12):
        N = 2 ** n
        qc = QuantumCircuit(n)
        qc.x(0)                                          # input |100..0> as in the original check
        for i in range(n):
            qc.h(i)
            for j in range(i + 1, n):
                qc.cphase(j, i, 2 * np.pi / 2 ** (j - i + 1))
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
        mine = qc._run_mps().to_statevector(max_qubits=24)
        k = 2 ** (n - 1)                                  # qubit 0 = MSB -> index 100..0
        exp = np.exp(2j * np.pi * np.arange(N) * k / N) / np.sqrt(N)
        # same thing through numpy's FFT
        basis = np.zeros(N, dtype=complex)
        basis[k] = 1
        fft = np.fft.ifft(basis) * np.sqrt(N)
        rows.append(_row("QFT", f"n={n}: MPS backend vs analytic and numpy.fft",
                         max(np.max(np.abs(mine - exp)), np.max(np.abs(mine - fft))), 0.0, 1e-9, {"n_qubits": n}))

    # period finding property: comb of period r -> peaks at multiples of N/r
    n, r = 8, 4
    N = 2 ** n
    v = np.zeros(N, dtype=complex)
    v[::r] = 1
    v /= np.linalg.norm(v)
    qs = QuantumState(n)
    qs.state = v.copy()
    apply_qft(qs)
    p = np.abs(qs.state) ** 2
    peaks = set(np.flatnonzero(p > 1e-9).tolist())
    expected = set(range(0, N, N // r))
    rows.append({"category": "QFT", "name": f"n={n}: comb of period {r} peaks only at multiples of N/r (Shor property)",
                 "engine": sorted(peaks), "reference": sorted(expected), "abs_error": 0.0 if peaks == expected else 1.0,
                 "tolerance": 0.5, "passed": peaks == expected, "n_qubits": n})
    return rows


# ----------------------------------------------------------------------------- VQE
_I = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=float)
_Z = np.array([[1, 0], [0, -1]], dtype=float)


def reference_hamiltonian():
    c0, c1, c2, c3, c4 = -1.0523732, 0.39793742, -0.39793742, -0.01128010, 0.18093119   # published coefficients
    return (c0 * np.kron(_I, _I) + c1 * np.kron(_Z, _I) + c2 * np.kron(_I, _Z)
            + c3 * np.kron(_Z, _Z) + c4 * np.kron(_X, _X)), (c0, c1, c2, c3, c4)


def reference_ansatz_energy(p, H):
    ops = [("ry", (0,), (p[0],)), ("ry", (1,), (p[1],)), ("cnot", (0, 1), ()),
           ("ry", (0,), (p[2],)), ("ry", (1,), (p[3],))]
    psi = reference_statevector(2, ops)
    return float(np.real(np.vdot(psi, H @ psi)))


def vqe_checks():
    rows = []
    H, (c0, c1, c2, c3, c4) = reference_hamiltonian()
    e_eigh = float(np.linalg.eigvalsh(H).min())
    e_engine_exact = vqe_toy.exact_ground_state_energy()
    rows.append(_row("VQE", "exact ground energy: engine vs independently-built Hamiltonian (eigh)",
                     e_engine_exact, e_eigh, 1e-12))
    # closed form: H conserves parity -> two 2x2 blocks
    e_closed = min(c0 + c3 - np.hypot(c1 + c2, c4), c0 - c3 - np.hypot(c1 - c2, c4))
    rows.append(_row("VQE", "exact ground energy vs closed-form 2x2 block eigenvalue", e_eigh, e_closed, 1e-12))

    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(25):
        p = rng.uniform(-np.pi, np.pi, 4)
        worst = max(worst, abs(vqe_toy.energy_of(p) - reference_ansatz_energy(p, H)))
    rows.append(_row("VQE", "energy_of(params) vs <psi|H|psi> matrix expectation (25 random params)", worst, 0.0, 1e-12))

    # engine optimizer on several seeds
    engine_runs = [vqe_toy.run_vqe(seed=s) for s in range(5)]
    e_vqe = [r["vqe_energy"] for r in engine_runs]
    rows.append(_row("VQE", "from-scratch Adam+parameter-shift energy (5 seeds, worst) vs exact", max(e_vqe, key=lambda e: abs(e - e_eigh)), e_eigh, 1e-6,
                     {"all_seed_errors": [abs(e - e_eigh) for e in e_vqe]}))

    # independent optimizer: scipy BFGS on the independent ansatz (dev-only dependency)
    try:
        from scipy.optimize import minimize
        best = min((minimize(lambda p: reference_ansatz_energy(p, H), rng.uniform(-np.pi, np.pi, 4),
                             method="BFGS").fun for _ in range(8)))
        rows.append(_row("VQE", "from-scratch optimizer vs independent scipy BFGS on independent ansatz",
                         min(e_vqe), best, 1e-6, {"scipy_used_only_here": True}))
        scipy_note = "scipy BFGS (8 restarts)"
    except ImportError:
        scipy_note = "scipy not installed: independent-optimizer check SKIPPED"

    # total energy including nuclear repulsion
    R_bohr = vqe_toy.H2_BOND_LENGTH_ANGSTROM * BOHR_PER_ANGSTROM
    e_nuc = 1.0 / R_bohr
    e_total = e_engine_exact + e_nuc
    rows.append(_row("VQE", f"electronic + nuclear repulsion ({e_nuc:.6f} Ha) vs published H2 total energy",
                     e_total, PUBLISHED_H2_TOTAL_ENERGY_HA, 1e-5,
                     {"engine_total_energy_Ha": e_total, "published_Ha": PUBLISHED_H2_TOTAL_ENERGY_HA,
                      "nuclear_repulsion_Ha": e_nuc}))
    return rows, {"e_exact": e_eigh, "e_vqe": e_vqe, "e_nuc": e_nuc, "e_total": e_total, "scipy_note": scipy_note}


def main():
    t0 = time.perf_counter()
    q_rows = qft_checks()
    v_rows, vinfo = vqe_checks()
    rows = q_rows + v_rows
    summary = {"title": "QFT and VQE vs independent implementations",
               "total_checks": len(rows), "passed": sum(r["passed"] for r in rows),
               "wall_seconds": time.perf_counter() - t0, "numpy_version": np.__version__,
               "python_version": sys.version.split()[0]}

    md = ["| Algorithm | Check | Engine | Reference | Abs. error | Tolerance | Result |",
          "|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        show = r.get("show_values", True)
        e = f"{r['engine']:.9f}" if show and isinstance(r["engine"], float) else "-"
        f = f"{r['reference']:.9f}" if show and isinstance(r["reference"], float) else "-"
        md.append(f"| {r['category']} | {r['name']} | {e} | {f} | {r['abs_error']:.2e} | {r['tolerance']:g} | "
                  f"{'PASS' if r['passed'] else 'FAIL'} |")
    md += ["", f"VQE ground-state energy (exact, electronic): **{vinfo['e_exact']:.8f} Ha**; "
           f"from-scratch VQE over 5 seeds: min {min(vinfo['e_vqe']):.8f}, max {max(vinfo['e_vqe']):.8f} Ha. "
           f"Independent optimizer: {vinfo['scipy_note']}.", "",
           f"Total H2 energy = {vinfo['e_exact']:.6f} + {vinfo['e_nuc']:.6f} (1/R, R = 0.735 A) = "
           f"**{vinfo['e_total']:.6f} Ha** vs the published {PUBLISHED_H2_TOTAL_ENERGY_HA} Ha quoted in "
           "`algorithms/vqe_toy.py` (cited, not re-fetched offline).", "",
           "_Scope: one molecule (H2, STO-3G) at one bond length. Matching a published number checks the Hamiltonian "
           "coefficients; it does not show the engine can do larger molecules._", ""]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "algorithm_cross_check.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows, "markdown_lines": md}, fh, indent=2, default=str)
    for cat in ("QFT", "VQE"):
        rs = [r for r in rows if r["category"] == cat]
        print(f"[{'PASS' if all(r['passed'] for r in rs) else 'FAIL'}] {cat}: {sum(r['passed'] for r in rs)}/{len(rs)} "
              f"(worst abs error {max(r['abs_error'] for r in rs):.2e})")
    for r in v_rows:
        print(f"   {'ok ' if r['passed'] else 'BAD'} {r['name']}: err {r['abs_error']:.2e}")
    print(f"{summary['passed']}/{summary['total_checks']} passed; wrote {path}")
    return summary["passed"] == summary["total_checks"]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
