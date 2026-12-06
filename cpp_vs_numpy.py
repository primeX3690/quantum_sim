"""Measured speed of the C++/OpenMP core vs the NumPy path and the older C (ctypes) kernels.
    python benchmarks/cpp_vs_numpy.py            # prints a table and writes reports/cpp_benchmark.json
Numbers depend on the machine (cores, memory bandwidth). Nothing here is a claim: run it on yours."""
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core_engine import cpp_backend as cpp, kernels
from core_engine.custom_gates import gate_H, gate_CNOT
from chemistry.pauli import PauliSum, PauliOp


def best(f, reps=3):
    t = []
    for _ in range(reps):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return min(t)


def main():
    if not cpp.available():
        print("C++ core not available:", cpp.info()["status"]); return 1
    rng = np.random.default_rng(0)
    rows = []
    def rnd(n):
        v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n); return v / np.linalg.norm(v)
    for n in (16, 20, 22):
        psi = rnd(n)
        U8 = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))[0]
        rows.append((f"1-qubit gate, n={n}", best(lambda: kernels.apply_1q(psi.copy(), gate_H(), n // 2, n, use_native=False)),
                     best(lambda: kernels.apply_1q(psi.copy(), gate_H(), n // 2, n, use_native=True)),
                     best(lambda: cpp.apply_1q(psi.copy(), gate_H(), n // 2, n))))
        rows.append((f"CNOT, n={n}", best(lambda: kernels.apply_2q(psi.copy(), gate_CNOT(), 2, n - 3, n, use_native=False)),
                     best(lambda: kernels.apply_2q(psi.copy(), gate_CNOT(), 2, n - 3, n, use_native=True)),
                     best(lambda: cpp.apply_2q(psi.copy(), gate_CNOT(), 2, n - 3, n))))
        rows.append((f"3-qubit gate, n={n}", best(lambda: kernels._apply_kq_np(psi.copy(), U8, [2, n // 2, n - 3], n)), None,
                     best(lambda: cpp.apply_kq(psi.copy(), U8, [2, n // 2, n - 3], n))))
    n = 20
    psi = rnd(n)
    labs = ["".join(rng.choice(list("IXYZ"), n)) for _ in range(60)]
    H = PauliSum(n, {l: 1.0 for l in labs})
    mats = {c: m for c, m in zip("XYZ", [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])])}
    def np_pauli():
        for l in labs:
            out = psi.reshape([2] * n).copy()
            for q, c in enumerate(l):
                if c != "I":
                    out = np.moveaxis(np.tensordot(mats[c], out, axes=(1, q)), 0, q)
            (psi.conj() @ out.reshape(-1)).real
    rows.append((f"expectation of 60 Pauli strings, n={n}", best(np_pauli, 1), None, best(lambda: cpp.pauli_expectation_labels(psi, labs, n), 2)))
    A = rng.normal(size=(256, 256)) + 1j * rng.normal(size=(256, 256))
    rows.append(("SVD 256x256 (MPS bond update)", best(lambda: np.linalg.svd(A, full_matrices=False)), None, best(lambda: cpp.svd_truncated(A, 0, 1e-12))))
    print(f"machine: {platform.processor() or platform.machine()}, cores visible: {os.cpu_count()}, OpenMP threads: {cpp.info()['threads']}")
    print(f"{'operation':44s} {'NumPy':>10s} {'C ctypes':>10s} {'C++':>10s} {'C++ vs NumPy':>13s}")
    out = []
    for name, a, b, c in rows:
        print(f"{name:44s} {a*1e3:9.2f}ms {('%.2fms' % (b*1e3)) if b else '-':>10s} {c*1e3:9.2f}ms {a/c:12.1f}x")
        out.append({"op": name, "numpy_ms": a * 1e3, "c_ctypes_ms": b * 1e3 if b else None, "cpp_ms": c * 1e3, "speedup_vs_numpy": a / c})
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "cpp_benchmark.json"), "w") as f:
        json.dump({"cores_visible": os.cpu_count(), "openmp_threads": cpp.info()["threads"], "results": out}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
