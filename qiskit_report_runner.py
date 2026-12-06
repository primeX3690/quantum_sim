"""
qiskit_report_runner.py
-----------------------
VALIDATION-ONLY. Runs the EXISTING checks in validation/qiskit_cross_check.py
(unchanged) and saves every number to validation/results/qiskit_cross_check.json,
so validation/make_validation_report.py can turn them into a table + chart for
people who will not run code.

Needs Qiskit (dev-only):   pip install -r requirements-dev.txt
Run:                       PYTHONPATH=. python3 validation/qiskit_report_runner.py

IMPORTANT: if this file has not been run on your machine, no Qiskit numbers
exist and the report says so ("PENDING") instead of showing made-up values.
"""
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                    # noqa: E402

try:
    import qiskit                                     # noqa: E402
except ImportError:
    raise SystemExit("Qiskit is not installed. Run: pip install -r requirements-dev.txt\n"
                     "(the production engine never needs it; no Qiskit numbers will be invented)")

from validation import qiskit_cross_check as qc       # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    rows = []
    t0 = time.perf_counter()

    for label, mine, theirs in [qc.cross_check_bell(), qc.cross_check_ghz(4), qc.cross_check_qft(3)]:
        fid, err = qc._global_phase_aligned_fidelity(mine, theirs)
        n = int(np.log2(len(mine)))
        rows.append({"category": label.split(" (")[0], "name": label, "n_qubits": n,
                     "fidelity": fid, "max_amp_error": err, "tolerance": 1e-9,
                     "passed": bool(err < 1e-9)})
    for label, mp, tp, err in [qc.cross_check_grover(), qc.cross_check_deutsch_jozsa()]:
        n = int(np.log2(len(mp)))
        rows.append({"category": label.split(" (")[0], "name": label, "n_qubits": n,
                     "fidelity": float(1 - err), "max_amp_error": float(err), "tolerance": 1e-6,
                     "passed": bool(err < 1e-6)})

    summary = {
        "title": "my_quantum_core vs Qiskit Statevector",
        "is_qiskit_comparison": True,
        "qiskit_version": qiskit.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "total_checks": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "worst_amp_error": max(r["max_amp_error"] for r in rows),
        "wall_seconds": time.perf_counter() - t0,
        "generated_by": "validation/qiskit_report_runner.py",
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "qiskit_cross_check.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    for r in rows:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['name']}: fidelity={r['fidelity']:.12f} "
              f"max_err={r['max_amp_error']:.2e}")
    print(f"{summary['passed']}/{summary['total_checks']} passed with Qiskit {qiskit.__version__}; wrote {path}")
    return summary["passed"] == summary["total_checks"]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
