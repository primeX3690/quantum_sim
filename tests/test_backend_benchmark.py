"""Pure-Python/NumPy engine vs the compiled C++ (pybind11) backend.

    python -m pytest tests/test_backend_benchmark.py -s         # -s prints the comparison table

Each (workload, backend) pair runs in its OWN fresh process (benchmarks/_backend_worker.py) so peak RAM is that
backend's own. Workloads: 100-qubit GHZ on the MPS engine, BB84 with 400 and 5,000 qubits (with and without an
eavesdropper), plus one SVD-heavy MPS brickwork circuit (24 qubits, bond dimension 96) where the C++ contraction /
SVD kernels matter. Asserted: state fidelity, probabilities, QBER and every deterministic output agree to 1e-10
(counts / keys exactly). Printed + written to reports/backend_benchmark.{md,json}: best-of-N time, speedup, peak RSS.
Env: BENCH_REPS (default 5) repetitions for the fast workloads.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core_engine import cpp_backend as cpp

WORKER = os.path.join(ROOT, "benchmarks", "_backend_worker.py")
WORKLOADS = ["ghz100", "bb84_400", "bb84_400_eve", "bb84_5000", "bb84_5000_eve", "mps_brickwork"]
LABEL = {"ghz100": "100-qubit GHZ (MPS) + 1000 shots", "bb84_400": "BB84 400 qubits", "bb84_400_eve": "BB84 400 qubits + Eve",
         "bb84_5000": "BB84 5,000 qubits", "bb84_5000_eve": "BB84 5,000 qubits + Eve",
         "mps_brickwork": "MPS brickwork 24q, chi<=96 (extra)"}
TOL = 1e-10
REPS = int(os.environ.get("BENCH_REPS", "5"))


def _worker(backend, workload):
    reps = 1 if workload == "mps_brickwork" else REPS
    env = dict(os.environ, PYTHONPATH=ROOT)
    p = subprocess.run([sys.executable, WORKER, "--backend", backend, "--workload", workload, "--reps", str(reps)],
                       capture_output=True, text=True, env=env, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:] + p.stdout[-500:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def runs():
    if not (cpp.available() and cpp.has("mps") and cpp.has("bb84")):
        pytest.skip("C++ core not built: " + cpp.info()["status"])
    return {w: {b: _worker(b, w) for b in ("numpy", "cpp")} for w in WORKLOADS}


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) <= TOL, f"{path}: {a} vs {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("workload", WORKLOADS)
def test_cpp_matches_numpy_within_1e_10(runs, workload):
    a, b = runs[workload]["numpy"]["result"], runs[workload]["cpp"]["result"]
    _close(a, b)
    if workload == "ghz100":
        for r in (a, b):
            assert abs(r["fidelity_ghz"] - 1.0) < TOL and abs(r["p_all0"] - 0.5) < TOL and abs(r["p_all1"] - 0.5) < TOL
            assert abs(r["norm"] - 1.0) < TOL and r["max_bond"] == 2
    if workload.startswith("bb84") and not workload.endswith("_eve"):
        assert a["qber"] == b["qber"] == 0.0
    if workload.endswith("_eve"):
        assert 0.1 < a["qber"] < 0.4 and a["detected"] is True and a["qber"] == b["qber"]


def _fmt_ram(kib):
    return f"{kib:,} KiB ({kib / 1024:.1f} MB)"


def test_print_comparison_table(runs, capsys):
    rows = []
    for w in WORKLOADS:
        n, c = runs[w]["numpy"], runs[w]["cpp"]
        rows.append({"workload": LABEL[w], "numpy_ms": n["best_s"] * 1e3, "cpp_ms": c["best_s"] * 1e3,
                     "speedup": n["best_s"] / c["best_s"], "numpy_peak_kib": n["rss_peak_kib"], "cpp_peak_kib": c["rss_peak_kib"],
                     "numpy_delta_kib": n["rss_peak_kib"] - n["rss_baseline_kib"], "cpp_delta_kib": c["rss_peak_kib"] - c["rss_baseline_kib"],
                     "cpp_threads": c["threads"]})
    hdr = f"{'workload':40s}{'NumPy':>12s}{'C++':>12s}{'speedup':>10s}   {'peak RAM NumPy':>24s}{'peak RAM C++':>24s}"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(f"{r['workload']:40s}{r['numpy_ms']:10.2f}ms{r['cpp_ms']:10.2f}ms{r['speedup']:9.1f}x   "
                     f"{_fmt_ram(r['numpy_peak_kib']):>24s}{_fmt_ram(r['cpp_peak_kib']):>24s}")
    note = (f"best of {REPS} (brickwork: 1 run), fresh process per backend, C++ threads: {rows[0]['cpp_threads']}. "
            "Peak RAM = whole-process peak RSS (interpreter + NumPy ~40 MB dominate small workloads); "
            "'delta' columns in the JSON/MD report = peak above the post-warm-up baseline. "
            "Speed-up of the BB84 rows comes mostly from replacing the per-photon Python loop by one batched C++ call.")
    with capsys.disabled():
        print("\n" + "\n".join(lines) + "\n" + note)
    out = os.path.join(ROOT, "reports")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "backend_benchmark.json"), "w") as f:
        json.dump({"reps": REPS, "tolerance": TOL, "rows": rows, "note": note}, f, indent=2)
    md = ["# C++ (pybind11/Eigen/OpenMP) vs pure Python/NumPy backend", "",
          "| workload | NumPy | C++ | speed-up | peak RAM NumPy | peak RAM C++ | RAM above baseline NumPy / C++ |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['workload']} | {r['numpy_ms']:.2f} ms | {r['cpp_ms']:.2f} ms | {r['speedup']:.1f}x | {_fmt_ram(r['numpy_peak_kib'])} | "
                  f"{_fmt_ram(r['cpp_peak_kib'])} | {r['numpy_delta_kib']:,} / {r['cpp_delta_kib']:,} KiB |")
    md += ["", note, "", f"All deterministic outputs (fidelity, probabilities, QBER, keys, counts, bond dimensions, truncation error) "
           f"agree within {TOL:g}. Measured on a build sandbox, not your PC: re-run `python -m pytest tests/test_backend_benchmark.py -s`."]
    with open(os.path.join(out, "backend_benchmark.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    assert all(r["speedup"] > 0 for r in rows)
