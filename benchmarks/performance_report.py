"""
performance_report.py
---------------------
Repeatable, documented performance benchmark for my_quantum_core.

Covers (and re-measures) what `run_my_core.py` Demo 13 (MPS engine) and
Demo 18 (adaptive backend / native kernels / trajectory noise) print, plus
dense-statevector scaling, and writes:

    reports/performance/performance_results.json   raw numbers (every repeat)
    reports/performance/performance_results.csv    flat table
    reports/performance/performance_report.md      human-readable report
    reports/performance/charts/*.png               graphs (needs matplotlib)

Every row records: hardware (CPU, cores, RAM, OS), software versions, kernel
backend, qubit count, circuit gate count + depth, how many repeats were run,
and median / min / stdev of wall time, plus state memory and (for dense runs)
the process peak-RSS measured in a separate process.

    python benchmarks/performance_report.py            # full run (~2-4 min)
    python benchmarks/performance_report.py --quick    # smaller, ~30 s
    python benchmarks/performance_report.py --repeats 7

The numbers describe THE MACHINE THEY WERE RUN ON (printed at the top of the
report). Do not quote another machine's numbers as yours: re-run this script.
Matplotlib is optional (only for the PNG charts); the core engine still needs
only NumPy + psutil.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                            # noqa: E402

from core_engine import kernels                               # noqa: E402
from core_engine.circuit import QuantumCircuit, dense_limit   # noqa: E402
from core_engine.mps_engine import MPSState                   # noqa: E402
from noise_channel.hardware_presets import CALIBRATION_STATEMENT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports", "performance")


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
def hardware_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
        info["ram_free_gb_at_start"] = round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:                                          # psutil is optional here
        info["ram_total_gb"] = None
    try:                                                       # nicer CPU name on Linux
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    info["processor"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    k = kernels.info()
    info["kernel_backend"] = k["backend"]
    info["kernel_status"] = k["status"]
    info["kernel_threads"] = k["threads"]
    info["max_dense_qubits_now"] = dense_limit()
    return info


# --------------------------------------------------------------------------
# Measuring helpers
# --------------------------------------------------------------------------
def timed(fn, repeats):
    times, last = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times.append(time.perf_counter() - t0)
    return times, last


def stats(times):
    return {"repeats": len(times),
            "median_s": statistics.median(times),
            "min_s": min(times),
            "max_s": max(times),
            "stdev_s": statistics.pstdev(times) if len(times) > 1 else 0.0}


def ghz_circuit(n):
    qc = QuantumCircuit(n).h(0)
    for i in range(n - 1):
        qc.cnot(i, i + 1)
    return qc


def random_layered_circuit(n, layers, seed=0):
    """Brick-wall random circuit: the entanglement (and so MPS cost) grows with depth."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for layer in range(layers):
        for q in range(n):
            qc.ry(q, float(rng.uniform(0, 2 * np.pi)))
            qc.rz(q, float(rng.uniform(0, 2 * np.pi)))
        for q in range(layer % 2, n - 1, 2):
            qc.cnot(q, q + 1)
    return qc


def _peak_rss_child(code):
    """Run `code` in a fresh interpreter, return its peak RSS in MiB (Linux/macOS/Windows)."""
    wrapper = (
        "import sys, os\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        f"{code}\n"
        "try:\n"
        "    import resource; r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    print('PEAK', r / (1024*1024) if sys.platform == 'darwin' else r / 1024)\n"
        "except ImportError:\n"
        "    import psutil; p = psutil.Process().memory_info()\n"
        "    print('PEAK', getattr(p, 'peak_wset', p.rss) / (1024*1024))\n"
    )
    try:
        out = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True,
                             timeout=600, env={**os.environ, "PYTHONPATH": ROOT})
        for line in out.stdout.splitlines():
            if line.startswith("PEAK"):
                return float(line.split()[1])
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
def bench_demo13_mps_ghz(repeats, quick):
    """Demo 13: GHZ on MPS, gates applied straight on tensors."""
    rows = []
    sizes = (20, 50, 100) if quick else (20, 50, 100, 200, 500)
    for n in sizes:
        def run():
            m = MPSState(n)
            m.h(0)
            for i in range(n - 1):
                m.cnot(i, i + 1)
            return m
        times, m = timed(run, repeats)
        qc = ghz_circuit(n)
        rows.append({"suite": "Demo 13 - MPS GHZ", "circuit": f"GHZ-{n}", "backend": "mps",
                     "n_qubits": n, "gate_count": len(qc), "depth": qc.depth(),
                     "max_bond_dim": m.max_bond(),
                     "state_memory_kib": m.memory_bytes() / 1024,
                     "dense_equivalent_gb": (2 ** n) * 16 / 1e9, **stats(times)})
    return rows


def bench_demo13_complexity(repeats, quick):
    """Circuit-complexity dependence: same 24 qubits, deeper random circuits -> larger bonds."""
    rows = []
    n = 24 if not quick else 16
    for layers in ((1, 2, 4, 6) if not quick else (1, 2, 4)):
        qc = random_layered_circuit(n, layers)
        def run():
            return qc._run_mps(max_bond_dim=64)
        times, m = timed(run, max(1, repeats - 2))
        rows.append({"suite": "MPS vs circuit complexity", "circuit": f"brick-wall {n}q x {layers} layers",
                     "backend": "mps (chi<=64)", "n_qubits": n, "gate_count": len(qc), "depth": qc.depth(),
                     "max_bond_dim": m.max_bond(), "state_memory_kib": m.memory_bytes() / 1024,
                     "estimated_fidelity": m.estimated_fidelity(),
                     "dense_equivalent_gb": (2 ** n) * 16 / 1e9, **stats(times)})
    return rows


def bench_demo18_adaptive(repeats, quick):
    """Demo 18: backend auto-selection."""
    rows = []
    for n in (8, 30, 80):
        qc = ghz_circuit(n)
        times, r = timed(lambda: qc.run(shots=100, seed=1), repeats)
        rows.append({"suite": "Demo 18 - adaptive backend", "circuit": f"GHZ-{n}", "backend": r["backend"],
                     "n_qubits": n, "gate_count": len(qc), "depth": qc.depth(),
                     "note": r.get("auto_reason", ""), **stats(times)})
    return rows


def bench_demo18_noisy(repeats, quick):
    """Demo 18: noisy GHZ via quantum trajectories."""
    from noise_channel.pulse_noise import PulseNoiseModel
    model = PulseNoiseModel.from_profile("superconducting")
    rows = []
    for n in ((6, 16) if quick else (6, 16, 40)):
        qc = ghz_circuit(n)
        reps = max(1, min(repeats, 3))
        times, r = timed(lambda: qc.run(shots=200, noise=model, seed=1, trajectories=20,
                                        backend="mps" if n > 20 else "auto"), reps)
        rows.append({"suite": "Demo 18 - noisy trajectories (20 traj)", "circuit": f"noisy GHZ-{n}",
                     "backend": r["backend"], "n_qubits": n, "gate_count": len(qc), "depth": qc.depth(),
                     "fidelity_vs_ideal": r["fidelity_vs_ideal"],
                     "density_matrix_equivalent_gb": 4 ** n * 16 / 1e9, **stats(times)})
    return rows


def bench_dense_scaling(repeats, quick):
    """Dense statevector: time + peak RSS (separate process) vs qubit count, QFT-style circuit."""
    rows = []
    sizes = (10, 14, 18) if quick else (10, 14, 16, 18, 20, 22)
    limit = dense_limit()
    for n in sizes:
        if n > limit - 1:
            continue
        qc = QuantumCircuit(n)
        for i in range(n):
            qc.h(i)
            for j in range(i + 1, n):
                qc.cphase(j, i, 2 * np.pi / 2 ** (j - i + 1))
        times, _ = timed(lambda: qc.statevector(), max(1, repeats - 2) if n <= 18 else 1)
        peak = _peak_rss_child(
            "from core_engine.circuit import QuantumCircuit\nimport numpy as np\n"
            f"n={n}\nqc=QuantumCircuit(n)\n"
            "for i in range(n):\n    qc.h(i)\n    for j in range(i+1,n):\n        qc.cphase(j,i,2*np.pi/2**(j-i+1))\n"
            "qc.statevector()")
        rows.append({"suite": "Dense statevector scaling", "circuit": f"QFT-style {n}q", "backend": "statevector",
                     "n_qubits": n, "gate_count": len(qc), "depth": qc.depth(),
                     "state_memory_kib": (2 ** n) * 16 / 1024, "peak_rss_mib": peak, **stats(times)})
    return rows


def bench_kernels(repeats, quick):
    """Gate kernel micro-benchmark: NumPy vs native C (if it built on this machine)."""
    from core_engine.custom_gates import gate_H
    n = 18 if quick else 22
    rows = []
    s = np.zeros(2 ** n, dtype=np.complex128)
    s[0] = 1
    for label, native in (("numpy", False), ("native C", True)):
        if native and kernels.info()["backend"] != "native":
            rows.append({"suite": "Gate kernel (H gate)", "circuit": f"H on {n}q", "backend": label,
                         "n_qubits": n, "note": "not available on this machine: " + kernels.info()["status"]})
            continue
        times, _ = timed(lambda: kernels.apply_1q(s, gate_H(), n // 2, n, use_native=native), max(3, repeats))
        rows.append({"suite": "Gate kernel (H gate)", "circuit": f"H on {n}q", "backend": label,
                     "n_qubits": n, "gate_count": 1, "depth": 1,
                     "state_memory_kib": s.nbytes / 1024, **stats(times)})
    return rows


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _fmt_time(s):
    return f"{s * 1000:.1f} ms" if s < 1 else f"{s:.2f} s"


def _fmt_mem(kib):
    return f"{kib:.1f} KiB" if kib < 1024 else (f"{kib / 1024:.1f} MiB" if kib < 1024 ** 2 else f"{kib / 1024 ** 2:.2f} GiB")


def write_markdown(rows, hw, path, repeats, quick):
    L = ["# my_quantum_core - Performance Benchmark Report", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `benchmarks/performance_report.py`"
         f"{' (--quick)' if quick else ''}; {repeats} repeats per fast case (median reported)._", "",
         f"> {CALIBRATION_STATEMENT}", "",
         "## Machine these numbers were measured on", "",
         "| Item | Value |", "|---|---|"]
    for k, v in (("CPU", hw["processor"]), ("Cores (logical / physical)", f"{hw['cpu_count_logical']} / {hw.get('cpu_count_physical')}"),
                 ("RAM total / free at start (GB)", f"{hw.get('ram_total_gb')} / {hw.get('ram_free_gb_at_start')}"),
                 ("OS", hw["platform"]), ("Python / NumPy", f"{hw['python']} / {hw['numpy']}"),
                 ("Gate kernel backend", f"{hw['kernel_backend']} - {hw['kernel_status']}"),
                 ("Max dense qubits that fit in free RAM", hw["max_dense_qubits_now"])):
        L.append(f"| {k} | {v} |")
    L += ["", "> These are measurements of **this machine only**. Re-run `python benchmarks/performance_report.py` "
          "on yours before quoting them.", ""]
    suites = []
    for r in rows:
        if r["suite"] not in suites:
            suites.append(r["suite"])
    for s in suites:
        L += [f"## {s}", "", "| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in [x for x in rows if x["suite"] == s]:
            notes = []
            if "max_bond_dim" in r:
                notes.append(f"bond dim {r['max_bond_dim']}")
            if "estimated_fidelity" in r:
                notes.append(f"est. fidelity {r['estimated_fidelity']:.4f}")
            if "dense_equivalent_gb" in r:
                notes.append(f"dense would need {r['dense_equivalent_gb']:.3g} GB")
            if "density_matrix_equivalent_gb" in r:
                notes.append(f"density matrix would need {r['density_matrix_equivalent_gb']:.3g} GB")
            if "fidelity_vs_ideal" in r:
                notes.append(f"fidelity vs ideal {r['fidelity_vs_ideal']:.3f}")
            if r.get("peak_rss_mib"):
                notes.append(f"peak RSS {r['peak_rss_mib']:.0f} MiB")
            if r.get("note"):
                notes.append(r["note"])
            if "median_s" not in r:
                L.append(f"| {r['circuit']} | {r['backend']} | {r['n_qubits']} | - | - | - | - | - | - | {'; '.join(notes)} |")
                continue
            mem = _fmt_mem(r["state_memory_kib"]) if "state_memory_kib" in r else "-"
            L.append(f"| {r['circuit']} | {r['backend']} | {r['n_qubits']} | {r.get('gate_count', '-')} | {r.get('depth', '-')} | "
                     f"{_fmt_time(r['median_s'])} | {_fmt_time(r['min_s'])} | {_fmt_time(r['stdev_s'])} | {mem} | {'; '.join(notes)} |")
        L.append("")
    L += ["## How to read this", "",
          "- **MPS cost is set by entanglement, not qubit count.** GHZ / low-depth circuits stay at bond dimension 2, so 100-500 qubits "
          "are cheap. The 'MPS vs circuit complexity' table shows the other side: deeper random circuits grow the bond dimension and the "
          "cost, and with a bond cap the estimated fidelity drops. That is physics, not a bug.",
          "- 'State memory' for MPS is the exact size of the tensors; for dense it is 2^n x 16 bytes. 'Peak RSS' is the whole process "
          "measured in a fresh interpreter.",
          "- Noisy rows use 20 Monte-Carlo trajectories; the density-matrix equivalent is shown only to illustrate why it is not used.",
          "- No Qiskit/Cirq timing comparison is included: none was measured, so none is claimed.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def make_charts(rows, hw, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipping PNG charts (tables/CSV/JSON were still written)")
        return []
    os.makedirs(outdir, exist_ok=True)
    made = []
    sub = f"{hw['processor']} | {hw.get('cpu_count_logical')} logical cores | {hw.get('ram_total_gb')} GB RAM | kernel: {hw['kernel_backend']}"

    # 1. MPS memory vs dense
    d13 = [r for r in rows if r["suite"] == "Demo 13 - MPS GHZ"]
    if d13:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ns = [r["n_qubits"] for r in d13]
        ax.plot(ns, [r["state_memory_kib"] * 1024 for r in d13], "o-", lw=2.5, color="#1f77b4", label="MPS (GHZ) - measured")
        dn = [n for n in ns if n <= 100]      # keep the axis readable: beyond 100 qubits it is just "impossible"
        ax.plot(dn, [(2 ** n) * 16 for n in dn], "s--", lw=2, color="#d62728", label="Dense statevector - 2^n x 16 B (shown up to 100 qubits)")
        ax.axhline(hw.get("ram_total_gb", 8) * 1e9 if hw.get("ram_total_gb") else 8e9, color="gray", ls=":", label="this machine's RAM")
        ax.set_yscale("log")
        ax.set_xlabel("qubits")
        ax.set_ylabel("state memory (bytes, log scale)")
        ax.set_title("Demo 13: MPS memory vs dense statevector (GHZ circuit)")
        for r in d13:
            ax.annotate(_fmt_mem(r["state_memory_kib"]), (r["n_qubits"], r["state_memory_kib"] * 1024),
                        textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
        ax.grid(alpha=.3, which="both")
        ax.legend()
        fig.text(0.5, 0.005, sub, ha="center", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        p = os.path.join(outdir, "demo13_mps_memory.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 2. Execution time Demo 13 + Demo 18
    sel = [r for r in rows if r["suite"] in ("Demo 13 - MPS GHZ", "Demo 18 - adaptive backend",
                                             "Demo 18 - noisy trajectories (20 traj)") and "median_s" in r]
    if sel:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        colors = {"Demo 13 - MPS GHZ": "#1f77b4", "Demo 18 - adaptive backend": "#2ca02c",
                  "Demo 18 - noisy trajectories (20 traj)": "#ff7f0e"}
        labels = [f"{r['circuit']}\n[{r['backend'].split()[0]}]" for r in sel]
        ax.bar(range(len(sel)), [r["median_s"] for r in sel], color=[colors[r["suite"]] for r in sel],
               yerr=[r["stdev_s"] for r in sel], capsize=3)
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7.5)
        ax.set_yscale("log")
        ax.set_ylabel("median wall time (s, log scale)")
        ax.set_title("Demo 13 and Demo 18: execution time")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], fontsize=8)
        ax.grid(alpha=.3, axis="y", which="both")
        fig.text(0.5, 0.005, sub, ha="center", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        p = os.path.join(outdir, "demo13_demo18_times.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 3. Dense scaling
    dense = [r for r in rows if r["suite"] == "Dense statevector scaling"]
    if dense:
        fig, ax1 = plt.subplots(figsize=(8.5, 5))
        ns = [r["n_qubits"] for r in dense]
        ax1.plot(ns, [r["median_s"] for r in dense], "o-", color="#9467bd", lw=2.5, label="time (s)")
        ax1.set_yscale("log")
        ax1.set_xlabel("qubits")
        ax1.set_ylabel("median wall time (s, log)", color="#9467bd")
        ax2 = ax1.twinx()
        ax2.plot(ns, [r["peak_rss_mib"] or np.nan for r in dense], "s--", color="#8c564b", lw=2, label="peak RSS (MiB)")
        ax2.set_yscale("log")
        ax2.set_ylabel("process peak RSS (MiB, log)", color="#8c564b")
        ax1.set_title("Dense statevector: time and RAM vs qubits (QFT-style circuit)")
        ax1.grid(alpha=.3, which="both")
        fig.text(0.5, 0.005, sub, ha="center", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        p = os.path.join(outdir, "dense_scaling.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 4. Complexity
    cx = [r for r in rows if r["suite"] == "MPS vs circuit complexity"]
    if cx:
        fig, ax1 = plt.subplots(figsize=(8.5, 5))
        xs = [r["depth"] for r in cx]
        ax1.plot(xs, [r["max_bond_dim"] for r in cx], "o-", color="#17becf", lw=2.5)
        ax1.set_xlabel("circuit depth")
        ax1.set_ylabel("max bond dimension")
        ax2 = ax1.twinx()
        ax2.plot(xs, [r["median_s"] for r in cx], "s--", color="#e377c2", lw=2)
        ax2.set_ylabel("median time (s)")
        ax1.set_title(f"MPS cost grows with entanglement ({cx[0]['n_qubits']} qubits, brick-wall random circuit)")
        ax1.grid(alpha=.3)
        fig.text(0.5, 0.005, sub, ha="center", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        p = os.path.join(outdir, "mps_complexity.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--charts-only", action="store_true", help="re-draw charts from an existing performance_results.json")
    a = ap.parse_args(argv)
    if a.charts_only:
        with open(os.path.join(a.out, "performance_results.json"), encoding="utf-8") as f:
            saved = json.load(f)
        for c in make_charts(saved["rows"], saved["hardware"], os.path.join(a.out, "charts")):
            print("  chart:", os.path.relpath(c, ROOT))
        return
    repeats = 3 if a.quick and a.repeats == 5 else a.repeats
    os.makedirs(a.out, exist_ok=True)

    hw = hardware_info()
    print("hardware:", json.dumps(hw, indent=1))
    rows = []
    for fn in (bench_demo13_mps_ghz, bench_demo13_complexity, bench_demo18_adaptive,
               bench_demo18_noisy, bench_dense_scaling, bench_kernels):
        print("running", fn.__name__, "...", flush=True)
        rows += fn(repeats, a.quick)

    with open(os.path.join(a.out, "performance_results.json"), "w", encoding="utf-8") as f:
        json.dump({"hardware": hw, "repeats": repeats, "quick": a.quick,
                   "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}, f, indent=2)
    write_csv(rows, os.path.join(a.out, "performance_results.csv"))
    write_markdown(rows, hw, os.path.join(a.out, "performance_report.md"), repeats, a.quick)
    charts = make_charts(rows, hw, os.path.join(a.out, "charts"))
    print("wrote:", a.out)
    for c in charts:
        print("  chart:", os.path.relpath(c, ROOT))


if __name__ == "__main__":
    main()
