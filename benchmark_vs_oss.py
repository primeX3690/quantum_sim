"""
benchmark_vs_oss.py -- OPTIONAL head-to-head benchmark against Qiskit Aer and QuTiP.

This is the only place those libraries are imported; the engine never depends on them. Missing libraries are
reported as "not installed" and everything else still runs.

    pip install qiskit qiskit-aer qutip matplotlib psutil      # baselines + charts (optional)
    python build_cpp.py
    python benchmark_vs_oss.py                                 # 4..28 qubits, limited by free RAM
    python benchmark_vs_oss.py --quick                         # about a minute
    python benchmark_vs_oss.py --threads 4 --simd avx2
    python benchmark_vs_oss.py --resume                        # continue an interrupted run

Writes performance/oss_beat_report.md, oss_beat_results.json and PNG charts.

Method: every (engine, workload, size) runs in its own fresh process, so peak memory is not polluted by earlier
runs. Time = building the program + simulating it (no transpiler for Aer: the gates are native). Best of N.
Fidelity = |<ours|theirs>|^2 on the full statevector. Aer is run twice (defaults, and with cache blocking) and
the FASTER one is used in the comparison.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
WORKLOADS = ("random", "qft", "qaoa")
OURS, AER, AER_B, QUTIP = "qcore", "aer", "aer_blocking", "qutip"


# ------------------------------------------------------------------------------------------------ circuits
def make_ops(workload, n, seed=1):
    """Neutral gate list [(name, qubits, params)] shared by all engines."""
    rng = np.random.default_rng(seed)
    ops = []
    if workload == "random":
        for layer in range(20):
            ops += [("u3", [q], [float(x) for x in rng.uniform(0, 2 * np.pi, 3)]) for q in range(n)]
            ops += [("cnot", [q, q + 1], []) for q in range(layer % 2, n - 1, 2)]
    elif workload == "qft":
        ops += [("ry", [q], [0.3 + 0.1 * q]) for q in range(n)]
        for i in range(n):
            ops.append(("h", [i], []))
            ops += [("cphase", [j, i], [float(np.pi / 2 ** (j - i))]) for j in range(i + 1, n)]
        ops += [("swap", [i, n - 1 - i], []) for i in range(n // 2)]
    elif workload == "qaoa":
        ops += [("h", [q], []) for q in range(n)]
        edges = [(q, (q + 1) % n) for q in range(n)] + [(q, (q + n // 2) % n) for q in range(n // 2)]
        edges = sorted({tuple(sorted(e)) for e in edges if e[0] != e[1]})
        for p in range(4):
            for a, b in edges:
                ops += [("cnot", [a, b], []), ("rz", [b], [0.4 + 0.1 * p]), ("cnot", [a, b], [])]
            ops += [("rx", [q], [0.7 - 0.1 * p]) for q in range(n)]
    else:
        raise ValueError(workload)
    return ops


def peak_rss_mb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024
    except ImportError:                                               # Windows
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 2 ** 20
        except Exception:
            return float("nan")


def free_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable"):
                        return int(line.split()[1]) / 2 ** 20
        except OSError:
            pass
    return 4.0


# ------------------------------------------------------------------------------------------------ engines
def engine_qcore(ops, n):
    from core_engine import fusion
    cache = {}

    def run():
        gates = []
        for name, q, p in ops:
            key = (name, tuple(p))
            if key not in cache:
                cache[key] = fusion.gate_matrix(name, p)
            gates.append((cache[key], q))
        state = fusion.zero_state(n)
        info = fusion.run_gates(state, gates, n)
        return state, info

    return run


def engine_aer(ops, n, blocking, threads):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    kw = {"method": "statevector", "max_parallel_threads": threads}
    if blocking and n > 14:
        kw.update(blocking_enable=True, blocking_qubits=14)
    sim = AerSimulator(**kw)

    def run():
        qc = QuantumCircuit(n)
        for name, q, p in ops:
            a = [n - 1 - i for i in q]                  # little-endian: same amplitude indexing as ours
            if name == "u3":
                qc.u(*p, a[0])
            elif name == "cnot":
                qc.cx(*a)
            elif name == "cphase":
                qc.cp(p[0], *a)
            else:
                getattr(qc, name)(*p, *a)
        qc.save_statevector()
        res = sim.run(qc, shots=1).result()
        md = res.results[0].metadata
        return np.asarray(res.get_statevector()), {"fusion": md.get("fusion", {}).get("applied")}

    return run


def engine_qutip(ops, n):
    """QuTiP has no circuit simulator in its core package: each gate becomes a sparse 2^n operator, which is
    how one would do it with plain QuTiP. Shown for reference only."""
    import qutip as qt
    from core_engine import fusion
    eye = qt.qeye(2)

    def lift(U, qubits):
        if len(qubits) == 1:
            return qt.tensor([qt.Qobj(U) if i == qubits[0] else eye for i in range(n)])
        total = None
        for r in range(2):
            for c in range(2):
                for r2 in range(2):
                    for c2 in range(2):
                        v = U[2 * r + r2, 2 * c + c2]
                        if v == 0:
                            continue
                        facs = [eye] * n
                        facs[qubits[0]] = qt.Qobj(np.outer(np.eye(2)[r], np.eye(2)[c]))
                        facs[qubits[1]] = qt.Qobj(np.outer(np.eye(2)[r2], np.eye(2)[c2]))
                        term = v * qt.tensor(facs)
                        total = term if total is None else total + term
        return total

    def run():
        psi = qt.tensor([qt.basis(2, 0)] * n)
        for name, q, p in ops:
            psi = lift(fusion.gate_matrix(name, p), q) * psi
        return psi.full().ravel(), {}

    return run


def child(spec):
    spec = json.loads(spec)
    n, engine = spec["n"], spec["engine"]
    ops = make_ops(spec["workload"], n)
    make = {OURS: engine_qcore, QUTIP: engine_qutip,
            AER: lambda o, m: engine_aer(o, m, False, spec["threads"]),
            AER_B: lambda o, m: engine_aer(o, m, True, spec["threads"])}[engine]
    try:
        make(make_ops(spec["workload"], 4), 4)()                      # warm-up: import / library start-up cost
        run = make(ops, n)
    except ImportError as exc:
        print(json.dumps({"status": "not installed", "detail": str(exc)}))
        return
    base = peak_rss_mb()
    best, info, state = float("inf"), {}, None
    for _ in range(spec["repeats"]):
        state = None
        t0 = time.perf_counter()
        state, info = run()
        best = min(best, time.perf_counter() - t0)
    peak = peak_rss_mb()
    np.save(spec["state_file"], state)
    print(json.dumps({"status": "ok", "seconds": best, "peak_mb": peak, "delta_mb": max(peak - base, 0.0),
                      "gates": len(ops), "info": info}))


def measure(engine, workload, n, repeats, threads, state_file, timeout):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    spec = json.dumps(dict(engine=engine, workload=workload, n=n, repeats=repeats, threads=threads,
                           state_file=state_file))
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", spec], env=env,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": f"timeout > {timeout}s"}
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"status": "failed", "detail": (p.stderr or "")[-300:]}


def fidelity(a_file, b_file):
    a, b = np.load(a_file, mmap_mode="r"), np.load(b_file, mmap_mode="r")
    acc, na, nb = 0j, 0.0, 0.0
    for i in range(0, a.size, 1 << 20):
        x, y = np.asarray(a[i:i + (1 << 20)]), np.asarray(b[i:i + (1 << 20)])
        acc += np.vdot(x, y)
        na += np.vdot(x, x).real
        nb += np.vdot(y, y).real
    return float(abs(acc) ** 2 / (na * nb))


def circuit_benchmarks(a, previous=()):
    rows = list(previous)
    done = {(r["n"], r.get("workload")) for r in rows if "skipped" not in r}
    budget = free_ram_gb()
    with tempfile.TemporaryDirectory() as tmp:
        for n in a.qubits:
            need = 16 * 2 ** n / 2 ** 30 * 2.5                       # state + engine working copy + margin
            if need > budget:
                rows.append({"n": n, "skipped": f"needs about {need:.1f} GiB, {budget:.1f} GiB free"})
                print(f"n={n}: skipped (RAM)")
                continue
            for wl in a.workloads:
                if (n, wl) in done:
                    continue
                repeats = 5 if n <= 16 else (2 if n <= 22 else 1)
                row = {"n": n, "workload": wl}
                files = {}
                for eng in (OURS, AER, AER_B, QUTIP):
                    if eng == QUTIP and n > a.qutip_max:
                        row[eng] = {"status": f"not run above {a.qutip_max} qubits"}
                        continue
                    if eng == AER_B and n <= 14:
                        continue
                    files[eng] = os.path.join(tmp, f"{eng}.npy")
                    row[eng] = measure(eng, wl, n, repeats, a.threads, files[eng], a.timeout)
                for eng in (AER, AER_B, QUTIP):
                    if row.get(eng, {}).get("status") == "ok" and row[OURS].get("status") == "ok":
                        row[eng]["fidelity"] = fidelity(files[OURS], files[eng])
                for f in files.values():
                    if os.path.exists(f):
                        os.remove(f)
                rows = [r for r in rows if not (r["n"] == n and "skipped" in r)] + [row]
                os.makedirs(a.out, exist_ok=True)                    # save after every case (--resume)
                with open(os.path.join(a.out, "oss_beat_results.json"), "w") as fh:
                    json.dump({"circuits": rows}, fh)
                print(f"n={n:2d} {wl:7s} " + "  ".join(
                    f"{e}={row[e]['seconds'] * 1e3:9.1f}ms" for e in (OURS, AER, AER_B, QUTIP)
                    if row.get(e, {}).get("status") == "ok"), flush=True)
    return sorted(rows, key=lambda r: (r["n"], str(r.get("workload"))))


# ------------------------------------------------------------------------------------------------ Lindblad
def lindblad_benchmarks(quick):
    """Same time-dependent open-system problems in our C++ solver and in qutip.mesolve. Accuracy of every run
    is measured against one very fine reference so that speed is compared at comparable error."""
    try:
        import qutip as qt
    except ImportError:
        return {"status": "qutip not installed"}
    from sensing import solver, sensors, protocols
    if not solver.cpp_available():
        return {"status": "C++ core not built"}
    tp = 2 * np.pi
    SX, SZ = protocols.SX, protocols.SZ

    nv = sensors.NVCenter(t1=20e-6, t2=4e-6)
    Sx = sensors.spin_matrices(1)[0]
    D = nv.zfs()
    f_res = nv.transition_frequencies((0, 0, 5e-3))[0]
    # the NV case is a LAB-frame drive at the true resonance (GHz oscillation): the demanding one
    problems = {
        "qubit, driven + T1/T2 (rotating frame, 20 us)": dict(
            H0=tp * 1e6 * SZ / 2, H1=SX / 2, amp=tp * 2e6, freq=1.3e6, T=20e-6, rho0=np.diag([1.0, 0]).astype(complex),
            c=solver.qubit_collapse_ops(8e-6, 5e-6), e=SZ, dt=4e-9),
        "NV spin-1, lab-frame GHz drive (100 ns)": dict(
            H0=nv.hamiltonian((0, 0, 5e-3)), H1=Sx, amp=tp * 20e6 * np.sqrt(2), freq=f_res, T=100e-9,
            rho0=np.diag([0.0, 1, 0]).astype(complex), c=nv.collapse_ops(), e=np.diag([0.0, 1, 0]).astype(complex),
            dt=3e-12),     # step chosen so that both solvers reach a similar error
    }
    out = []
    for name, p in problems.items():
        T = p["T"] / (4 if quick else 1)
        t = np.linspace(0, T, 101)
        terms = [(p["H1"], solver.cosine(p["amp"], p["freq"]))]
        ref = solver.solve(p["H0"], p["rho0"], t, H_terms=terms, c_ops=p["c"], e_ops=[p["e"]], dt=p["dt"] / 4).expect

        def best(fn, reps=3):
            fn()                                                     # warm-up: imports, first-call set-up
            times, res = [], None
            for _ in range(reps):
                t0 = time.perf_counter()
                res = fn()
                times.append(time.perf_counter() - t0)
            return min(times), res

        ours_t, ours = best(lambda: solver.solve(p["H0"], p["rho0"], t, H_terms=terms, c_ops=p["c"],
                                                 e_ops=[p["e"]], dt=p["dt"]).expect)
        H0q, H1q = qt.Qobj(p["H0"]), qt.Qobj(p["H1"])
        cq = [qt.Qobj(np.asarray(L)) for L in p["c"]]
        amp, freq = p["amp"], p["freq"]
        opts = {"atol": 1e-10, "rtol": 1e-8, "nsteps": 10_000_000, "progress_bar": ""}

        def q_run(coeff, **kw):
            return lambda: np.asarray(qt.mesolve(qt.QobjEvo([H0q, [H1q, coeff]], **kw), qt.Qobj(p["rho0"]), t,
                                                 cq, e_ops=[qt.Qobj(p["e"])], options=opts).expect[0])

        grid = np.linspace(0, T, int(min(max(T * freq * 40, 4000), 2e6)))
        variants = {
            "python function coefficient": q_run(lambda s: amp * np.cos(tp * freq * s)),
            "sampled array coefficient": q_run(amp * np.cos(tp * freq * grid), tlist=grid),
        }
        entry = {"problem": name, "qcore_seconds": ours_t,
                 "qcore_max_error": float(np.abs(ours[:, 0] - ref[:, 0]).max()), "qutip": {}}
        for vname, fn in variants.items():
            qt_t, res = best(fn, 3)
            entry["qutip"][vname] = {"seconds": qt_t, "max_error": float(np.abs(res - ref[:, 0]).max()),
                                     "speedup": qt_t / ours_t}
        out.append(entry)
        print(name, {k: f"{v['speedup']:.1f}x" for k, v in entry["qutip"].items()})
    return {"status": "ok", "problems": out, "qutip_version": qt.__version__}


# ------------------------------------------------------------------------------------------------ report
def versions():
    out = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
           "system": platform.system(), "logical_cpus": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as fh:
            out["cpu"] = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except (OSError, StopIteration):
        out["cpu"] = platform.processor()
    for mod in ("qiskit", "qiskit_aer", "qutip"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = "not installed"
    return out


def write_report(a, rows, lind, meta, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "oss_beat_results.json"), "w") as fh:
        json.dump({"meta": meta, "circuits": rows, "lindblad": lind}, fh, indent=2)
    L = ["# qcore vs Qiskit Aer / QuTiP: measured results", "",
         f"Machine: {meta['cpu']}, {meta['logical_cpus']} logical CPU(s), {meta['system']}; threads used: {a.threads}; "
         f"qcore SIMD: {meta['simd']}. Qiskit {meta['qiskit']}, Aer {meta['qiskit_aer']}, QuTiP {meta['qutip']}.", "",
         "These numbers describe THIS machine only. Re-run `python benchmark_vs_oss.py` on the target hardware "
         "before quoting them.", "", "## Statevector circuits", "",
         "Speed-up = best Aer time / qcore time (> 1 means qcore is faster). Memory = peak resident set of the "
         "whole process (libraries included).", "",
         "| qubits | workload | gates | qcore | Aer (best) | speed-up | QuTiP | fidelity | qcore MB | Aer MB | RAM passes |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    ratios = []

    def ms(r):
        return f"{r['seconds'] * 1e3:.1f} ms" if r and r.get("status") == "ok" else "-"

    for r in rows:
        if "skipped" in r:
            L.append(f"| {r['n']} | (skipped: {r['skipped']}) | | | | | | | | | |")
            continue
        ours = r[OURS]
        aers = [r[k] for k in (AER, AER_B) if r.get(k, {}).get("status") == "ok"]
        aer = min(aers, key=lambda x: x["seconds"]) if aers else None
        fids = [r[k]["fidelity"] for k in (AER, AER_B, QUTIP) if "fidelity" in r.get(k, {})]
        ratio = aer["seconds"] / ours["seconds"] if aer and ours.get("status") == "ok" else None
        if ratio:
            ratios.append((r["n"], r["workload"], ratio))
        info = ours.get("info", {})
        L.append(f"| {r['n']} | {r['workload']} | {ours.get('gates', '-')} | {ms(ours)} | {ms(aer)} | "
                 f"{f'{ratio:.1f}x' if ratio else '-'} | {ms(r.get(QUTIP))} | "
                 f"{f'{min(fids):.10f}' if fids else '-'} | {ours.get('peak_mb', 0):.0f} | "
                 f"{'{:.0f}'.format(aer['peak_mb']) if aer else '-'} | "
                 f"{info.get('memory_passes', '-')} ({100 * info.get('pass_reduction', 0):.0f}% fewer) |")
    if ratios:
        slower = [x for x in ratios if x[2] < 1]
        big = [x[2] for x in ratios if x[0] >= 18]
        L += ["", f"**Summary:** qcore was faster than Aer in {len(ratios) - len(slower)} of {len(ratios)} cases."
              + (f" Median speed-up at 18+ qubits: {np.median(big):.1f}x." if big else "")
              + (" Slower cases: " + ", ".join(f"{w} n={n}" for n, w, _ in slower) + "." if slower else "")]
        L += ["", "Small sizes (below ~14 qubits) mostly measure library overhead, not simulation speed."]
    L += ["", "## Lindblad master equation (time-dependent H)", ""]
    if lind.get("status") == "ok":
        L += ["| problem | qcore | qcore error | QuTiP variant | QuTiP | QuTiP error | speed-up |",
              "|---|---|---|---|---|---|---|"]
        for p in lind["problems"]:
            for v, q in p["qutip"].items():
                L.append(f"| {p['problem']} | {p['qcore_seconds'] * 1e3:.2f} ms | {p['qcore_max_error']:.1e} | {v} | "
                         f"{q['seconds'] * 1e3:.1f} ms | {q['max_error']:.1e} | {q['speedup']:.0f}x |")
        L += ["", "Errors are the maximum deviation of an expectation value from a 4x finer qcore reference. QuTiP's "
              "compiled string coefficients need a C compiler with Cython at run time and are not included."]
    else:
        L.append(f"Not run: {lind.get('status')}")
    L += ["", "## What this does not show", "",
          "* GPU simulators, other Aer methods (MPS, stabilizer) and single precision are not compared.",
          "* With one CPU the multi-thread scaling of either engine is not measured.",
          "* QuTiP is not a circuit simulator; its column is a reference point, not a competitor."]
    with open(os.path.join(out_dir, "oss_beat_report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    charts(rows, lind, out_dir)


def charts(rows, lind, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no charts")
        return
    for key, label, fname in (("seconds", "wall time [s]", "oss_runtime.png"),
                              ("peak_mb", "peak process memory [MB]", "oss_memory.png")):
        wls = sorted({r["workload"] for r in rows if "workload" in r})
        if not wls:
            return
        fig, axes = plt.subplots(1, len(wls), figsize=(4.6 * len(wls), 3.8), squeeze=False)
        for ax, wl in zip(axes[0], wls):
            for eng, name in ((OURS, "qcore"), (AER, "Aer"), (AER_B, "Aer (blocking)"), (QUTIP, "QuTiP")):
                pts = [(r["n"], r[eng][key]) for r in rows
                       if r.get("workload") == wl and r.get(eng, {}).get("status") == "ok"]
                if pts:
                    ax.semilogy(*zip(*pts), marker="o", ms=3, label=name)
            ax.set_title(wl)
            ax.set_xlabel("qubits")
            ax.set_ylabel(label)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=130)
        plt.close(fig)
    if lind.get("status") == "ok":
        fig, ax = plt.subplots(figsize=(8, 3.5))
        labels, vals = [], []
        for p in lind["problems"]:
            for v, q in p["qutip"].items():
                labels.append(f"{p['problem'].split(',')[0]} / {v.split()[0]}")
                vals.append(q["speedup"])
        ax.barh(labels, vals)
        ax.axvline(20, ls="--", c="grey")
        ax.set_xlabel("speed-up over qutip.mesolve (dashed: 20x)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "oss_lindblad_speedup.png"), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="qcore vs Qiskit Aer / QuTiP")
    ap.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 16, 18, 20, 22, 24, 26, 28])
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=WORKLOADS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--simd", default="auto", choices=("auto", "scalar", "avx2", "avx512"))
    ap.add_argument("--qutip-max", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true", help="keep cases already in <out>/oss_beat_results.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "performance"))
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return
    if a.quick:
        a.qubits, a.qutip_max = [4, 10, 16, 20], 10
    os.environ["QCORE_SIMD"] = a.simd
    from core_engine import fusion, cpp_backend
    if not fusion.available():
        sys.exit("build the C++ core first: python build_cpp.py")
    fusion.zero_state(1)
    meta = versions()
    meta["simd"] = cpp_backend._mod.simd_level()
    previous = []
    saved = os.path.join(a.out, "oss_beat_results.json")
    if a.resume and os.path.exists(saved):
        with open(saved) as fh:
            previous = json.load(fh).get("circuits", [])
    rows = circuit_benchmarks(a, previous)
    lind = lindblad_benchmarks(a.quick)
    write_report(a, rows, lind, meta, a.out)
    print("report:", os.path.join(a.out, "oss_beat_report.md"))


if __name__ == "__main__":
    main()
