"""
make_validation_report.py
-------------------------
Turns the JSON files written by the validation scripts into a committee-ready
report (Markdown table + PNG chart), so reviewers do not have to run pytest.

Inputs (whichever exist):
    validation/results/reference_cross_check.json   <- validation/reference_cross_check.py  (NumPy only)
    validation/results/qiskit_cross_check.json      <- validation/qiskit_report_runner.py   (needs Qiskit)
    validation/results/algorithm_cross_check.json   <- validation/algorithm_cross_check.py  (QFT + VQE)

Outputs:
    reports/validation/validation_report.md
    reports/validation/charts/validation_error_by_category.png

    PYTHONPATH=. python3 validation/make_validation_report.py

If the Qiskit JSON is missing, the report says "PENDING - not run" for the Qiskit
comparison. It never fills in Qiskit numbers it did not measure.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "validation", "results")
OUT = os.path.join(ROOT, "reports", "validation")


def _load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _by_category(rows):
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    return cats


def _sci(x):
    return f"{x:.2e}" if x else "0 (bit-exact)"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noise_channel.hardware_presets import CALIBRATION_STATEMENT  # noqa: E402


def build_markdown(ref, qk, alg):
    L = ["# my_quantum_core - Validation Report", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `validation/make_validation_report.py` "
         "from the JSON files in `validation/results/`._", "",
         f"> {CALIBRATION_STATEMENT}", "",
         "## Summary", "",
         "| Comparison | Status | Checks passed | Worst amplitude / value error | Reference |",
         "|---|---|---:|---:|---|"]
    if ref:
        s = ref["summary"]
        L.append(f"| Engine vs **independent NumPy reference** (full-unitary, re-derived gates) | "
                 f"{'PASS' if s['passed'] == s['total_checks'] else 'FAIL'} | {s['passed']}/{s['total_checks']} | "
                 f"{s['worst_amp_error']:.1e} | `validation/reference_cross_check.py` |")
    else:
        L.append("| Engine vs independent NumPy reference | NOT RUN | - | - | `validation/reference_cross_check.py` |")
    if qk:
        s = qk["summary"]
        L.append(f"| Engine vs **Qiskit {s['qiskit_version']}** Statevector | "
                 f"{'PASS' if s['passed'] == s['total_checks'] else 'FAIL'} | {s['passed']}/{s['total_checks']} | "
                 f"{s['worst_amp_error']:.1e} | `validation/qiskit_report_runner.py` |")
    else:
        L.append("| Engine vs Qiskit Statevector | **PENDING - not run yet** (Qiskit is dev-only and was not available "
                 "where this report was generated) | - | - | `validation/qiskit_report_runner.py` |")
    if alg:
        s = alg["summary"]
        L.append(f"| QFT + VQE vs independent implementations | {'PASS' if s['passed'] == s['total_checks'] else 'FAIL'} | "
                 f"{s['passed']}/{s['total_checks']} | see section 3 | `validation/algorithm_cross_check.py` |")
    L.append("")
    if not qk:
        L += ["> **Honesty note.** The statement \"as accurate as Qiskit\" is supported here only through the "
              "independent NumPy reference above. To add the real Qiskit comparison run, on any machine with internet:",
              "> ```",
              "> pip install -r requirements-dev.txt",
              "> PYTHONPATH=. python3 validation/qiskit_report_runner.py",
              "> PYTHONPATH=. python3 validation/make_validation_report.py",
              "> ```", ""]

    if ref:
        L += ["## 1. Engine vs independent NumPy reference", "",
              f"Reference: {ref['summary']['reference']}. Python {ref['summary']['python_version']}, "
              f"NumPy {ref['summary']['numpy_version']}. Pass threshold: max amplitude error < "
              f"{ref['summary']['tolerance']:g} after removing the unobservable global phase.", "",
              "| Category | Checks | Passed | Qubits | Backends | Worst amplitude error | Worst infidelity (1 - F) |",
              "|---|---:|---:|---|---|---:|---:|"]
        for c, rs in _by_category(ref["rows"]).items():
            qs = sorted({r["n_qubits"] for r in rs})
            L.append(f"| {c} | {len(rs)} | {sum(r['passed'] for r in rs)} | {qs[0]}-{qs[-1]} | "
                     f"{', '.join(sorted({r['backend'] for r in rs}))} | "
                     f"{_sci(max(r['max_amp_error'] for r in rs))} | {max(1 - r['fidelity'] for r in rs):.1e} |")
        L += ["", "Random circuits use every gate in the engine's gate set (including non-adjacent two-qubit gates, "
              "iSWAP, u3, sx) on both the dense statevector and the MPS engine (no truncation).", ""]
    if not qk:
        L += ["## 2. Engine vs Qiskit", "",
              "**PENDING.** No `validation/results/qiskit_cross_check.json` exists, so no Qiskit numbers are shown. "
              "Run `validation/qiskit_report_runner.py` where Qiskit is installed, then regenerate this report.", ""]
    if qk:
        L += ["## 2. Engine vs Qiskit", "",
              f"Qiskit {qk['summary']['qiskit_version']}, Python {qk['summary']['python_version']}, "
              f"{qk['summary']['platform']}.", "",
              "| Check | Qubits | Fidelity | Max error | Tolerance | Result |", "|---|---:|---:|---:|---:|---|"]
        for r in qk["rows"]:
            L.append(f"| {r['name']} | {r['n_qubits']} | {r['fidelity']:.12f} | {r['max_amp_error']:.2e} | "
                     f"{r['tolerance']:g} | {'PASS' if r['passed'] else 'FAIL'} |")
        L.append("")
    if alg:
        L += ["## 3. QFT and VQE vs independent implementations", ""]
        L += alg.get("markdown_lines", [])
    L += ["## Reproduce", "", "```bash",
          "PYTHONPATH=. python3 validation/reference_cross_check.py      # NumPy only, ~10 s",
          "PYTHONPATH=. python3 validation/algorithm_cross_check.py     # QFT + VQE (scipy used only as independent reference)",
          "PYTHONPATH=. python3 validation/qiskit_report_runner.py      # needs: pip install -r requirements-dev.txt",
          "PYTHONPATH=. python3 validation/make_validation_report.py",
          "```", ""]
    return "\n".join(L)


def make_chart(ref, qk, alg, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib missing -> no chart")
        return None
    cats = _by_category(ref["rows"]) if ref else {}
    strict = {c: rs for c, rs in cats.items() if "rounding" not in c}
    labels = list(strict)
    floor = 1e-17            # so exact zeros are visible on a log axis
    vals = [max(max(r["max_amp_error"] for r in rs), floor) for rs in strict.values()]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(labels))
    w = 0.38 if qk else 0.6
    b1 = ax.bar(x - (w / 2 if qk else 0), vals, w, color="#1f77b4", label="vs independent NumPy reference")
    for rect, rs in zip(b1, strict.values()):
        v = max(r["max_amp_error"] for r in rs)
        ax.annotate("exact" if v == 0 else f"{v:.1e}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
    if qk:
        qcats = _by_category(qk["rows"])
        qv = []
        for c in labels:
            match = [rs for k, rs in qcats.items() if k.split()[0].lower() in c.lower()]
            qv.append(max(max(r["max_amp_error"] for r in match[0]), floor) if match else np.nan)
        ax.bar(x + w / 2, qv, w, color="#ff7f0e", label=f"vs Qiskit {qk['summary']['qiskit_version']}")
    ax.axhline(1e-9, color="red", ls="--", lw=1.2, label="pass threshold (1e-9)")
    ax.set_yscale("log")
    ax.set_ylim(floor, 1e-6)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=8)
    ax.set_ylabel("worst max |amplitude error|  (log scale)")
    s = ref["summary"] if ref else {}
    ax.set_title(f"Correctness: my_quantum_core vs reference - {s.get('passed', '?')}/{s.get('total_checks', '?')} checks pass\n"
                 "(lower is better; bars at the floor mean bit-exact agreement)", fontsize=11)
    ax.grid(alpha=.3, axis="y", which="both")
    ax.legend(fontsize=8, loc="upper right")
    if not qk:
        fig.text(0.5, 0.005, "Qiskit comparison: PENDING (run validation/qiskit_report_runner.py on a machine with Qiskit)",
                 ha="center", fontsize=8, color="#b22222")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def report_only_main():
    ref, qk, alg = (_load("reference_cross_check.json"), _load("qiskit_cross_check.json"),
                    _load("algorithm_cross_check.json"))
    if not (ref or qk or alg):
        raise SystemExit("No results found. Run validation/reference_cross_check.py first.")
    os.makedirs(OUT, exist_ok=True)
    md = build_markdown(ref, qk, alg)
    with open(os.path.join(OUT, "validation_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote", os.path.relpath(os.path.join(OUT, "validation_report.md"), ROOT))
    if ref:
        c = make_chart(ref, qk, alg, os.path.join(OUT, "charts", "validation_error_by_category.png"))
        if c:
            print("wrote", os.path.relpath(c, ROOT))


# =====================================================================================================================
# v3.3  ONE-COMMAND LAB VALIDATION  ->  VALIDATION_DOSSIER.md + VALIDATION_DOSSIER.json
#
#     PYTHONPATH=. python3 validation/make_validation_report.py            # everything (about 1-3 minutes)
#     PYTHONPATH=. python3 validation/make_validation_report.py --quick     # smaller Monte-Carlo sizes, no pytest rerun
#     PYTHONPATH=. python3 validation/make_validation_report.py --report-only   # old behaviour: tables from existing JSON
#
# Runs: independent NumPy reference cross-check, QFT/VQE cross-check, external (published-formula) MPS memory anchor,
# the v3.3 lab checks (stabilizer, surface code, readout mitigation, dynamic circuits/QASM, T1/T2/ZZ, CUDA), the pytest
# suite, and a benchmark pass; then writes the dossier.  Nothing is hand-edited: every number comes from this run, and
# anything that could not run here (e.g. a real GPU, Qiskit) is listed as NOT RUN / PENDING with the reason.
# =====================================================================================================================
import argparse
import contextlib
import hashlib
import io
import platform
import subprocess
import datetime

DOSSIER_VERSION = "3.5.0"
KEY_FILES = [
    "core_engine/native_cpp/qcore_stabilizer.hpp", "core_engine/native_cpp/qcore_noise.hpp",
    "core_engine/native_cpp/qcore_cpp.cpp", "core_engine/native_cuda/qcore_cuda.cu", "core_engine/cuda_backend.py",
    "core_engine/stabilizer.py", "core_engine/dynamic.py", "core_engine/circuit.py", "core_engine/mps_engine.py",
    "core_engine/measurement_channel.py", "algorithms/surface_code.py", "algorithms/error_correction.py",
    "qasm/openqasm.py", "noise_channel/calibration_noise.py", "noise_channel/hardware_presets.json",
    "noise_channel/cached_ibm_calibration.json", "validation/lab_checks.py", "validation/make_validation_report.py", "validation/release_checks.py",
    "core_engine/native_cpp/qcore_fusion.hpp", "core_engine/fusion.py", "sensing/signal_processor.py",
    "public_api/quantum_core/cli.py", "public_api/quantum_core/runner.py"]


def _sha(path):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _os_name():
    try:
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME="):
                return f"{line.split('=', 1)[1].strip().strip(chr(34))} (kernel {platform.release()})"
    except OSError:
        pass
    return platform.platform()


def _physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or "unknown"
    except ImportError:
        return "unknown (psutil not installed)"


def _environment():
    import numpy as np
    from core_engine import cpp_backend, cuda_backend
    env = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
           "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
           "cpu": _cpu_model(), "logical_cores": os.cpu_count(), "cpp_core": cpp_backend.info(),
           "cuda_backend": cuda_backend.info()}
    try:
        import scipy
        env["scipy (validation reference only)"] = scipy.__version__
    except ImportError:
        pass
    try:
        env["g++"] = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:
        env["g++"] = "not found"
    env["os"] = _os_name()
    env["physical_cores"] = _physical_cores()
    try:
        with open("/proc/meminfo") as f:
            env["ram_gb"] = round(int(f.readline().split()[1]) / 1048576, 2)
    except Exception:
        pass
    return env


def _run_script(rel, args=(), timeout=900):
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=ROOT)
    try:
        r = subprocess.run([sys.executable, os.path.join(ROOT, rel), *args], capture_output=True, text=True,
                           timeout=timeout, cwd=ROOT, env=env)
        return {"script": rel, "returncode": r.returncode, "seconds": round(time.time() - t0, 2),
                "stdout_tail": "\n".join(r.stdout.strip().splitlines()[-6:]), "stderr_tail": "\n".join(r.stderr.strip().splitlines()[-4:])}
    except subprocess.TimeoutExpired:
        return {"script": rel, "returncode": -1, "seconds": timeout, "stdout_tail": "", "stderr_tail": "TIMEOUT"}


def _run_pytest(timeout=900):
    import importlib.util
    if getattr(sys, "frozen", False) or importlib.util.find_spec("pytest") is None \
            or not os.path.isdir(os.path.join(ROOT, "tests")):
        return {"returncode": 0, "seconds": 0, "ignored": ["whole suite"],
                "summary": "NOT RUN (pytest or tests/ not present in this packaged runtime)"}
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-x", "--maxfail=50",
                        "--ignore=tests/test_api_endpoints.py", "--ignore=tests/test_api_v3.py", "--ignore=tests/test_webapp.py"],
                       capture_output=True, text=True, timeout=timeout, cwd=ROOT, env=env)
    last = [l for l in r.stdout.strip().splitlines() if l.strip()][-1] if r.stdout.strip() else ""
    return {"returncode": r.returncode, "seconds": round(time.time() - t0, 1), "summary": last,
            "ignored": ["tests/test_api_endpoints.py", "tests/test_api_v3.py", "tests/test_webapp.py (web stack, not part of the engine)"]}


def _bench_v33(quick):
    """Timings of the v3.3 components on THIS machine (median of repeats)."""
    import numpy as np
    from core_engine.stabilizer import StabilizerCircuit
    from core_engine import cuda_backend as gpu
    from core_engine.circuit import QuantumCircuit
    from algorithms.surface_code import run_memory_experiment
    rows = []

    def med(fn, reps=3):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    for n in (100, 256, 1000):
        c = StabilizerCircuit(n); c.h(0)
        for q in range(n - 1): c.cx(q, q + 1)
        for q in range(n): c.measure(q)
        c.sample(1)
        rows.append({"bench": f"stabilizer GHZ-{n} prepare+readout, 1 shot", "seconds": med(lambda: c.sample(1, seed=1), 5)})
    for d in (3, 5):
        shots = 500 if quick else 2000
        rows.append({"bench": f"surface code d={d}: {shots} shots x {d} rounds, sampling + MWPM decode (p=0.002)",
                     "seconds": med(lambda: run_memory_experiment(d, d, 0.002, shots, seed=1), 1)})
    n = 18 if not quick else 16
    rng = np.random.default_rng(0)
    qc = QuantumCircuit(n)
    for _ in range(40 * n):
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        qc.cnot(a, b); qc.rz(a, float(rng.normal())); qc.cnot(a, b); qc.h(b)
    for fuse in (False, True):
        def go():
            st = gpu.create_state(n, "cpu"); gpu._apply_ops(st, qc.ops, fuse)
        rows.append({"bench": f"CPU-fallback engine ({gpu.info()['fallback_engine']}), {n} qubits, {len(qc.ops)} gates, fusion={'on' if fuse else 'off'}",
                     "seconds": med(go, 2)})
    return rows


def _esc(t):
    """Escape characters that break a Markdown table cell."""
    return str(t).replace("|", "\\|")


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3g}" if (abs(v) < 1e-3 or abs(v) >= 1e4) else f"{v:.{nd}g}"
    return str(v)


def _dossier_markdown(D):
    L = []
    env, chk = D["environment"], D["checks"]
    npass = sum(c["status"] == "PASS" for c in chk)
    nfail = sum(c["status"] == "FAIL" for c in chk)
    nnr = sum(c["status"] == "NOT RUN" for c in chk)
    L += [f"# Lab Validation Dossier - my_quantum_core v{DOSSIER_VERSION}", "",
          f"Generated {env['generated_utc']} by `validation/make_validation_report.py` on **{env['cpu']}** "
          f"({env['logical_cores']} logical core(s), {env.get('ram_gb', '?')} GB RAM), Python {env['python']}, NumPy {env['numpy']}, "
          f"{env.get('g++', '')}.", "",
          f"**Result: {npass} checks PASS, {nfail} FAIL, {nnr} NOT RUN** (lab + release checks) - plus the existing cross-checks, "
          f"the test suite and the benchmark pass below. Everything in this document was produced by that single run; "
          f"raw numbers are in `VALIDATION_DOSSIER.json`.", "",
          "> **Scope statement.** The engine is validated against (a) closed-form / analytical results, (b) an independent "
          "textbook NumPy simulator that shares no code with it, (c) exhaustive or brute-force enumeration where the problem is "
          "small enough, and (d) a published formula for MPS memory. It has **not** been compared against Qiskit in this run "
          "(PENDING, needs Qiskit installed) and **not** executed on an NVIDIA GPU or a real QPU. "
          "Items in that category are listed explicitly in the last section.", ""]
    L += ["## 1. Environment and artefact fingerprints", "",
          "| Host item | Value |", "|---|---|",
          f"| CPU | {env['cpu']} |",
          f"| Cores | {env['logical_cores']} logical, {env.get('physical_cores', '?')} physical |",
          f"| RAM | {env.get('ram_gb', '?')} GiB |",
          f"| OS | {env.get('os', env['platform'])} |", "",
          "**Verified on this host (CPU / C++):** every check table below with status PASS. "
          "**Hardware-dependent, NOT verified:** execution on a real NVIDIA GPU, execution on a real QPU, "
          "and agreement of the noise presets with any live device.", "",
          f"- C++ core: `{env['cpp_core'].get('status')}` (version {env['cpp_core'].get('version')}, features {', '.join(env['cpp_core'].get('features', []))})",
          f"- CUDA backend: `{env['cuda_backend']['status']}`; engine used for GPU-API calls here: **{env['cuda_backend']['engine_for_run_circuit']}**",
          "", "SHA-256 of the files that produced these results:", "", "| File | SHA-256 |", "|---|---|"]
    L += [f"| `{k}` | `{v[:16]}...{v[-8:]}` |" for k, v in D["file_hashes"].items()]
    L += ["", "## 2. Pre-existing cross-checks (re-run)", "", "| Script | Result | Time |", "|---|---|---:|"]
    for r in D["scripts"]:
        L.append(f"| `{r['script']}` | {'PASS (exit 0)' if r['returncode'] == 0 else 'FAIL (exit ' + str(r['returncode']) + ')'}: "
                 f"{_esc((r['stdout_tail'].splitlines() or [''])[-1].replace(ROOT + os.sep, ''))[:110]} | {r['seconds']} s |")
    ext = D.get("external_reference")
    if ext:
        L += ["", "External anchor (published MPS memory formula, Chatelain et al. 2024, arXiv:2602.10830 App. A):", "",
              "| Qubits | max bond dim chi | MPS bytes | published upper bound at that chi | within bound |", "|---:|---:|---:|---:|---|"]
        for r in ext:
            L.append(f"| {r['n_qubits']} | {r['our_actual_max_bond_dim']} | {r['our_mps_memory_bytes']:,} | "
                     f"{r['published_upper_bound_bytes_at_our_chi']:,.0f} | {'yes' if r['within_published_upper_bound'] else '**NO**'} |")
    ref = D.get("reference_cross_check_summary")
    if ref:
        L += ["", f"Independent NumPy reference: {ref['passed']}/{ref['total_checks']} checks, worst amplitude error "
                  f"{ref['worst_amp_error']:.2e} (threshold {ref['tolerance']:g})."]
    alg = D.get("algorithm_cross_check_summary")
    if alg:
        L += [f"QFT / VQE vs independent implementations: {alg['passed']}/{alg['total_checks']} checks."]
    sections = []
    for c in chk:
        if c["section"] not in sections:
            sections.append(c["section"])
    for i, sec in enumerate(sections, start=3):
        L += ["", f"## {i}. {sec[3:] if sec[1:3] == '. ' else sec}", "",
              "| ID | Check | Measured | Reference | Tolerance | Status |", "|---|---|---:|---:|---:|---|"]
        for c in [x for x in chk if x["section"] == sec]:
            L.append(f"| {c['id']} | {_esc(c['title'])} | {_fmt(c['measured'])} {_esc(c['unit']) if c['measured'] is not None else ''} | "
                     f"{_fmt(c['reference'])} | {_fmt(c['tolerance'])} | **{c['status']}** |")
        L.append("")
        for c in [x for x in chk if x["section"] == sec and (x["how"] or x["note"])]:
            L.append(f"- **{c['id']}** {c['how']}{(' - ' + c['note']) if c['note'] else ''}")
    n0 = len(sections) + 3
    L += ["", f"## {n0}. Test suite", ""]
    t = D.get("pytest")
    L += [f"`pytest tests` -> {t['summary']} ({t['seconds']} s, exit {t['returncode']}). Not run: {', '.join(t['ignored'])}."
          if t else "Skipped in this run (`--skip-tests` / `--quick`)."]
    L += ["", f"## {n0 + 1}. Benchmarks (this machine only)", "", "| Benchmark | Median time |", "|---|---:|"]
    for b in D["benchmarks_v33"]:
        L.append(f"| {b['bench']} | {b['seconds'] * 1e3:.2f} ms |" if b["seconds"] < 1 else f"| {b['bench']} | {b['seconds']:.2f} s |")
    perf = D.get("performance_report")
    if perf:
        L += ["", f"Existing `benchmarks/performance_report.py --quick`: exit {perf['returncode']}; full tables in "
                  "`reports/performance/performance_report.md` (hardware-stamped)."]
    L += ["", f"## {n0 + 2}. What this dossier does NOT establish", "",
          "1. **No NVIDIA GPU was available.** The CUDA kernels are verified by compiling `qcore_cuda.cu` unchanged for the CPU "
          "(grid-stride loops, index maths, binary search, reductions) and the Python layer is exercised against a stand-in; "
          "CUDA memory-model behaviour, real atomics and speed are unverified. `GPUState` self-tests against NumPy on first use and "
          "refuses to run on a mismatch.",
          "2. **No Qiskit comparison in this run** (PENDING; run `validation/qiskit_report_runner.py` where Qiskit is installed).",
          "3. **No real-QPU run.** `to_qasm2()/to_qasm3()` output is verified by re-parsing with this project's own parser; "
          "a vendor toolchain may impose extra constraints (basis gates, connectivity).",
          "4. **ZZ crosstalk values are user inputs.** Neither `hardware_presets.json` nor `cached_ibm_calibration.json` publishes ZZ data; "
          "the dossier checks the physics of the channel, not any device's true crosstalk.",
          "5. Calibration numbers are single published median/datasheet values (presets; ibm_sherbrooke is a historical 2024 snapshot, IonQ figures are vendor-published) or cached reference values "
          "(`cached_ibm_calibration.json`, `fetched_at` unset), not a live pull.",
          "6. MWPM is exact via memoised DP per defect cluster (clusters <= 18 defects; B6 reports how many clusters, if any, used the greedy fallback in this run). "
          "Edge weights come from the circuit's own single-fault model (hook errors included) assuming the decoder knows the noise rates; "
          "weights are static per run (no drift tracking), correlated two-fault mechanisms are not modelled, and only the X-error/Z-detector half is decoded "
          "(Y errors are treated as their X part).",
          "7. OpenQASM 2.0 can only branch on `register == integer`; other conditions need `to_qasm3()`. `while`, `switch`, subroutines remain unsupported.",
          "8. Noisy dynamic circuits run as quantum trajectories (one Monte-Carlo run per shot, statevector or MPS): cost scales with shots, there is no exact "
          "branching with noise, `reset` is ideal, and measurement/feed-forward latency decoheres the qubits only if `model.measure_ns` / `model.reset_ns` are set "
          "(default 0). The GPU backend defers noisy dynamic circuits to the CPU trajectory engine.", "",
          "## Reproduce", "", "```bash", "PYTHONPATH=. python3 build_cpp.py                       # C++ core (g++, pybind11; Eigen bundled)",
          "PYTHONPATH=. python3 validation/make_validation_report.py  # this dossier", "```", ""]
    return "\n".join(L)


def dossier_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__ and "Lab validation dossier")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="only rebuild validation_report.md from existing JSON")
    ap.add_argument("--out", default=ROOT)
    a = ap.parse_args(argv)
    if a.report_only:
        return report_only_main()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    t0 = time.time()
    print("[1/6] environment"); D = {"version": DOSSIER_VERSION, "environment": _environment(),
                                      "file_hashes": {f: _sha(f) for f in KEY_FILES if os.path.exists(os.path.join(ROOT, f))}}
    print("[2/6] existing cross-checks")
    D["scripts"] = [_run_script("validation/reference_cross_check.py"), _run_script("validation/algorithm_cross_check.py")]
    from validation import external_reference_comparison as erc
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        D["external_reference"] = erc.run_comparison()
    D["scripts"].append({"script": "validation/external_reference_comparison.py", "returncode": 0 if all(
        r["within_published_upper_bound"] for r in D["external_reference"]) else 1, "seconds": 0.0,
        "stdout_tail": f"{len(D['external_reference'])} sizes, all within the published bound" if all(
            r["within_published_upper_bound"] for r in D["external_reference"]) else "bound EXCEEDED", "stderr_tail": ""})
    D["reference_cross_check_summary"] = (_load("reference_cross_check.json") or {}).get("summary")
    D["algorithm_cross_check_summary"] = (_load("algorithm_cross_check.json") or {}).get("summary")
    print("[3/6] lab + release checks")
    from validation import lab_checks
    D["checks"] = lab_checks.run_all(quick=a.quick)
    print("[4/6] test suite")
    D["pytest"] = None if (a.skip_tests or a.quick) else _run_pytest()
    print("[5/6] benchmarks")
    D["benchmarks_v33"] = _bench_v33(a.quick)
    D["performance_report"] = None if a.skip_perf else _run_script("benchmarks/performance_report.py", ["--quick", "--repeats", "3"])
    print("[6/6] writing dossier")
    fails = [c for c in D["checks"] if c["status"] == "FAIL"] + [{"id": r["script"]} for r in D["scripts"] if r["returncode"] != 0]
    if D["pytest"] and D["pytest"]["returncode"] != 0:
        fails.append({"id": "pytest"})
    D["overall"] = "PASS" if not fails else "FAIL"
    D["failed"] = [f["id"] for f in fails]
    D["wall_seconds"] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    md_path, js_path = os.path.join(a.out, "VALIDATION_DOSSIER.md"), os.path.join(a.out, "VALIDATION_DOSSIER.json")
    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(D, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_dossier_markdown(D))
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            report_only_main()                      # keep reports/validation/validation_report.md + chart in sync
        except SystemExit:
            pass
    print(f"\n{D['overall']}  ({len(D['checks'])} lab checks, {len(D['failed'])} failures, {D['wall_seconds']} s)")
    print("wrote", md_path, "and", js_path)
    return 0 if D["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(dossier_main())
