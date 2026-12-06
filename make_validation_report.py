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


def main():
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


if __name__ == "__main__":
    main()
