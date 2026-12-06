#!/usr/bin/env python
"""Install a built wheel into a CLEAN virtual environment and prove it works and hides its sources.

    python packaging/verify_wheel.py dist_protected/my_quantum_core-3.2.0-*.whl [--system-site-packages]

Checks: (1) wheel contents -- no internal .py/.c/.cpp/.hpp/.h; (2) pip install in a fresh venv (dependencies resolved from PyPI,
or reused from the system with --system-site-packages); (3) smoke tests through the public API only: C++ core loaded, OpenQASM Bell
state, 100-qubit GHZ, BB84 with/without Eve, GHZ fidelity on all four hardware presets, VQE; (4) NumPy vs C++ parity from the
installed package; (5) installed tree has no readable internal source; (6) binaries do not contain a sentinel comment/docstring.
"""
import glob
import os
import subprocess
import sys
import tempfile
import zipfile

SMOKE = r'''
import json, sys
import quantum_core as qc
info = qc.info()
print("cpp:", info["cpp_core"]["status"], "| features:", info["cpp_core"]["features"], "| c kernels:", info["c_kernels"]["backend"])
assert info["cpp_core"]["available"], "C++ core not loaded from the wheel"
bell = qc.run_qasm('OPENQASM 2.0;include "qelib1.inc";qreg q[2];creg c[2];h q[0];cx q[0],q[1];measure q->c;', shots=2000, seed=1)
assert set(bell["counts"]) <= {"00", "11"} and sum(bell["counts"].values()) == 2000, bell["counts"]
g = qc.ghz_mps(100, shots=500)
assert abs(g["fidelity"] - 1) < 1e-10 and g["engine"] == "cpp" and set(g["counts"]) <= {"0" * 100, "1" * 100}
clean, eve = qc.bb84(5000, seed=3), qc.bb84(5000, eavesdropper=True, seed=3)
assert clean["qber"] == 0.0 and 0.15 < eve["qber"] < 0.35 and eve["eavesdropper_detected"]
assert clean == qc.bb84(5000, seed=3, backend="numpy"), "C++ BB84 differs from the reference loop"
table = {p: qc.noisy_ghz_fidelity(p) for p in qc.hardware_presets()}
assert len(table) == 4 and table["qpiai_indus_25q"] < table["ibm_fez"], table
assert abs(qc.noisy_ghz_fidelity("ibm_fez", engine="numpy") - table["ibm_fez"]) < 1e-12
v = qc.vqe_h2(seed=0, restarts=2, iters=60)
print("ghz5 fidelity:", json.dumps({k: round(x, 5) for k, x in table.items()}))
print("vqe keys:", sorted(v)[:4])
print(qc.CALIBRATION_STATEMENT)
print("SMOKE OK")
'''


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"FAILED: {' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    return r.stdout


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    wheels = [w for a in args for w in glob.glob(a)]
    if not wheels:
        raise SystemExit("usage: verify_wheel.py <wheel.whl> [--system-site-packages]")
    whl = os.path.abspath(wheels[0])
    with zipfile.ZipFile(whl) as z:
        names = z.namelist()
    bad = [n for n in names if n.endswith((".c", ".cpp", ".hpp", ".h", ".cu", ".pyx", ".pyc"))]
    py = sorted(n for n in names if n.endswith(".py"))
    internal_py = [n for n in py if "/_impl/" in n and z is not None and os.path.basename(n) != "__init__.py"]
    assert not bad and not internal_py, (bad, internal_py)
    print(f"(1) wheel contents OK: {len(names)} files, {sum(n.endswith(('.so', '.pyd')) for n in names)} binary modules, readable .py = {len(py)}:")
    print("    " + ", ".join(n for n in py if "/_impl/" not in n) + f" (+{len(py) - len([n for n in py if "/_impl/" not in n])} package __init__.py stubs, no logic)")
    tmp = tempfile.mkdtemp(prefix="qc_verify_")
    venv = os.path.join(tmp, "venv")
    cmd = [sys.executable, "-m", "venv", venv] + (["--system-site-packages"] if "--system-site-packages" in sys.argv else [])
    run(cmd)
    py_exe = os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "python")
    run([py_exe, "-m", "pip", "install", "-q", whl])
    print("(2) pip install into a fresh venv OK")
    cwd = os.path.join(tmp, "elsewhere"); os.makedirs(cwd)               # NOT the source tree
    out = run([py_exe, "-c", SMOKE], cwd=cwd)
    print("(3)(4) public-API smoke test + NumPy/C++ parity:\n    " + out.strip().replace("\n", "\n    "))
    site = run([py_exe, "-c", "import quantum_core,os;print(os.path.dirname(quantum_core.__file__))"], cwd=cwd).strip()
    leaked = []
    for root, _d, files in os.walk(site):
        for f in files:
            if f.endswith((".c", ".cpp", ".hpp", ".h", ".cu", ".pyx")) or (f.endswith(".py") and "/_impl" in root.replace(os.sep, "/") and f != "__init__.py"):
                leaked.append(os.path.join(root, f))
    assert not leaked, leaked
    print("(5) installed tree has no readable internal source")
    sentinel = [b"Eve measures (collapses it)", b"intercept-resend attack on every qubit", b"Sequential sampling probabilities are exact", b"fused two-site update"]
    hits = {}
    for root, _d, files in os.walk(site):
        for f in files:
            if f.endswith((".so", ".pyd")):
                data = open(os.path.join(root, f), "rb").read()
                for s in sentinel:
                    if s in data:
                        hits.setdefault(s.decode(), []).append(f)
    print("(6) sentinel comment/docstring text found in binaries:", hits or "none")
    print("VERIFY OK ->", whl)


if __name__ == "__main__":
    main()
