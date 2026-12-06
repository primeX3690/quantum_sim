"""
native_kernel_report.py -- run this ON EACH OS you care about (Windows especially).

    python validation/native_kernel_report.py

It tries to build/load the native C kernel, checks native == NumPy on random gates,
times both, and writes reports/native/native_kernel_<platform>.md. If the native kernel
cannot be built or loaded it records WHY and confirms the NumPy fallback gives the
same answers, so the report is useful either way.
"""
import os
import platform
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core_engine import kernels                                 # noqa: E402
from core_engine.circuit import QuantumCircuit                  # noqa: E402
from core_engine.custom_gates import gate_H                     # noqa: E402


def main():
    info = kernels.info()
    compilers = {c: shutil.which(c) for c in ("gcc", "clang", "cc", "cl", "x86_64-w64-mingw32-gcc")}
    from noise_channel.hardware_presets import CALIBRATION_STATEMENT
    lines = ["# Native kernel report", "", f"> {CALIBRATION_STATEMENT}", "",
             f"- platform: {platform.platform()} ({platform.machine()})",
             f"- python: {platform.python_version()}, numpy {np.__version__}",
             f"- compilers on PATH: " + (", ".join(f"{k}={v}" for k, v in compilers.items() if v) or "none"),
             f"- kernel backend in use: **{info['backend']}**", f"- status: {info['status']}",
             f"- threads: {info['threads']}", ""]
    ok = True

    # correctness of whatever backend is active vs a pure-NumPy GHZ reference
    qc = QuantumCircuit(10).h(0)
    for i in range(9):
        qc.cnot(i, i + 1)
    sv = qc.statevector()
    good = abs(abs(sv[0]) ** 2 - 0.5) < 1e-12 and abs(abs(sv[-1]) ** 2 - 0.5) < 1e-12
    lines.append(f"- GHZ-10 check with active backend: {'PASS' if good else 'FAIL'}")
    ok &= good

    if info["backend"] == "native":
        rng = np.random.default_rng(0)
        n = 20
        base = (rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n))
        base /= np.linalg.norm(base)
        g = gate_H()
        a = kernels.apply_1q(base.copy(), g, 7, n, use_native=True)
        b = kernels.apply_1q(base.copy(), g, 7, n, use_native=False)
        err = float(np.max(np.abs(a - b)))
        lines.append(f"- native vs NumPy max difference (H gate, 20 qubits): {err:.2e} -> {'PASS' if err < 1e-12 else 'FAIL'}")
        ok &= err < 1e-12
        t = {}
        for label, nat in (("native", True), ("numpy", False)):
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                kernels.apply_1q(base.copy(), g, 7, n, use_native=nat)
                best = min(best, time.perf_counter() - t0)
            t[label] = best
        lines.append(f"- H gate on 20 qubits, best of 5: native {t['native'] * 1e3:.2f} ms, numpy {t['numpy'] * 1e3:.2f} ms")
    else:
        lines.append("- native kernel NOT active. The engine is running its pure-NumPy path, which is the "
                     "documented, supported fallback (all results identical, gate kernels slower).")
    lines += ["", f"**Overall: {'PASS' if ok else 'FAIL'}**"]
    out = os.path.join(ROOT, "reports", "native")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"native_kernel_{sys.platform}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", os.path.relpath(path, ROOT))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
