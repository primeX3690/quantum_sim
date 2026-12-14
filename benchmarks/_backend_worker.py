"""One benchmark workload on ONE backend, in a fresh process (so peak RSS is that backend's own).

    python benchmarks/_backend_worker.py --backend numpy|cpp --workload ghz100 --reps 5

Prints a single JSON line: {"result": {...deterministic outputs...}, "best_s": ..., "times_s": [...],
"rss_baseline_kib": ..., "rss_peak_kib": ...}. Used by tests/test_backend_benchmark.py.
"""
import argparse
import json
import os
try:
    import resource
except ImportError:  # Windows has no `resource` module
    import ctypes
    from ctypes import wintypes
    from types import SimpleNamespace

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    def _getrusage(_who=0):
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        c = _PMC()
        c.cb = ctypes.sizeof(c)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        # Linux reports ru_maxrss in KB, so match that
        return SimpleNamespace(ru_maxrss=c.PeakWorkingSetSize // 1024)

    resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=_getrusage)
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WORKLOADS = ("ghz100", "bb84_400", "bb84_400_eve", "bb84_5000", "bb84_5000_eve", "mps_brickwork")


def _status_kib(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise KeyError(field)


def _reset_peak():
    """Reset the kernel's peak-RSS watermark (Linux: write 5 to clear_refs). Returns False if unsupported."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _rss_now_kib():
    try:
        return _status_kib("VmRSS")
    except (OSError, KeyError):
        try:
            import psutil
            return psutil.Process().memory_info().rss // 1024
        except Exception:
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _rss_peak_kib():
    """Peak resident set of THIS process. NOT ru_maxrss on Linux: that value is inherited across fork/exec from the
    parent (e.g. the pytest process), which would hide the child's real peak. VmHWM is per address space."""
    try:
        return _status_kib("VmHWM")
    except (OSError, KeyError):
        try:
            import psutil
            mi = psutil.Process().memory_info()
            return getattr(mi, "peak_wset", mi.rss) // 1024                       # Windows: peak working set
        except Exception:
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(workload, backend):
    import numpy as np
    if workload == "ghz100":
        from core_engine.mps_engine import MPSState
        n = 100
        m = MPSState(n, engine=backend)
        m.h(0)
        for i in range(n - 1):
            m.cnot(i, i + 1)
        a0, a1 = m.amplitude("0" * n), m.amplitude("1" * n)
        counts = m.sample(1000, seed=1)
        return {"fidelity_ghz": float(abs((a0 + a1) / np.sqrt(2)) ** 2), "p_all0": float(abs(a0) ** 2),
                "p_all1": float(abs(a1) ** 2), "norm": m.norm(), "max_bond": m.max_bond(),
                "entropy_mid_bit": m.entanglement_entropy(n // 2), "memory_bytes": m.memory_bytes(),
                "counts": dict(sorted(counts.items()))}
    if workload.startswith("bb84"):
        from algorithms.qkd_bb84 import simulate_bb84
        n = int(workload.split("_")[1])
        r = simulate_bb84(n, eavesdropper=workload.endswith("_eve"), seed=2024, backend=backend)
        return {"qber": r["qber"], "sifted": r["sifted_key_length"], "sample": r["sample_size"],
                "final_key_length": r["final_key_length"], "key_match_rate": r["key_match_rate"],
                "detected": r["eavesdropper_detected"], "key_alice_probe": sum(r["final_key_alice"][::7]),
                "key_bob_probe": sum(r["final_key_bob"][::7]), "key_alice": r["final_key_alice"], "key_bob": r["final_key_bob"]}
    if workload == "mps_brickwork":
        from core_engine.mps_engine import MPSState
        n, layers, chi = 24, 10, 96
        rng = np.random.default_rng(5)
        m = MPSState(n, max_bond_dim=chi, engine=backend)
        def haar(d):
            z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            q, r = np.linalg.qr(z)
            return q * (np.diag(r) / abs(np.diag(r)))
        for layer in range(layers):
            for q in range(n):
                m.apply_1q(haar(2), q)
            for q in range(layer % 2, n - 1, 2):
                m.apply_2q(haar(4), q, q + 1)
        bits = ["0" * n, "1" * n, "01" * (n // 2), "10" * (n // 2), "0011" * (n // 4)]
        amps = [m.amplitude(b) for b in bits]
        return {"truncation_error": m.truncation_error, "estimated_fidelity": m.estimated_fidelity(), "max_bond": m.max_bond(),
                "bond_dims": m.bond_dims(), "norm": m.norm(), "amp_abs": [abs(a) for a in amps],
                "entropy_mid": m.entanglement_entropy(n // 2 - 1), "memory_bytes": m.memory_bytes()}
    raise SystemExit(f"unknown workload {workload}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("numpy", "cpp"), required=True)
    ap.add_argument("--workload", choices=WORKLOADS, required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if a.backend == "numpy":
        os.environ["QCORE_CPP"] = "0"
    import numpy as np                                            # noqa: F401  (import cost excluded from timing)
    from core_engine import cpp_backend
    if a.backend == "cpp" and not cpp_backend.available():
        print(json.dumps({"error": "C++ backend unavailable: " + cpp_backend.info()["status"]}))
        return 2
    run(a.workload, a.backend)                                    # warm-up (imports, page-in), not timed
    reset_ok = _reset_peak()                                       # peak below now measures the workload only
    baseline = _rss_now_kib()
    times, result = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        result = run(a.workload, a.backend)
        times.append(time.perf_counter() - t0)
    print(json.dumps({"backend": a.backend, "workload": a.workload, "result": result, "best_s": min(times),
                      "times_s": times, "rss_baseline_kib": baseline, "rss_peak_kib": _rss_peak_kib(), "peak_reset": reset_ok,
                      "threads": cpp_backend.info()["threads"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
