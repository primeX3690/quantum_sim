"""
webapp/demo_logic.py
--------------------
UI-independent functions behind the web demo. Both front-ends (the zero-dependency
`serve.py` and the optional Streamlit `streamlit_app.py`) call ONLY these functions,
so everything here is unit-tested without a browser (tests/test_webapp.py).

All functions return plain JSON-serialisable dicts and raise ValueError with a
human-readable message for bad input (never a stack trace for the end user).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_engine.circuit import QuantumCircuit, GATE_SPEC  # noqa: E402

MAX_TEXT_CHARS = 5000
MAX_GATES = 500
MAX_QUBITS = 200          # MPS auto-selects for big circuits; dense is guarded by the engine's RAM check
MAX_SHOTS = 100_000

PRESETS = {
    "Bell state": "# Bell state: expect 00 and 11 about 50/50\nh 0\ncnot 0 1\n",
    "GHZ (5 qubits)": "# GHZ: all-zeros or all-ones\nh 0\ncnot 0 1\ncnot 1 2\ncnot 2 3\ncnot 3 4\n",
    "GHZ (100 qubits, uses MPS)": "qubits 100\nh 0\n" + "".join(f"cnot {i} {i + 1}\n" for i in range(99)),
    "Quantum interference (H, H)": "# H twice returns to |0>\nh 0\nh 0\n",
    "3-qubit QFT-style": "h 0\ncphase 1 0 1.5708\ncphase 2 0 0.7854\nh 1\ncphase 2 1 1.5708\nh 2\nswap 0 2\n",
}


def gate_help():
    return {n: {"qubits": nq, "params": npar} for n, (nq, npar) in sorted(GATE_SPEC.items())}


def _check_int(name, v, lo, hi):
    if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
        raise ValueError(f"{name} must be a whole number")      # int(7.9) used to silently become 7
    try:
        v = int(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a whole number")
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return v


def run_circuit_text(text, shots=1000, seed=1, backend="auto"):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Circuit is empty. Add gates such as 'h 0' and 'cnot 0 1', one per line.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Circuit text too long (max {MAX_TEXT_CHARS} characters)")
    shots = _check_int("shots", shots, 1, MAX_SHOTS)
    seed = _check_int("seed", seed, 0, 2 ** 31 - 1)
    if backend not in ("auto", "statevector", "mps"):
        raise ValueError("backend must be auto, statevector or mps")
    qc = QuantumCircuit.from_text(text)          # raises ValueError on unknown gate / bad args
    if qc.n_qubits > MAX_QUBITS:
        raise ValueError(f"Too many qubits for the web demo (max {MAX_QUBITS})")
    if len(qc) > MAX_GATES:
        raise ValueError(f"Too many gates for the web demo (max {MAX_GATES})")
    try:
        res = qc.run(shots=shots, backend=backend, seed=seed)
    except MemoryError as e:
        raise ValueError(f"Not enough RAM for this circuit on the chosen backend: {e}")
    counts = res["counts"]
    total = sum(counts.values())
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:32]
    out = {
        "n_qubits": qc.n_qubits, "gates": len(qc), "depth": qc.depth(), "backend": res["backend"],
        "shots": total, "distinct_outcomes": len(counts),
        "counts": [{"bits": k if len(k) <= 64 else k[:30] + "..." + k[-30:], "count": v, "share": v / total} for k, v in top],
        "drawing": qc.draw() if qc.n_qubits <= 12 and len(qc) <= 60 else "(drawing hidden for large circuits)",
    }
    if res["backend"] == "mps":
        out["max_bond_dim"] = res.get("max_bond_dim_used")
        out["mps_memory_kib"] = res.get("mps_memory_bytes", 0) / 1024
    return out


def run_qkd(num_qubits=400, eavesdropper=False, seed=1):
    from algorithms.qkd_bb84 import simulate_bb84
    num_qubits = _check_int("qubits", num_qubits, 50, 5000)
    seed = _check_int("seed", seed, 0, 2 ** 31 - 1)
    r = simulate_bb84(num_qubits=num_qubits, eavesdropper=bool(eavesdropper), seed=seed)
    return {
        "qubits_sent": r["qubits_sent"], "sifted_key_length": r["sifted_key_length"],
        "sample_size": r["sample_size"], "qber": r["qber"], "qber_threshold": r["qber_threshold"],
        "eavesdropper_present": r["eavesdropper_present"], "eavesdropper_detected": r["eavesdropper_detected"],
        "final_key_length": r.get("final_key_length", 0),
        "key_preview": "".join(map(str, r.get("final_key_alice", [])[:32])) if not r["eavesdropper_detected"] else "",
        "note": "Detection-principle demo only: no privacy amplification or channel-loss model.",
    }


def run_teleport(theta=1.2, phi=0.5, seed=1):
    from algorithms.quantum_networking import teleport
    try:
        theta, phi = float(theta), float(phi)
    except (TypeError, ValueError):
        raise ValueError("theta and phi must be numbers (radians)")
    if not (math.isfinite(theta) and math.isfinite(phi)):
        raise ValueError("theta and phi must be finite numbers")
    seed = _check_int("seed", seed, 0, 2 ** 31 - 1)
    r = teleport(theta, phi, seed=seed)
    return {"theta": theta, "phi": phi, "m0": r["alice_measured_m0"], "m1": r["alice_measured_m1"],
            "bob_applies_X": r["bob_correction_applied"]["X"], "bob_applies_Z": r["bob_correction_applied"]["Z"],
            "fidelity": r["fidelity_vs_original"]}


def system_info():
    from core_engine import kernels
    from core_engine.circuit import dense_limit
    k = kernels.info()
    return {"kernel_backend": k["backend"], "kernel_status": k["status"], "threads": k["threads"],
            "max_dense_qubits_now": dense_limit()}
