"""5-qubit GHZ fidelity across the four verified hardware presets.

    python benchmarks/hardware_ghz_comparison.py            # prints the table, writes reports/hardware/*

For every preset the SAME circuit (H on q0, CNOT chain 0->1->2->3->4) is run on an exact density matrix with
both noise engines (NumPy reference and C++/Eigen/OpenMP). Columns:

  F_ghz       <GHZ|rho|GHZ> after the circuit (state fidelity, before readout error)
  P_ghz       P(00000)+P(11111) after readout bit flips (exact, from the readout confusion matrices)
  H_fid       Hellinger fidelity of the readout-corrupted distribution vs the ideal 50/50 GHZ distribution
  F_cpp-F_np  difference between the two engines (they must agree to ~1e-12)
  t_ns        circuit duration (1 H + 4 two-qubit gates, from the preset gate times)

"Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry."
Scope: median/datasheet figures, one number per device; the GHZ chain maps natively onto heavy-hex,
planar-grid and all-to-all couplings so no SWAP routing is needed; connectivity is metadata only.
"""
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core_engine.circuit import QuantumCircuit
from core_engine import cpp_backend as cpp
from noise_channel import kraus as K
from noise_channel.hardware_presets import CALIBRATION_STATEMENT, load_presets

PRESETS = ["ibm_fez", "ibm_marrakesh", "ionq_forte_enterprise", "qpiai_indus_25q",
           "ionq_aria", "ionq_forte", "ibm_sherbrooke"]
N = 5


def ghz_circuit(n=N):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cnot(i, i + 1)
    return qc


def run_one(name, engine, shots=20000, seed=1):
    qc = ghz_circuit()
    model = K.NoiseModel.from_profile(name, engine=engine)
    t0 = time.perf_counter()
    r = K.run_noisy_kraus(qc, model, shots=shots, method="density", seed=seed, engine=engine)
    dt = time.perf_counter() - t0
    pre = np.asarray(r["probabilities_before_readout"])
    post = K.apply_readout_to_probs(pre, model.readout_for(N)[0], N, engine=engine)
    ideal = np.zeros(2 ** N); ideal[0] = ideal[-1] = 0.5
    counts = r["counts"]
    meas = (counts.get("0" * N, 0) + counts.get("1" * N, 0)) / shots
    return {"preset": name, "engine": r["engine"], "F_ghz": r["fidelity_to_ideal"], "purity": r["purity"],
            "P_ghz": float(post[0] + post[-1]), "H_fid": float(np.sum(np.sqrt(post * ideal)) ** 2),
            "P_ghz_sampled": meas, "seconds": dt}


def main(write=True):
    hw = load_presets()
    rows = []
    for name in PRESETS:
        a = run_one(name, "numpy")
        b = run_one(name, "cpp") if cpp.available() and cpp.has("noise") else None
        p = hw[name]
        t_ns = p["gate_time_1q_ns"] + (N - 1) * p["gate_time_2q_ns"]
        row = {"preset": name, "processor": f"{p['vendor']} {p['processor']}", "connectivity": p["connectivity"],
               "t_ns": t_ns, "F_ghz": (b or a)["F_ghz"], "purity": (b or a)["purity"], "P_ghz": (b or a)["P_ghz"],
               "H_fid": (b or a)["H_fid"], "P_ghz_sampled_20k": (b or a)["P_ghz_sampled"],
               "engine_diff_F": abs(b["F_ghz"] - a["F_ghz"]) if b else None,
               "engine_diff_P": abs(b["P_ghz"] - a["P_ghz"]) if b else None,
               "numpy_s": a["seconds"], "cpp_s": b["seconds"] if b else None}
        rows.append(row)
    stmt = CALIBRATION_STATEMENT
    lines = [f"5-qubit GHZ fidelity on verified hardware presets  --  {stmt}", ""]
    hdr = f"{'preset':24s}{'F_ghz':>9s}{'P_ghz':>9s}{'H_fid':>9s}{'purity':>9s}{'t_ns':>10s}{'|F_cpp-F_np|':>14s}{'connectivity':>14s}"
    lines += [hdr, "-" * len(hdr)]
    for r in rows:
        d = "n/a" if r["engine_diff_F"] is None else f"{r['engine_diff_F']:.1e}"
        lines.append(f"{r['preset']:24s}{r['F_ghz']:9.5f}{r['P_ghz']:9.5f}{r['H_fid']:9.5f}{r['purity']:9.5f}{r['t_ns']:10.0f}{d:>14s}{r['connectivity']:>14s}")
    text = "\n".join(lines)
    print(text)
    if write:
        out = os.path.join(ROOT, "reports", "hardware")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "ghz5_fidelity.json"), "w") as f:
            json.dump({"statement": stmt, "circuit": "H(0) + CNOT chain, 5 qubits", "rows": rows}, f, indent=2)
        with open(os.path.join(out, "ghz5_fidelity.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        md = [f"# 5-qubit GHZ fidelity across verified hardware presets", "", f"> {stmt}", "",
              "| preset | processor | F_ghz | P(00000)+P(11111) after readout | Hellinger fid. | purity | circuit time (ns) | engines agree (|dF|) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            d = "n/a" if r["engine_diff_F"] is None else f"{r['engine_diff_F']:.1e}"
            md.append(f"| {r['preset']} | {r['processor']} | {r['F_ghz']:.5f} | {r['P_ghz']:.5f} | {r['H_fid']:.5f} | {r['purity']:.5f} | {r['t_ns']:.0f} | {d} |")
        md += ["", "Circuit: H on q0, then CNOT 0-1, 1-2, 2-3, 3-4, exact density matrix, depolarizing gate errors (average gate "
               "infidelity = preset error), T1/T2 relaxation over every gate duration (ASAP schedule), symmetric readout flip.",
               "Median/datasheet values: one number per device; real chips vary qubit to qubit. A published RB error already "
               "contains some decoherence, so applying both slightly over-counts it."]
        with open(os.path.join(out, "ghz5_fidelity.md"), "w") as f:
            f.write("\n".join(md) + "\n")
    return rows


if __name__ == "__main__":
    main()
