"""
lab_checks.py -- the v3.3 checks that feed VALIDATION_DOSSIER.md.

Every check returns a dict
    {id, section, title, status: PASS|FAIL|NOT RUN|INFO, measured, reference, tolerance, unit, how, note}
`how` says exactly what the measured value is compared against.  Nothing here fabricates a number: a check that cannot run
in this environment returns status "NOT RUN" with the reason (e.g. no NVIDIA GPU, no C++ core).

    PYTHONPATH=. python3 validation/lab_checks.py            # prints a table (the dossier script calls run_all())
"""
import itertools
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core_engine import cpp_backend as cpp
from core_engine import cuda_backend as gpu
from core_engine.circuit import QuantumCircuit
from core_engine.stabilizer import StabilizerCircuit, StabilizerState, cpp_available as stab_cpp


def _c(cid, section, title, measured=None, reference=None, tol=None, ok=None, unit="", how="", note="", status=None):
    if status is None:
        if ok is None:
            ok = (abs(measured - reference) <= tol) if tol is not None else True
        status = "PASS" if ok else "FAIL"
    f = lambda v: float(v) if isinstance(v, (np.floating, float, int, np.integer)) and not isinstance(v, bool) else v
    return {"id": cid, "section": section, "title": title, "status": status, "measured": f(measured),
            "reference": f(reference), "tolerance": f(tol), "unit": unit, "how": how, "note": note}


def _guard(fn, cid, section, title):
    try:
        return fn()
    except Exception as e:                                          # a crashing check is a FAIL, never silently skipped
        return [_c(cid, section, title, status="FAIL", note=f"exception: {e!r}\n{traceback.format_exc(limit=3)}")]


# ======================================================================================================================
def stabilizer_checks(quick):
    S = "A. Stabilizer (Clifford tableau) simulator"
    out = []
    P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}
    names1, names2 = ["h", "s", "sdg", "x", "y", "z"], ["cnot", "cz", "swap"]

    def rand_cliff(n, depth, rng):
        qc = QuantumCircuit(n)
        for _ in range(depth):
            if rng.random() < 0.5:
                qc.add(names1[rng.integers(len(names1))], [int(rng.integers(n))])
            else:
                a, b = rng.choice(n, 2, replace=False)
                qc.add(names2[rng.integers(len(names2))], [int(a), int(b)])
        return qc

    def pm(label):
        m = np.array([[1.0]], dtype=complex)
        for ch in label[1:]:
            m = np.kron(m, P[ch])
        return (-1 if label[0] == "-" else 1) * m

    rng = np.random.default_rng(2024)
    worst, trials, total_gens = 0.0, 40 if not quick else 15, 0
    for _ in range(trials):
        n = int(rng.integers(2, 8))
        qc = rand_cliff(n, 50, rng)
        psi = qc.statevector()
        st = StabilizerState(n).apply_circuit(qc)
        for g in st.stabilizers():
            worst = max(worst, abs(1 - np.vdot(psi, pm(g) @ psi).real))
            total_gens += 1
    out.append(_c("A1", S, "Every tableau stabilizer generator has <P> = +1 on the dense statevector", worst, 0.0, 1e-10,
                  unit="max |1-<P>|", how=f"{trials} random Clifford circuits (2-7 qubits, 50 gates), {total_gens} generators, "
                  "dense reference = core_engine statevector"))
    worst_tv = 0.0
    for _ in range(4 if quick else 8):
        n = 5
        qc = rand_cliff(n, 60, rng)
        probs = np.abs(qc.statevector()) ** 2
        c = StabilizerCircuit(n)
        for name, qs, _p in qc.ops:
            getattr(c, {"cnot": "cx"}.get(name, name))(*qs)
        for q in range(n):
            c.measure(q)
        rec = c.sample(20000, seed=int(rng.integers(1 << 30)))
        idx = (rec.astype(np.int64) * (1 << np.arange(n - 1, -1, -1))).sum(axis=1)
        emp = np.bincount(idx, minlength=1 << n) / len(idx)
        worst_tv = max(worst_tv, 0.5 * np.abs(emp - probs).sum())
    out.append(_c("A2", S, "Sampled joint measurement distribution vs exact dense probabilities", worst_tv, 0.0, 0.03,
                  unit="total-variation distance", how="20000 shots each; statistical floor ~0.01"))
    if stab_cpp():
        c = StabilizerCircuit(7)
        r = np.random.default_rng(5)
        for _ in range(80):
            k = int(r.integers(6)); a, b = (int(v) for v in r.choice(7, 2, replace=False))
            [c.h, c.s, c.cx, c.cz, lambda x, y=0: c.depolarize2(x, y, 0.2), lambda x, y=0: c.measure(x, flip=0.1)][k](
                *((a,) if k < 2 else (a, b) if k < 5 else (a,)))
        for q in range(7):
            c.measure(q)
        same = np.array_equal(c.sample(300, seed=3, backend="cpp"), c.sample(300, seed=3, backend="numpy"))
        out.append(_c("A3", S, "C++ tableau and independent NumPy tableau give bit-identical records (noise included)",
                      1.0 if same else 0.0, 1.0, 0.0, how="300 shots, same SplitMix64 stream, 7 qubits, 80 random ops"))
        times = {}
        for n in (100, 256):
            g = StabilizerCircuit(n); g.h(0)
            for q in range(n - 1):
                g.cx(q, q + 1)
            for q in range(n):
                g.measure(q)
            g.sample(1)
            best = min((lambda t0: (g.sample(1, seed=7), time.perf_counter() - t0)[1])(time.perf_counter()) for _ in range(5))
            times[n] = best * 1e3
        out.append(_c("A4", S, "GHZ-100 prepare + full readout (1 shot)", times[100], None, None, unit="ms",
                      ok=times[100] < 50, how="best of 5; requirement: 100+ qubits in milliseconds",
                      note=f"GHZ-256: {times[256]:.2f} ms"))
    else:
        out.append(_c("A3", S, "C++ tableau checks", status="NOT RUN", note="C++ core not built in this environment"))
    return out


def surface_code_checks(quick):
    from algorithms.surface_code import (SurfaceCode, mwpm_decode, run_memory_experiment,
                                         code_capacity_logical_error_rate, LookupDecoder)
    S = "B. Rotated surface code + decoders"
    out = []
    ok = all(SurfaceCode(d).check_algebra() for d in (3, 5, 7))
    out.append(_c("B1", S, "Stabilizers commute; logical X/Z commute with stabilizers and anticommute with each other (d=3,5,7)",
                  1.0 if ok else 0.0, 1.0, 0.0, how="GF(2) parity-check algebra; d^2-1 stabilizers each"))
    zero = 0
    for d in (3, 5):
        c = SurfaceCode(d)
        det, obs = c.detectors(c.memory_circuit(rounds=d).sample(300, seed=1), d)
        zero += int(det.sum() + obs.sum())
    out.append(_c("B2", S, "Noiseless syndrome extraction (full circuit on the tableau): zero detection events, zero logical flips",
                  zero, 0, 0, unit="events", how="d=3 and d=5, d rounds, 300 shots each"))
    for d in (3, 5):
        c = SurfaceCode(d); g = c.matching_graph(0); t = (d - 1) // 2
        n_tested = bad = 0
        for w in range(t + 1):
            for qs in itertools.combinations(range(c.n_data), w):
                e = np.zeros(c.n_data, dtype=int); e[list(qs)] = 1
                n_tested += 1
                bad += int(mwpm_decode(g, np.nonzero((c.Hz @ e) % 2)[0]) != int(e @ c.obs_mask) % 2)
        out.append(_c(f"B3d{d}", S, f"d={d}: every X-error pattern of weight <= {t} is corrected by MWPM (exhaustive)",
                      bad, 0, 0, unit="failures", how=f"{n_tested} patterns enumerated"))
    # exact MWPM vs brute force
    c = SurfaceCode(5); g = c.matching_graph(3); r = np.random.default_rng(1)

    def brute(defs):
        best = [10 ** 9]
        def rec(rem, cost):
            if cost >= best[0]: return
            if not rem: best[0] = cost; return
            i, rest = rem[0], rem[1:]
            rec(rest, cost + int(g.bdist[i]))
            for a, j in enumerate(rest):
                rec(rest[:a] + rest[a + 1:], cost + int(g.dist[i, j]))
        rec(list(defs), 0)
        return best[0]
    mism = 0
    for _ in range(40 if quick else 100):
        defs = [int(v) for v in r.choice(g.n, int(r.integers(1, 9)), replace=False)]
        mism += int(mwpm_decode(g, defs, return_cost=True)[1] != brute(defs))
    out.append(_c("B4", S, "MWPM total weight equals exhaustive-search minimum", mism, 0, 0, unit="mismatches",
                  how="random defect sets (1-8 defects) on the d=5, 3-round space-time graph"))
    shots = 6000 if quick else 20000
    rows = {}
    for p in (0.02, 0.05, 0.08):
        rows[p] = [code_capacity_logical_error_rate(d, p, shots, seed=11) for d in (3, 5, 7)]
    mono = all(rows[p][0] > rows[p][1] > rows[p][2] for p in (0.02, 0.05))
    out.append(_c("B5", S, "Code-capacity (perfect syndrome, independent X noise): logical error falls with distance below threshold",
                  1.0 if mono else 0.0, 1.0, 0.0,
                  how="MWPM; columns d=3,5,7",
                  note="; ".join(f"p={p}: " + ", ".join(f"{v:.4f}" for v in vs) for p, vs in rows.items())))
    shots = 4000 if quick else 12000
    crow, inexact = {}, 0
    for p in (0.001, 0.002, 0.004, 0.006, 0.008):
        res_u = [run_memory_experiment(d, d, p, shots, seed=21, weighting="uniform") for d in (3, 5)]
        res_w = [run_memory_experiment(d, d, p, shots, seed=21, weighting="circuit") for d in (3, 5)]
        crow[p] = ([x["logical_error_rate"] for x in res_u], [x["logical_error_rate"] for x in res_w])
        inexact += sum(x["inexact_clusters"] for x in res_u + res_w)
    below = all(crow[p][1][1] < crow[p][1][0] for p in (0.001, 0.002))
    out.append(_c("B6", S, "Circuit-level memory (depolarizing gates, resets, measurement flips; d rounds), weighted MWPM: d=5 beats d=3 below threshold",
                  1.0 if below else 0.0, 1.0, 0.0,
                  how=f"full syndrome-extraction circuit on the Clifford tableau, {shots} shots per point",
                  note="weighted MWPM: " + "; ".join(f"p={p}: d3={v[1][0]:.4f}, d5={v[1][1]:.4f}" for p, v in crow.items())
                       + f"; clusters that needed the greedy fallback: {inexact}"))
    gains = [crow[p][0][i] / max(crow[p][1][i], 1e-9) for p in (0.002, 0.004) for i in (0, 1)]
    out.append(_c("B6b", S, "Non-uniform (hook-aware) weights vs unit weights on IDENTICAL shots: logical error-rate reduction factor",
                  float(min(gains)), None, None, ok=min(gains) > 1.5, unit="x (worst of d=3,5 at p=0.002,0.004)",
                  how="same circuits, same seeds; only the matching weights differ",
                  note="uniform -> weighted: " + "; ".join(f"p={p}: d3 {v[0][0]:.4f}->{v[1][0]:.4f}, d5 {v[0][1]:.4f}->{v[1][1]:.4f}"
                                                          for p, v in crow.items())))
    g5 = SurfaceCode(5).matching_graph(3, noise=dict(p=0.002))
    mech5, _ = SurfaceCode(5).fault_mechanisms(3, p=0.002)
    bad1 = sum(mwpm_decode(g5, list(k[0])) != k[1] for k in mech5)
    keys = list(mech5)
    rg = np.random.default_rng(0)
    bad2 = 0
    for _ in range(3000):
        i, j = rg.choice(len(keys), 2, replace=False)
        bad2 += int(mwpm_decode(g5, sorted(set(keys[i][0]) ^ set(keys[j][0]))) != (keys[i][1] ^ keys[j][1]))
    st = g5.stats
    out.append(_c("B8", S, "d=5 circuit-level fault model: every single fault and 3000 random fault pairs decoded correctly",
                  bad1 + bad2, 0, 0, unit="mis-decoded",
                  how="faults enumerated by exact Pauli-frame propagation through the Clifford circuit (no sampling)",
                  note=f"{st['n_faults']} elementary faults -> {st['n_mechanisms']} distinct mechanisms, {st['edges_beyond_uniform_graph']} "
                       f"edges beyond the unit-weight graph (hook / mid-round faults), undecomposed={st['undecomposed_mechanisms']}, "
                       f"undetectable logical probability={st['undetectable_logical_probability']}"))
    rb = np.random.default_rng(1)
    pq = np.where(rb.random(25) < 0.3, 0.12, 0.01)
    ub = code_capacity_logical_error_rate(5, 0, 30000, seed=2, qubit_probs=pq)
    wb = code_capacity_logical_error_rate(5, 0, 30000, seed=2, qubit_probs=pq, weighted=True)
    out.append(_c("B9", S, "Non-uniform per-qubit noise (30% of qubits at 12%, rest 1%), d=5 code capacity: weighted vs unit-weight MWPM",
                  wb, ub, None, ok=wb < ub, unit="logical error rate (unit-weight rate given as 'reference')", how="30000 shots, same errors"))
    d3 = run_memory_experiment(3, 1, 0.002, 4000, seed=3, decoder="lookup", p_meas=0.0)
    out.append(_c("B7", S, "d=3 lookup decoder (noiseless measurement), p=0.002, 1 round", d3["logical_error_rate"], None, None,
                  ok=d3["logical_error_rate"] < 0.01, unit="logical error rate",
                  how=f"{LookupDecoder(SurfaceCode(3)).coverage()*100:.0f}% of syndromes covered by the table"))
    return out


def readout_checks(quick):
    from core_engine.measurement_channel import ReadoutCalibration, apply_readout_error, simulated_readout_runner
    S = "C. Readout error mitigation"
    P01, P10 = [0.02, 0.04, 0.03, 0.05], [0.06, 0.08, 0.05, 0.10]
    shots = 400000
    ideal = {"0000": shots // 2, "1111": shots // 2}
    noisy = apply_readout_error(ideal, P01, P10, seed=2)
    cal = ReadoutCalibration.calibrate(simulated_readout_runner(P01, P10, shots=200000, seed=3), 4)
    tv = lambda a: 0.5 * sum(abs(a.get(k, 0) / shots - ideal.get(k, 0) / shots) for k in set(a) | set(ideal))
    raw = tv(noisy)
    out = []
    for m in ("inverse", "ibu"):
        mit = tv(cal.mitigate(noisy, method=m))
        out.append(_c(f"C-{m}", S, f"GHZ-4 with asymmetric readout error, {m}: TV distance to the ideal distribution",
                      mit, raw, None, ok=mit < raw / 8, unit="TV (raw error given as 'reference')",
                      how="calibrated from 2 simulated calibration circuits (200k shots); error rates 2-10%"))
    A = ReadoutCalibration.from_rates(P01, P10)
    pt = np.zeros(16); pt[0], pt[5], pt[15] = 0.3, 0.2, 0.5
    po = A.assignment_matrix() @ pt
    inv, _ = A.mitigate({format(i, "04b"): float(v) * 1e9 for i, v in enumerate(po)}, method="inverse", return_vector=True)
    out.append(_c("C-exact", S, "Exact inversion of the expected (infinite-shot) distribution", float(np.abs(inv - pt).max()), 0.0, 1e-9,
                  unit="max |p_mitigated - p_true|", how="no sampling noise: isolates the algebra"))
    zz = A.expectation_inverse(apply_readout_error(ideal, P01, P10, seed=4), [0, 1])
    out.append(_c("C-zz", S, "<Z0 Z1> of GHZ-4 after mitigation", zz, 1.0, 0.01, how="analytic value 1; unmitigated value is lower"))
    return out


def dynamic_qasm_checks(quick):
    from core_engine.dynamic import execute
    from qasm import loads, run_qasm
    S = "D. Dynamic circuits and OpenQASM"
    out = []
    worst = 0.0
    for theta in (0.3, 0.9, 1.7, 2.5, 3.0):
        qc = loads(f"""OPENQASM 3.0; include "stdgates.inc";
qubit[3] q; bit[2] m; bit[1] out;
ry({theta}) q[0]; h q[1]; cx q[1], q[2]; cx q[0], q[1]; h q[0];
m[0] = measure q[0]; m[1] = measure q[1];
if (m[1] == 1) x q[2];
if (m[0] == 1) z q[2];
out[0] = measure q[2];""")
        r = execute(qc, shots=200000, backend="statevector", seed=1, method="exact")
        p1 = sum(v for k, v in r["counts"].items() if k[0] == "1") / 200000
        worst = max(worst, abs(p1 - np.sin(theta / 2) ** 2))
    out.append(_c("D1", S, "Teleportation with classical feed-forward (QASM3 `if`): P(out=1) vs sin^2(theta/2)", worst, 0.0, 0.01,
                  unit="max abs error", how="5 angles, exact branching + 200000 shots; Bob's qubit after if-corrections"))
    qc = loads('OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; bit[2] m; bit[1] out; ry(1.1) q[0]; h q[1]; cx q[1], q[2]; '
               'cx q[0], q[1]; h q[0]; m[0] = measure q[0]; m[1] = measure q[1]; if (m[1] == 1) x q[2]; '
               'if (m[0] == 1) z q[2]; out[0] = measure q[2];')
    mps = execute(qc, shots=6000, backend="mps", seed=2)
    p1 = sum(v for k, v in mps["counts"].items() if k[0] == "1") / 6000
    out.append(_c("D2", S, "Same teleportation circuit on the MPS backend (Monte-Carlo trajectories)", p1, np.sin(1.1 / 2) ** 2, 0.03,
                  unit="P(out=1)", how="6000 trajectories; statistical error ~0.006", note=f"method={mps['method']}"))
    r = run_qasm('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; reset q[0]; '
                 'c[0] = measure q[0]; c[1] = measure q[1];', shots=4000, seed=3)
    bad = sum(v for k, v in r["counts"].items() if k[1] == "1")          # c[0] (rightmost) must always be 0 after reset
    out.append(_c("D3", S, "Mid-circuit reset of an entangled qubit: c[0] is always 0", bad, 0, 0, unit="violating shots",
                  how="Bell pair, reset q[0], measure"))
    rng = np.random.default_rng(4)
    worst2 = 0.0
    n_rt = 0
    for _ in range(8 if quick else 20):
        n = 4
        qc = QuantumCircuit(n)
        for _g in range(30):
            k = int(rng.integers(5)); a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            if k == 0: qc.add(["h", "x", "s", "sdg", "t", "tdg", "sx", "y", "z"][int(rng.integers(9))], [a])
            elif k == 1: qc.rx(a, float(rng.normal())).rz(b, float(rng.normal()))
            elif k == 2: qc.cnot(a, b)
            elif k == 3: qc.cphase(a, b, float(rng.normal())).swap(a, b)
            else: qc.u3(a, *[float(v) for v in rng.normal(size=3)]).iswap(a, b)
        ref = qc.statevector()
        for text in (qc.to_qasm3(), qc.to_qasm2(), qc.to_qasm2(strict=True)):
            worst2 = max(worst2, 1 - abs(np.vdot(ref, loads(text).statevector())))
            n_rt += 1
    out.append(_c("D4", S, "Export -> re-import round trip: to_qasm3(), to_qasm2(), to_qasm2(strict=True)", worst2, 0.0, 1e-10,
                  unit="max (1 - |overlap|)", how=f"{n_rt} round trips of random circuits, all gate types, statevector overlap"))
    qd = QuantumCircuit(3)
    qd.add_creg("m", 2)
    qd.h(0).cnot(0, 1).measure(0, ("m", 0)).measure(1, ("m", 1)).reset(0)
    qd.c_if("x", [2], bits=[0, 1], value=3).c_if("h", [0], bits=[1], value=0)
    a = execute(qd, shots=100000, seed=9, method="exact")["counts"]
    b = execute(loads(qd.to_qasm3()), shots=100000, seed=9, method="exact")["counts"]
    tv = 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 100000
    out.append(_c("D5", S, "Dynamic circuit (measure/reset/if) QASM3 round trip preserves the classical distribution", tv, 0.0, 0.01,
                  unit="TV distance", how="100000 shots each, exact branching"))
    from noise_channel import kraus as K
    m = K.NoiseModel.from_profile("noisy_nisq")
    dyn = QuantumCircuit(3); dyn.h(0).cnot(0, 1).measure(0, 0).h(1).cnot(1, 2).measure(1, 1).measure(2, 2)
    sta = QuantumCircuit(3); sta.h(0).cnot(0, 1).h(1).cnot(1, 2)
    ref = np.asarray(K.run_noisy_kraus(sta, m, shots=10, method="density", seed=1)["probabilities_before_readout"])
    ro = m.readout_for(3)
    A = np.array([[1.0]])
    for q in range(3):
        A = np.kron(A, ro[q].matrix if ro[q] else np.eye(2))
    ref = A @ ref
    shots = 8000 if quick else 20000
    r = dyn.run(shots=shots, seed=3, noise=m)
    probs = np.zeros(8)
    for i in range(8):
        probs[int(format(i, "03b")[::-1], 2)] = ref[i]
    emp = np.zeros(8)
    for k, v in r["counts"].items():
        emp[int(k, 2)] = v / shots
    out.append(_c("D6", S, "Noisy dynamic circuit (gate errors + T1/T2 + readout, mid-circuit measurement) vs exact density-matrix reference",
                  0.5 * float(np.abs(emp - probs).sum()), 0.0, 0.04, unit="TV distance",
                  how=f"{shots} quantum trajectories vs run_noisy_kraus(method='density') on the equivalent unitary circuit; 'noisy_nisq' profile"))
    t1, t2, lat = 30.0, 40.0, 3000.0
    ml = K.NoiseModel("latency"); ml.set_relaxation(t1, t2); ml.set_durations(0.0, 0.0); ml.measure_ns = lat
    ql = QuantumCircuit(2); ql.x(1).measure(0, 0).c_if("z", [1], bits=[0], value=0).measure(1, 1)
    rl = ql.run(shots=20000, seed=2, noise=ml)
    p1 = sum(v for k, v in rl["counts"].items() if k[0] == "1") / 20000
    out.append(_c("D7", S, "Feed-forward latency: idle qubit |1> waiting for a mid-circuit measurement result decays as exp(-t/T1)",
                  p1, float(np.exp(-lat / 1000 / t1)), 0.01, how="T1 = 30 us, latency 3 us, 20000 trajectories"))
    return out


def noise_checks(quick):
    from noise_channel import kraus as K
    from noise_channel.calibration_noise import (t1t2_damping_kraus, zz_phase, zz_unitary, device_from_preset,
                                                 device_from_ibm_cache, CrosstalkNoiseModel)
    S = "E. T1/T2 damping and ZZ crosstalk from calibration data"
    out = []
    X = np.array([[0, 1], [1, 0]], dtype=complex); Z = np.diag([1., -1.]).astype(complex)
    cal = device_from_ibm_cache()
    worst1 = worst2 = 0.0
    for q in range(cal.n_qubits):
        t1, t2 = cal.t1_us[q], cal.t2_us[q]
        for t_ns in (100.0, 5000.0, 60000.0, 250000.0):
            ops = t1t2_damping_kraus(t1, t2, t_ns)
            ap = lambda r: sum(k @ r @ k.conj().T for k in ops)
            one = np.diag([0, 1]).astype(complex); plus = 0.5 * np.ones((2, 2), dtype=complex)
            worst1 = max(worst1, abs(np.trace(Z @ ap(one)).real - (1 - 2 * np.exp(-t_ns / 1000 / t1))))
            worst2 = max(worst2, abs(np.trace(X @ ap(plus)).real - np.exp(-t_ns / 1000 / t2)))
    out.append(_c("E1", S, "T1 relaxation: <Z>(t) of |1> vs 1 - 2 exp(-t/T1)", worst1, 0.0, 1e-12, unit="max abs error",
                  how=f"per-qubit T1/T2 from cached_ibm_calibration.json ({cal.n_qubits} qubits), t = 0.1-250 us",
                  note=cal.source))
    out.append(_c("E2", S, "T2 dephasing: <X>(t) of |+> vs exp(-t/T2)", worst2, 0.0, 1e-12, unit="max abs error",
                  how="same qubits and times"))
    diff = 0.0
    for t1, t2, t in ((100., 80., 3.), (60., 120., 10.), (50., 20., .5)):
        a = sum(np.kron(k, k.conj()) for k in t1t2_damping_kraus(t1, t2, t * 1000))
        b = sum(np.kron(k, k.conj()) for k in K.thermal_relaxation(t1, t2, t, 0.0, engine="numpy"))
        diff = max(diff, float(np.abs(a - b).max()))
    out.append(_c("E3", S, "Amplitude+phase damping channel equals the independent thermal_relaxation channel (superoperator)",
                  diff, 0.0, 1e-12, unit="max |S1 - S2|", how="3 (T1, T2, t) combinations incl. T2 > T1 and T2 < T1"))
    if cpp.available() and cpp.has("crosstalk"):
        errs = []
        for xi_khz, t_ns in ((50.0, 400.0), (400.0, 300.0), (1500.0, 120.0)):
            ph = zz_phase(xi_khz, t_ns)
            angles = []
            for bval in (0, 1):
                st = np.kron(np.array([1, 1]) / np.sqrt(2), np.array([1, 0]) if bval == 0 else np.array([0, 1])).astype(complex)
                cpp._mod.zz_crosstalk_sv(st, 2, [0], [1], np.array([ph]))
                ra = np.einsum("ab,cb->ac", st.reshape(2, 2), st.reshape(2, 2).conj())
                angles.append(np.arctan2(np.trace(np.array([[0, -1j], [1j, 0]]) @ ra).real, np.trace(X @ ra).real))
            errs.append(abs((angles[0] - angles[1]) - ph))
        out.append(_c("E4", S, "ZZ crosstalk (C++ kernel): conditional Ramsey phase vs 2*pi*xi*t", max(errs), 0.0, 1e-12, unit="rad",
                      how="3 (xi, t) pairs; qubit A Ramsey with qubit B in |0> then |1>"))
    else:
        out.append(_c("E4", S, "ZZ crosstalk C++ kernel", status="NOT RUN", note="C++ core not built here"))
    m = CrosstalkNoiseModel("zz-only"); m.set_durations(50.0, 300.0); m.zz = {(0, 1): 2000.0}
    qc = QuantumCircuit(2); qc.h(0).h(1)
    r = K.run_noisy_kraus(qc, m, shots=64, method="density", seed=1)
    want = np.cos(zz_phase(2000.0, 50.0) / 4) ** 2
    out.append(_c("E5", S, "ZZ model end-to-end through run_noisy_kraus: fidelity of |++> vs cos^2(phi/4)",
                  r["fidelity_to_ideal"], want, 1e-12, how="density-matrix engine, xi = 2 MHz, 50 ns"))
    fez = device_from_preset("ibm_fez", 3, zz_khz=30.0)
    out.append(_c("E6", S, "Preset numbers are used exactly as written in hardware_presets.json", status="INFO",
                  note=f"ibm_fez: T1={fez.t1_us[0]} us, T2={fez.t2_us[0]} us, 1q err={fez.err_1q[0]}, 2q err={fez.err_2q}, "
                       f"readout={fez.readout[0]}. ZZ={fez.zz_khz} kHz is USER-SUPPLIED (neither JSON file contains ZZ data)."))
    return out


def gpu_checks(quick):
    S = "F. CUDA backend"
    out = []
    import importlib
    import shutil
    if not os.path.isdir(os.path.join(ROOT, "tests")) or not shutil.which("g++"):
        return [_c("F1", S, "CUDA kernels on the CPU shim and on a real NVIDIA GPU", status="NOT RUN",
                   note="packaged runtime without tests/ or a C++ compiler; run validate from a source checkout")]
    shim = importlib.import_module("tests.test_cuda_kernels_cpu_shim")
    names = [n for n in dir(shim) if n.startswith("test_")]
    fails = []
    for n in names:
        try:
            getattr(shim, n)()
        except Exception as e:
            fails.append(f"{n}: {e!r}")
    out.append(_c("F1", S, "Every CUDA kernel in qcore_cuda.cu, compiled unchanged on the CPU, matches NumPy",
                  len(fails), 0, 0, unit="failing test groups",
                  how=f"{len(names)} groups; 4 (grid, block) shapes each incl. 1x1 and 3x5 to force the grid-stride loops",
                  note="; ".join(fails)))
    be = importlib.import_module("tests.test_cuda_backend")
    names = [n for n in dir(be) if n.startswith("test_")]
    fails = []
    for n in names:
        try:
            getattr(be, n)()
        except Exception as e:
            fails.append(f"{n}: {e!r}")
    out.append(_c("F2", S, "cuda_backend.py (fusion, dispatch, device sampling, Kraus, measurement, fallback) vs reference",
                  len(fails), 0, 0, unit="failing tests", how=f"{len(names)} tests against a CuPy stand-in running the CPU-compiled kernels",
                  note="; ".join(fails)))
    info = gpu.info()
    if info["available"]:
        try:
            gpu.self_test()
            out.append(_c("F3", S, "GPU-vs-NumPy self-test on the real device", 1.0, 1.0, 0.0))
        except Exception as e:
            out.append(_c("F3", S, "GPU-vs-NumPy self-test on the real device", status="FAIL", note=repr(e)))
    else:
        out.append(_c("F3", S, "Execution on a real NVIDIA GPU", status="NOT RUN",
                      note=f"{info['status']}. Fallback engine in use: {info['fallback_engine']}. "
                           "Run `python -c \"from core_engine import cuda_backend as g; g.self_test()\"` on a GPU machine."))
    return out


SECTIONS = [("stabilizer", stabilizer_checks), ("surface_code", surface_code_checks), ("readout", readout_checks),
            ("dynamic_qasm", dynamic_qasm_checks), ("noise", noise_checks), ("gpu", gpu_checks)]


def run_all(quick=False, only=None, log=print):
    from validation.release_checks import SECTIONS as RELEASE_SECTIONS
    results = []
    for name, fn in SECTIONS + RELEASE_SECTIONS:
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        rows = _guard(lambda: fn(quick), name, name, f"section {name}")
        log(f"  [{name}] {sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} PASS  ({time.perf_counter() - t0:.1f}s)")
        results.extend(rows)
    return results


if __name__ == "__main__":
    rows = run_all(quick="--quick" in sys.argv)
    for r in rows:
        print(f"{r['status']:8s} {r['id']:8s} {r['title']}")
    sys.exit(0 if all(r["status"] in ("PASS", "INFO", "NOT RUN") for r in rows) else 1)
