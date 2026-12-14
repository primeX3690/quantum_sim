"""Mid-circuit measurement, reset and classical feed-forward: statevector (exact + Monte Carlo) and MPS,
OpenQASM 2/3 parsing and round-trip export."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_engine.circuit import QuantumCircuit, cond_eq
from core_engine.dynamic import execute, run_trajectory
from qasm import loads, dumps, run_qasm, QasmUnsupported, QasmError
from qasm.openqasm import dumps_qasm2


def _tv(counts, expected, shots):
    keys = set(counts) | set(expected)
    return 0.5 * sum(abs(counts.get(k, 0) / shots - expected.get(k, 0.0)) for k in keys)


def _teleport_text(theta):
    return f"""OPENQASM 3.0; include "stdgates.inc";
qubit[3] q; bit[2] m; bit[1] out;
ry({theta}) q[0];
h q[1]; cx q[1], q[2];
cx q[0], q[1]; h q[0];
m[0] = measure q[0];
m[1] = measure q[1];
if (m[1] == 1) x q[2];
if (m[0] == 1) z q[2];
out[0] = measure q[2];
"""


def test_measure_reset_feedforward_basic_qasm3():
    t = """OPENQASM 3.0; include "stdgates.inc";
qubit[2] q; bit[2] c;
h q[0];
measure q[0] -> c[0];
reset q[0];
if (c[0] == 1) x q[1];
c[1] = measure q[1];
"""
    r = run_qasm(t, shots=4000, seed=1)
    assert set(r["counts"]) == {"00", "11"}                       # c[1] always copies c[0]
    assert abs(r["counts"]["11"] / 4000 - 0.5) < 0.03


def test_reset_really_resets_even_when_entangled():
    qc = QuantumCircuit(2)
    qc.h(0).cnot(0, 1).reset(0).measure(0, 0).measure(1, 1)
    r = qc.run(shots=2000, seed=2)
    assert set(r["counts"]) <= {"00", "10"}                      # c0 (rightmost) is always 0
    assert abs(r["counts"].get("10", 0) / 2000 - 0.5) < 0.04


def test_teleportation_with_feed_forward_all_backends():
    theta = 1.1
    p1 = np.sin(theta / 2) ** 2
    for backend, method in (("statevector", "exact"), ("statevector", "monte-carlo"), ("mps", "auto")):
        qc = loads(_teleport_text(theta))
        r = execute(qc, shots=6000, backend=backend, seed=7, method=method)
        out1 = sum(v for k, v in r["counts"].items() if k[0] == "1") / 6000     # out is the highest bit
        assert abs(out1 - p1) < 0.03, (backend, method, out1, p1)
        assert r["method"] == ("exact-branching" if method == "exact" else "monte-carlo")


def test_exact_branching_is_exact():
    qc = QuantumCircuit(3)
    qc.h(0).h(1).measure(0, 0).measure(1, 1).c_if("x", [2], bits=[0, 1], value=3).measure(2, 2)
    r = execute(qc, shots=100000, seed=3, method="exact")
    # P(c=111)=P(c=000)... c2 = 1 only when c1c0 == 11 -> outcomes 000,001,010 (c2=0) and 111; each 1/4
    for k in ("000", "001", "010", "111"):
        assert abs(r["counts"][k] / 100000 - 0.25) < 0.01
    assert r["branches"] == 4


def test_branch_cap_falls_back_to_monte_carlo():
    qc = QuantumCircuit(10)
    for q in range(10):
        qc.h(q).measure(q, q)
    r = execute(qc, shots=200, seed=1, max_branches=8)
    assert r["method"] == "monte-carlo" and sum(r["counts"].values()) == 200


def test_qasm2_if_register_equality_and_roundtrip():
    t = """OPENQASM 2.0; include "qelib1.inc";
qreg q[2]; creg c[1]; creg d[1];
h q[0]; measure q[0] -> c[0];
if(c==1) x q[1];
measure q[1] -> d[0];
"""
    r = run_qasm(t, shots=3000, seed=5)
    assert set(r["counts"]) == {"00", "11"}
    qc = loads(t)
    for text in (qc.to_qasm3(), qc.to_qasm2(), qc.to_qasm2(strict=True)):
        r2 = run_qasm(text, shots=3000, seed=5)
        assert r2["counts"] == r["counts"], text


def test_to_qasm_roundtrip_unitary_random_circuits():
    rng = np.random.default_rng(4)
    names1 = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]
    for _ in range(12):
        n = 4
        qc = QuantumCircuit(n)
        for _g in range(30):
            k = rng.integers(5)
            a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            if k == 0: qc.add(names1[rng.integers(len(names1))], [a])
            elif k == 1: qc.rx(a, float(rng.normal())).rz(b, float(rng.normal()))
            elif k == 2: qc.cnot(a, b)
            elif k == 3: qc.cphase(a, b, float(rng.normal())).swap(a, b)
            else: qc.u3(a, *[float(v) for v in rng.normal(size=3)]).iswap(a, b)
        ref = qc.statevector()
        for text in (qc.to_qasm3(), qc.to_qasm2(), qc.to_qasm2(strict=True)):
            back = loads(text).statevector()
            assert abs(abs(np.vdot(ref, back)) - 1) < 1e-10


def test_dynamic_roundtrip_through_qasm3_and_json():
    qc = QuantumCircuit(3)
    qc.add_creg("m", 2)
    qc.h(0).cnot(0, 1).measure(0, ("m", 0)).measure(1, ("m", 1)).reset(0)
    qc.if_block(cond_eq([0, 1], 3), [("x", (2,), ())], [("z", (2,), ())])
    qc.c_if("h", [0], bits=[1], value=0)
    text = qc.to_qasm3()
    back = loads(text)
    assert back.has_dynamic and back.n_clbits == 2
    a = execute(qc, shots=20000, seed=9, method="exact")
    b = execute(back, shots=20000, seed=9, method="exact")
    assert _tv(a["counts"], {k: v / 20000 for k, v in b["counts"].items()}, 20000) < 0.02
    js = QuantumCircuit.from_json(qc.to_json())
    assert js.ops == qc.ops


def test_condition_expressions():
    t = """OPENQASM 3.0; include "stdgates.inc";
qubit[3] q; bit[2] c; bit[1] r;
x q[0]; x q[1];
c[0] = measure q[0]; c[1] = measure q[1];
if (c[0] && !c[1]) x q[2];
if (c == 3 || false) { x q[2]; } else { }
if ((c[0] ^ c[1]) == 0) { x q[2]; }
r[0] = measure q[2];
"""
    r = run_qasm(t, shots=50, seed=1)
    # c=11: branch 1 false; branch 2 (c==3) flips q2; branch 3 ((1^1)==0) flips it back -> r=0, key "r c1 c0"
    assert r["counts"] == {"011": 50}


def test_unitary_programs_keep_old_behaviour_and_errors():
    r = run_qasm('OPENQASM 3;include "stdgates.inc";qubit[2] q;bit[2] c;x q[0];c = measure q;', shots=10, seed=1)
    assert r["counts"] == {"01": 10}
    for bad in ("while (true) { }",):
        try:
            loads('OPENQASM 3; qubit q; ' + bad)
        except QasmUnsupported:
            continue
        raise AssertionError("while accepted")
    try:
        loads('OPENQASM 3; include "stdgates.inc"; qubit q; bit c; if (d == 1) x q;')
    except QasmError:
        pass
    else:
        raise AssertionError("unknown register accepted")


def _tv_probs(counts, probs, shots, n):
    emp = np.zeros(1 << n)
    for k, v in counts.items():
        emp[int(k, 2)] = v / shots
    return 0.5 * np.abs(emp - probs).sum()


def test_noisy_dynamic_matches_density_matrix_when_feedforward_is_absent():
    """Mid-circuit measurement of a qubit that is never touched again == terminal measurement: the exact density-matrix
    engine on the equivalent unitary circuit is the reference for the noisy trajectory executor."""
    from noise_channel import kraus as K
    m = K.NoiseModel.from_profile("noisy_nisq")
    dyn = QuantumCircuit(3)
    dyn.h(0).cnot(0, 1).measure(0, 0).h(1).cnot(1, 2).measure(1, 1).measure(2, 2)
    sta = QuantumCircuit(3)
    sta.h(0).cnot(0, 1).h(1).cnot(1, 2)
    ref = K.run_noisy_kraus(sta, m, shots=10, method="density", seed=1)["probabilities_before_readout"]
    # apply the model's readout to the reference to compare like with like (c0 <- q0, c1 <- q1, c2 <- q2)
    ro = m.readout_for(3)
    A = np.array([[1.0]])
    for q in range(3):
        A = np.kron(A, ro[q].matrix if ro[q] else np.eye(2))
    ref = A @ np.asarray(ref)
    shots = 20000
    r = dyn.run(shots=shots, seed=3, noise=m)
    assert r["method"] == "noisy-trajectories"
    # dyn counts are Qiskit-ordered (c2 c1 c0); reference index is q0 q1 q2 -> reverse the bit order
    probs = np.zeros(8)
    for i in range(8):
        b = format(i, "03b")
        probs[int(b[::-1], 2)] = ref[i]
    assert _tv_probs(r["counts"], probs, shots, 3) < 0.03


def test_noisy_feedforward_acts_on_the_noisy_recorded_bit():
    from noise_channel import kraus as K
    m = K.NoiseModel("ro-only")
    m.set_readout_error(0.2, 0.0)               # a true 0 is READ as 1 with probability 0.2; a true 1 is always read 1
    qc = QuantumCircuit(2)
    qc.measure(0, 0).c_if("x", [1], bits=[0], value=1).measure(1, 1)      # q0 is |0>: true outcome 0
    shots = 20000
    r = qc.run(shots=shots, seed=1, noise=m)
    # recorded c0=1 w.p. 0.2 -> feed-forward flips q1 -> true 1, then q1 itself is read with the same readout error
    p_c0 = sum(v for k, v in r["counts"].items() if k[1] == "1") / shots
    assert abs(p_c0 - 0.2) < 0.01
    p_c1_given_c0_1 = (r["counts"].get("11", 0)) / max(1, sum(v for k, v in r["counts"].items() if k[1] == "1"))
    assert p_c1_given_c0_1 > 0.99                # q1 is truly 1 and a true 1 is read 1 with certainty (p10 = 0)
    p_c1_given_c0_0 = r["counts"].get("10", 0) / max(1, sum(v for k, v in r["counts"].items() if k[1] == "0"))
    assert abs(p_c1_given_c0_0 - 0.2) < 0.02     # q1 untouched (true 0) -> read 1 w.p. 0.2


def test_noisy_dynamic_t1_decay_across_feedforward_latency():
    from noise_channel import kraus as K
    t1, t2, lat = 30.0, 40.0, 3000.0             # us, us, ns of measurement + classical-processing latency
    m = K.NoiseModel("lat"); m.set_relaxation(t1, t2); m.set_durations(0.0, 0.0)
    m.measure_ns = lat
    qc = QuantumCircuit(2)
    qc.x(1).measure(0, 0).c_if("z", [1], bits=[0], value=0).measure(1, 1)
    # q0 measures 0 -> Z on q1 (virtual, no time, populations unchanged) must WAIT for the classical result:
    # q1 (|1>) relaxes while the feed-forward waits for q0's measurement to finish
    shots = 20000
    r = qc.run(shots=shots, seed=2, noise=m)
    p1 = sum(v for k, v in r["counts"].items() if k[0] == "1") / shots        # c1 is the left character
    # q1 idled for the latency of the measurement (gate durations are 0): P(1) = exp(-lat/T1)
    assert abs(p1 - np.exp(-lat / 1000 / t1)) < 0.01


def test_noisy_dynamic_on_mps_matches_statevector_and_rejects_nonmixture_2q():
    from noise_channel import kraus as K
    m = K.NoiseModel.from_profile("noisy_nisq")
    qc = QuantumCircuit(3)
    qc.h(0).cnot(0, 1).measure(0, 0).c_if("x", [2], bits=[0], value=1).cnot(1, 2).measure(1, 1).measure(2, 2)
    a = qc.run(shots=3000, seed=1, noise=m, backend="statevector")["counts"]
    b = qc.run(shots=3000, seed=2, noise=m, backend="mps")["counts"]
    keys = set(a) | set(b)
    assert 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys) / 3000 < 0.06
    from noise_channel import dynamic_noise as dn
    from core_engine.mps_engine import MPSState
    amp = K.amplitude_damping(0.2)
    two = [np.kron(k1, k2) for k1 in amp for k2 in amp]                          # product channel: not a unitary mixture
    try:
        dn.mps_kraus(MPSState(2), two, [0, 1], np.random.default_rng(0))
    except NotImplementedError:
        return
    raise AssertionError("non-mixture 2q channel on MPS must be rejected")


def test_exact_method_with_noise_is_rejected_and_noiseless_unchanged():
    from noise_channel import kraus as K
    qc = QuantumCircuit(1); qc.h(0).measure(0)
    try:
        execute(qc, shots=10, noise=K.NoiseModel("x"), method="exact")
    except ValueError:
        pass
    else:
        raise AssertionError("exact + noise must raise")
    assert execute(qc, shots=100, seed=1)["method"] == "exact-branching"       # noiseless path unchanged


def test_mps_measure_matches_statevector_distribution_and_keeps_norm():
    from core_engine.mps_engine import MPSState
    rng = np.random.default_rng(0)
    counts = 0
    for _ in range(400):
        m = MPSState(3)
        m.h(0); m.cnot(0, 1); m.cnot(1, 2)
        o = m.measure_qubit(1, rng)
        counts += o
        assert abs(m.norm() - 1) < 1e-10
        assert m.measure_qubit(2, rng) == o                       # GHZ: perfectly correlated after collapse
    assert abs(counts / 400 - 0.5) < 0.1
