"""Circuit builder, formats, backends."""
import numpy as np
from core_engine.circuit import QuantumCircuit


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def test_fluent_build_and_run():
    qc = QuantumCircuit(3).h(0).cnot(0, 1).cnot(1, 2)
    assert len(qc) == 3 and qc.depth() == 3
    counts = qc.run(shots=500, seed=1)["counts"]
    assert set(counts) == {"000", "111"}


def test_json_and_text_roundtrip():
    qc = QuantumCircuit(3).h(0).rx(1, 0.5).cphase(0, 2, 1.2).swap(1, 2)
    assert QuantumCircuit.from_json(qc.to_json()).ops == qc.ops
    txt = "qubits 3\nh 0\nrx 1 0.5  # comment\ncphase 0 2 1.2\nswap 1 2\n"
    assert QuantumCircuit.from_text(txt).ops == qc.ops


def test_validation_errors():
    assert _raises(lambda: QuantumCircuit(2).add("nope", [0]), ValueError)
    assert _raises(lambda: QuantumCircuit(2).h(5), ValueError)
    assert _raises(lambda: QuantumCircuit(2).cnot(1, 1), ValueError)
    assert _raises(lambda: QuantumCircuit(2).add("rx", [0]), ValueError)
    assert _raises(lambda: QuantumCircuit.from_text("h"), ValueError)


def test_statevector_and_mps_agree():
    import random
    random.seed(9)
    qc = QuantumCircuit(6)
    for _ in range(50):
        a, b = random.sample(range(6), 2)
        qc.h(a).cnot(a, b).ry(b, random.uniform(0, 3))
    sv = qc.statevector()
    mp = qc._run_mps().to_statevector()
    assert abs(abs(np.vdot(sv, mp)) - 1) < 1e-9


def test_auto_backend_switches_to_mps_and_scales():
    qc = QuantumCircuit(80).h(0)
    for i in range(79):
        qc.cnot(i, i + 1)
    r = qc.run(shots=20, seed=1)
    assert r["backend"] == "mps"
    assert set(r["counts"]) <= {"0" * 80, "1" * 80}


def test_statevector_backend_guard():
    assert _raises(lambda: QuantumCircuit(60).h(0).run(backend="statevector"), MemoryError)


def test_draw_contains_gates():
    art = QuantumCircuit(2).h(0).cnot(0, 1).draw()
    assert "[H]" in art and "●" in art and "⊕" in art


def test_toffoli_truth_table_all_backends():
    from core_engine.custom_gates import gate_CCX
    for bits in range(8):
        qc = QuantumCircuit(3)
        for i in range(3):
            if (bits >> (2 - i)) & 1:
                qc.x(i)
        qc.ccx(0, 1, 2)
        expected = gate_CCX() @ np.eye(8)[bits]
        assert abs(abs(np.vdot(expected, qc.statevector())) - 1) < 1e-9
        assert abs(abs(np.vdot(expected, qc._run_mps().to_statevector())) - 1) < 1e-9
    assert _raises(lambda: QuantumCircuit(3).ccx(0, 1, 1), ValueError)


def test_new_gates_statevector_mps_and_noise_agree():
    from noise_channel.pulse_noise import PulseNoiseModel
    qc = QuantumCircuit(3).h(0).h(1).ccx(0, 2, 1).sx(2).p(0, 0.3).u3(1, 0.4, 0.5, 0.6) \
        .iswap(0, 2).tdg(1)
    assert abs(abs(np.vdot(qc.statevector(), qc._run_mps().to_statevector())) - 1) < 1e-9
    r = qc.run(shots=10, noise=PulseNoiseModel.from_profile("ideal"), seed=0)
    assert r["fidelity_vs_ideal"] > 1 - 1e-9


def test_auto_backend_is_adaptive():
    small = QuantumCircuit(6).h(0).cnot(0, 1).run(shots=10, seed=0)
    assert small["backend"] == "statevector"
    ghz = QuantumCircuit(30).h(0)
    for i in range(29):
        ghz.cnot(i, i + 1)
    assert ghz.run(shots=10, seed=0)["backend"] == "mps"
    import random
    random.seed(1)
    deep = QuantumCircuit(14)
    for layer in range(14):
        for i in range(layer % 2, 13, 2):
            deep.ry(i, random.uniform(0, 3)).ry(i + 1, random.uniform(0, 3)).cnot(i, i + 1)
    r = deep.run(shots=50, seed=0)
    assert r["backend"] == "statevector" and "dense is cheaper" in r["auto_reason"]


def test_auto_matches_dense_distribution_after_fallback():
    """Compare 3-qubit marginals (16384 outcomes would be pure sampling noise)."""
    import random
    random.seed(2)
    qc = QuantumCircuit(14)
    for layer in range(10):
        for i in range(layer % 2, 13, 2):
            qc.ry(i, random.uniform(0, 3)).cnot(i, i + 1)
    probs = qc._run_statevector().probabilities().reshape([2] * 14)
    marg = probs.sum(axis=tuple(range(3, 14))).reshape(-1)
    shots = 20000
    counts = qc.run(shots=shots, seed=1)["counts"]
    got = np.zeros(8)
    for k, v in counts.items():
        got[int(k[:3], 2)] += v / shots
    assert 0.5 * np.abs(got - marg).sum() < 0.03


def test_single_precision_close_to_double():
    qc = QuantumCircuit(8)
    for i in range(8):
        qc.h(i).rz(i, 0.3 * (i + 1))
    for i in range(7):
        qc.cnot(i, i + 1)
    a = qc._run_statevector(np.complex128).state
    b = qc._run_statevector(np.complex64).state
    assert abs(abs(np.vdot(a, b)) - 1) < 1e-6
    assert qc.run(shots=10, backend="statevector", precision="single", seed=1)["precision"] == "single"
    assert _raises(lambda: qc.run(precision="half"), ValueError)
