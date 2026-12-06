"""Circuit optimizer: cancellation, rotation fusion, equivalence, idempotence."""
import random
import numpy as np
from core_engine.circuit import QuantumCircuit
from core_engine.optimizer import optimize_circuit


def test_obvious_cancellations_collapse_to_one_gate():
    qc = (QuantumCircuit(3).h(0).h(0).x(1).cnot(0, 1).cnot(0, 1)
          .rz(2, 0.7).rz(2, -0.7).s(0).sdg(0))
    opt, stats = optimize_circuit(qc)
    assert opt.ops == [("x", (1,), ())]
    assert stats["gates_after"] == 1 and stats["gates_removed"] == 8


def test_rotation_fusion_adds_angles():
    qc = QuantumCircuit(2).rx(0, 0.3).rx(0, 0.4)
    opt, _ = optimize_circuit(qc)
    assert opt.ops == [("rx", (0,), (0.7,))]


def test_does_not_cancel_across_an_intervening_gate_on_the_same_qubit():
    # cnot(0,1) touches qubit 0, so the two H(0) gates are NOT adjacent on
    # qubit 0's wire and must not cancel.
    qc = QuantumCircuit(2).h(0).cnot(0, 1).h(0)
    opt, stats = optimize_circuit(qc)
    assert stats["gates_after"] == 3
    assert abs(abs(np.vdot(qc.statevector(), opt.statevector())) - 1) < 1e-9


def test_does_cancel_when_intervening_gate_touches_other_qubit():
    # x(1) does not touch qubit 0, so the two H(0) gates ARE adjacent on
    # qubit 0's wire and DO cancel, leaving just x(1).
    qc = QuantumCircuit(2).h(0).x(1).h(0)
    opt, stats = optimize_circuit(qc)
    assert opt.ops == [("x", (1,), ())]


def test_random_circuits_preserve_statevector_exactly():
    random.seed(0)
    for trial in range(15):
        n = 5
        qc = QuantumCircuit(n)
        for _ in range(40):
            k = random.choice(["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "p",
                               "cnot", "cz", "swap", "cphase"])
            a, b = random.sample(range(n), 2)
            th = random.uniform(-6, 6)
            if k in ("h", "x", "y", "z", "s", "t"):
                getattr(qc, k)(a)
            elif k in ("rx", "ry", "rz", "p"):
                getattr(qc, k)(a, th)
            elif k == "cnot":
                qc.cnot(a, b)
            elif k == "cz":
                qc.cz(a, b)
            elif k == "swap":
                qc.swap(a, b)
            else:
                qc.cphase(a, b, th)
            if random.random() < 0.3 and qc.ops[-1][0] in ("h", "x", "y", "z", "cnot", "cz", "swap"):
                qc.ops.append(qc.ops[-1])        # inject a deliberate duplicate
        before = qc.statevector()
        opt, _ = optimize_circuit(qc)
        after = opt.statevector()
        assert abs(abs(np.vdot(before, after)) - 1) < 1e-9, trial


def test_toffoli_decomposition_unaffected_in_effect():
    qc = QuantumCircuit(3).h(0).h(1).ccx(0, 1, 2)
    opt, _ = optimize_circuit(qc)
    assert abs(abs(np.vdot(qc.statevector(), opt.statevector())) - 1) < 1e-9


def test_idempotent():
    random.seed(2)
    qc = QuantumCircuit(4)
    for _ in range(60):
        k = random.choice(["h", "rz", "cnot"])
        a, b = random.sample(range(4), 2)
        if k == "h":
            qc.h(a)
        elif k == "rz":
            qc.rz(a, random.uniform(-6, 6))
        else:
            qc.cnot(a, b)
    once, _ = optimize_circuit(qc)
    twice, _ = optimize_circuit(once)
    assert once.ops == twice.ops


def test_optimize_true_matches_run_without_optimize():
    qc = QuantumCircuit(2).h(0).h(0).cnot(0, 1)
    plain = qc.run(shots=500, seed=1)["counts"]
    opt = qc.run(shots=500, seed=1, optimize=True)["counts"]
    assert set(plain) == set(opt) == {"00"}


def test_original_circuit_not_mutated():
    qc = QuantumCircuit(2).h(0).h(0).x(1)
    before = list(qc.ops)
    optimize_circuit(qc)
    assert qc.ops == before


def test_mps_backend_agrees_after_optimization():
    random.seed(5)
    qc = QuantumCircuit(6)
    for _ in range(40):
        k = random.choice(["h", "cnot", "rz"])
        a, b = random.sample(range(6), 2)
        if k == "h":
            qc.h(a)
        elif k == "rz":
            qc.rz(a, random.uniform(-6, 6))
        else:
            qc.cnot(a, b)
    opt, _ = optimize_circuit(qc)
    ov = abs(np.vdot(qc._run_mps().to_statevector(), opt._run_mps().to_statevector()))
    assert abs(ov - 1) < 1e-9


def test_standalone_zero_angle_rotation_removed():
    qc = QuantumCircuit(1).rx(0, 0.0).ry(0, 1e-12).h(0)
    opt, stats = optimize_circuit(qc)
    assert stats["gates_after"] == 1 and opt.ops[0][0] == "h"
